"""Walk-forward experiments. Run:  python src/run_experiments.py
Everything fitted (scalers, ridge alpha, label thresholds, models) uses the training window only;
the last HORIZON training rows are purged because their targets overlap the test period."""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
from config import *
from features import build_panel, TECH, SENT
from labels import fit_threshold, make_labels
from metrics import *
warnings.filterwarnings("ignore")
RESULTS.mkdir(exist_ok=True)


def split(df, train_end, ts, te):
    tr = df[df.date <= train_end].dropna(subset=TECH + ["y", "ar_h"]).iloc[:-HORIZON]
    ts_ = df[(df.date >= ts) & (df.date <= te)].dropna(subset=TECH + ["y"])
    return tr, ts_


def ridge(cols):
    def fit_predict(tr, te, seed):
        sc = StandardScaler().fit(tr[cols])
        m = RidgeCV(alphas=np.logspace(-2, 4, 25), cv=TimeSeriesSplit(4)).fit(sc.transform(tr[cols]), tr["y"])
        return m.predict(sc.transform(te[cols]))
    return fit_predict


def lgbm(cols):
    def fit_predict(tr, te, seed):
        m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
        m.fit(tr[cols], tr["y"]); return m.predict(te[cols])
    return fit_predict


def ar1(tr, te, seed):
    from statsmodels.tsa.arima.model import ARIMA
    res = ARIMA(tr["y"].values, order=(1, 0, 0)).fit()
    ext = res.append(te["y"].values, refit=False)   # fixed params; one-step-ahead forecasts use past only
    pred = ext.predict(start=len(tr), end=len(tr) + len(te) - 1)
    # prediction at row i of test for y_{i} (next-day return known at close i); here y is already shifted,
    # so we need forecast of y_t given y_{t-1}=ret1_t: use ret1 explicitly instead (clean and causal).
    phi, mu = res.params[1], res.params[0]
    return mu + phi * (te["ret1"].values - mu)


MODELS = {
    "random_walk": lambda tr, te, s: np.zeros(len(te)),
    "hist_mean": lambda tr, te, s: np.full(len(te), tr["y"].mean()),
    "ar1": ar1,
    "ridge_tech": ridge(TECH),
    "ridge_tech_sent": ridge(TECH + SENT),
    "lgbm_tech": lgbm(TECH),
    "lgbm_tech_sent": lgbm(TECH + SENT),
}
STOCH = {"lgbm_tech", "lgbm_tech_sent"}


def main():
    panel = build_panel(); panel.to_csv(RESULTS / "panel.csv", index=False)
    preds, seedrows, clsrows, label_rows = [], [], [], []
    for tk in TICKERS:
        df = panel[panel.ticker == tk]
        for k, (tre, tss, tee) in enumerate(FOLDS):
            tr, te = split(df, tre, tss, tee)
            if len(tr) < 120: continue
            for name, fn in MODELS.items():
                if name in STOCH:
                    ps = np.array([fn(tr, te, s) for s in SEEDS]); p = ps.mean(0)
                    for s, pp in zip(SEEDS, ps):
                        seedrows.append(dict(ticker=tk, fold=k, model=name, seed=s,
                                             RMSE=regression_metrics(te["y"], pp)["RMSE"]))
                else:
                    p = fn(tr, te, 0)
                preds.append(pd.DataFrame(dict(ticker=tk, fold=k, date=te["date"].values, model=name,
                                               close=te["close"].values, y_true=te["y"].values, y_pred=p)))
            # ---- market-impact classification (labels fitted on train only) ----
            theta = fit_threshold(tr["ar_h"], THRESH_K)
            ytr = make_labels(tr["ar_h"].values, theta)
            tec = te.dropna(subset=["ar_h"]); yte = make_labels(tec["ar_h"].values, theta)
            label_rows.append(dict(ticker=tk, fold=k, theta=theta, n_train=len(tr), n_test=len(tec),
                                   **{f"train_{c}": int((ytr == c).sum()) for c in ["negative", "neutral", "positive"]},
                                   **{f"test_{c}": int((yte == c).sum()) for c in ["negative", "neutral", "positive"]}))
            maj = pd.Series(ytr).mode()[0]
            cls = {"majority_class": np.full(len(tec), maj),
                   "vader_rule": np.where(tec["sent"] > 0.05, "positive", np.where(tec["sent"] < -0.05, "negative", "neutral"))}
            for nm, cols in [("logit_tech", TECH), ("logit_tech_sent", TECH + SENT)]:
                sc = StandardScaler().fit(tr[cols])
                lr = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(sc.transform(tr[cols]), ytr)
                cls[nm] = lr.predict(sc.transform(tec[cols]))
            for nm, pr in cls.items():
                clsrows.append(pd.DataFrame(dict(ticker=tk, fold=k, date=tec["date"].values, model=nm, y_true=yte, y_pred=pr)))
    P = pd.concat(preds, ignore_index=True); P.to_csv(RESULTS / "predictions.csv", index=False)
    C = pd.concat(clsrows, ignore_index=True); C.to_csv(RESULTS / "class_predictions.csv", index=False)
    pd.DataFrame(label_rows).to_csv(RESULTS / "label_distribution.csv", index=False)
    pd.DataFrame(seedrows).to_csv(RESULTS / "seed_rmse.csv", index=False)

    # ---- ALL metrics regenerated from predictions.csv only ----
    rows = []
    for (tk, m), g in P.groupby(["ticker", "model"]):
        rows.append(dict(ticker=tk, model=m, **regression_metrics(g.y_true, g.y_pred)))
    for m, g in P.groupby("model"):
        rows.append(dict(ticker="ALL", model=m, **regression_metrics(g.y_true, g.y_pred)))
    M = pd.DataFrame(rows); check_table(M); M.to_csv(RESULTS / "metrics_returns.csv", index=False)
    rows = []
    for (tk, k, m), g in P.groupby(["ticker", "fold", "model"]):
        rows.append(dict(ticker=tk, fold=k, model=m, **regression_metrics(g.y_true, g.y_pred)))
    F = pd.DataFrame(rows); check_table(F); F.to_csv(RESULTS / "metrics_by_fold.csv", index=False)

    # ---- significance vs random walk and vs same-family model without sentiment ----
    pairs = [("random_walk", m) for m in MODELS if m != "random_walk"] + [("ridge_tech", "ridge_tech_sent"), ("lgbm_tech", "lgbm_tech_sent")]
    sig = []
    for base, alt in pairs:
        for tk in TICKERS + ["ALL"]:
            a = P[(P.model == base) & ((P.ticker == tk) | (tk == "ALL"))].sort_values(["ticker", "date"])
            b = P[(P.model == alt) & ((P.ticker == tk) | (tk == "ALL"))].sort_values(["ticker", "date"])
            e1, e2 = (a.y_pred - a.y_true).values, (b.y_pred - b.y_true).values
            dm, p = diebold_mariano(e2, e1, h=1)           # alt vs base: negative => alt better
            d = e2 ** 2 - e1 ** 2
            mean, lo, hi = block_bootstrap_ci(d, BLOCK, N_BOOT)
            sig.append(dict(base=base, alt=alt, ticker=tk, n=len(d), mean_sqerr_diff=mean, ci_lo=lo, ci_hi=hi, DM=dm, p_value=p,
                            rel_mse_change_pct=100 * mean / np.mean(e1 ** 2)))
    pd.DataFrame(sig).to_csv(RESULTS / "significance.csv", index=False)

    # ---- trading test: sign of predicted return, long/short, one-way cost ----
    tr_rows, curves = [], []
    for (tk, m), g in P.sort_values("date").groupby(["ticker", "model"]):
        pos = np.sign(g.y_pred.values); prev = np.r_[0, pos[:-1]]
        turn = np.abs(pos - prev); net = pos * g.y_true.values - turn * COST_BPS / 1e4
        eq = np.cumprod(1 + net); dd = eq / np.maximum.accumulate(eq) - 1
        n = len(net)
        tr_rows.append(dict(ticker=tk, model=m, days=n, cum_return=eq[-1] - 1, ann_return=eq[-1] ** (252 / n) - 1,
                            sharpe=(net.mean() / net.std() * np.sqrt(252)) if net.std() > 0 else np.nan,
                            max_drawdown=dd.min(), turnover=turn.sum() / n, trades=int((turn > 0).sum()),
                            cost_paid=float((turn * COST_BPS / 1e4).sum())))
        curves.append(pd.DataFrame(dict(ticker=tk, model=m, date=g.date.values, equity=eq)))
    pd.DataFrame(tr_rows).to_csv(RESULTS / "trading.csv", index=False)
    pd.concat(curves).to_csv(RESULTS / "equity_curves.csv", index=False)

    # ---- classification report ----
    rep = []
    for (tk, m), g in C.groupby(["ticker", "model"]):
        r = classification_report(g.y_true, g.y_pred); rep.append(dict(ticker=tk, model=m, **{k: v for k, v in r.items() if k not in ("per_class", "confusion")},
                              **{f"{c}_{q}": r["per_class"][c][q] for c in r["per_class"] for q in ("precision", "recall", "f1")},
                              confusion=json.dumps(r["confusion"])))
    for m, g in C.groupby("model"):
        r = classification_report(g.y_true, g.y_pred); rep.append(dict(ticker="ALL", model=m, **{k: v for k, v in r.items() if k not in ("per_class", "confusion")},
                              **{f"{c}_{q}": r["per_class"][c][q] for c in r["per_class"] for q in ("precision", "recall", "f1")},
                              confusion=json.dumps(r["confusion"])))
    pd.DataFrame(rep).to_csv(RESULTS / "classification.csv", index=False)
    print("done")

if __name__ == "__main__":
    main()
