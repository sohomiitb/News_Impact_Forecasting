"""Builds figures/ and paper/generated/*.tex from results/*.csv (no numbers are typed by hand)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from config import *
from metrics import check_table

GEN = ROOT / "paper" / "generated"; GEN.mkdir(parents=True, exist_ok=True); FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
NAMES = {"random_walk": "Random walk (zero return)", "hist_mean": "Historical mean", "ar1": "AR(1)",
         "ridge_tech": "Ridge (technical)", "ridge_tech_sent": "Ridge (technical + sentiment)",
         "lgbm_tech": "LightGBM (technical)", "lgbm_tech_sent": "LightGBM (technical + sentiment)"}
ORDER = list(NAMES)
M = pd.read_csv(RESULTS / "metrics_returns.csv"); check_table(M)
S = pd.read_csv(RESULTS / "significance.csv"); P = pd.read_csv(RESULTS / "predictions.csv", parse_dates=["date"])
L = pd.read_csv(RESULTS / "label_distribution.csv"); T = pd.read_csv(RESULTS / "trading.csv")
C = pd.read_csv(RESULTS / "classification.csv"); F = pd.read_csv(RESULTS / "metrics_by_fold.csv")
SR = pd.read_csv(RESULTS / "seed_rmse.csv")
f = lambda x, d=4: "--" if pd.isna(x) else f"{x:.{d}f}"
e5 = lambda x: "--" if pd.isna(x) else f"{x*1e4:.3f}"   # MSE x1e-4


def write(name, s): (GEN / name).write_text(s)

# ---- Table: return forecasting metrics ----
rows = []
for tk in ["NVDA", "JPM", "ALL"]:
    rows.append(r"\midrule" if rows else "")
    rows.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{'Both stocks pooled' if tk=='ALL' else tk}}}}} \\")
    for m in ORDER:
        g = M[(M.ticker == tk) & (M.model == m)].iloc[0]
        rows.append(f"{NAMES[m]} & {e5(g.MSE)} & {f(g.RMSE,5)} & {f(g.MAE,5)} & {f(g.DirAcc,3)} & {f(g.Corr,3)} & {f(g.Prec_up,3)} & {f(g.Prec_down,3)} \\\\")
write("tab_returns.tex", "\\begin{tabular}{lrrrrrrr}\\toprule Model & MSE$\\times10^{4}$ & RMSE & MAE & Dir.\\ acc. & Corr. & Prec.\\ up & Prec.\\ down \\\\\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

# ---- Table: significance ----
rows = []
for _, r in S[S.ticker.isin(["NVDA", "JPM", "ALL"])].iterrows():
    if r.base == "random_walk" and r.alt in ("ridge_tech_sent", "lgbm_tech_sent", "ridge_tech", "ar1") or (r.base != "random_walk"):
        rows.append(f"{NAMES[r.alt]} vs.\\ {NAMES[r.base] if r.base != 'random_walk' else 'random walk'} & {r.ticker} & {r.rel_mse_change_pct:+.2f}\\% & [{r.ci_lo*1e4:+.3f}, {r.ci_hi*1e4:+.3f}] & {r.DM:+.2f} & {r.p_value:.3f} \\\\")
write("tab_sig.tex", "\\begin{tabular}{llrrrr}\\toprule Comparison & Stock & $\\Delta$MSE & 95\\% block-bootstrap CI of $\\Delta$sq.\\ error ($\\times10^{4}$) & DM & $p$ \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

# ---- Table: by fold ----
rows = []
labels = {0: "2019-H2", 1: "2020-H1"}
for tk in TICKERS:
    for k in (0, 1):
        g = F[(F.ticker == tk) & (F.fold == k)].set_index("model")
        rw = g.loc["random_walk", "MSE"]
        rows.append(f"{tk} & {labels[k]} & {e5(rw)} & " + " & ".join(f"{100*(g.loc[m,'MSE']/rw-1):+.2f}\\%" for m in ["ar1", "ridge_tech", "ridge_tech_sent", "lgbm_tech", "lgbm_tech_sent"]) + " \\\\")
write("tab_folds.tex", "\\begin{tabular}{llrrrrrr}\\toprule Stock & Test window & RW MSE$\\times10^{4}$ & AR(1) & Ridge tech & Ridge +sent & LGBM tech & LGBM +sent \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

# ---- Table: labels ----
rows = []
for _, r in L.iterrows():
    rows.append(f"{r.ticker} & {labels[r.fold]} & {r.theta*100:.2f}\\% & {int(r.n_train)} & {int(r.train_negative)}/{int(r.train_neutral)}/{int(r.train_positive)} & {int(r.n_test)} & {int(r.test_negative)}/{int(r.test_neutral)}/{int(r.test_positive)} \\\\")
write("tab_labels.tex", "\\begin{tabular}{llrrrrr}\\toprule Stock & Test window & Threshold $\\theta$ & Train $n$ & Train neg/neu/pos & Test $n$ & Test neg/neu/pos \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

# ---- Table: classification ----
rows = []
CN = {"majority_class": "Majority class", "vader_rule": "VADER sign rule", "logit_tech": "Logistic (technical)", "logit_tech_sent": "Logistic (technical + sentiment)"}
for tk in ["NVDA", "JPM", "ALL"]:
    for m in CN:
        r = C[(C.ticker == tk) & (C.model == m)].iloc[0]
        rows.append(f"{tk if tk!='ALL' else 'Pooled'} & {CN[m]} & {r.accuracy:.3f} & {r.balanced_accuracy:.3f} & {r.macro_f1:.3f} & {r.weighted_f1:.3f} & {r.negative_f1:.2f}/{r.neutral_f1:.2f}/{r.positive_f1:.2f} \\\\")
    rows.append("\\midrule") if tk != "ALL" else None
write("tab_class.tex", "\\begin{tabular}{llrrrrr}\\toprule Stock & Model & Acc. & Bal.\\ acc. & Macro-F1 & Weighted-F1 & F1 neg/neu/pos \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

# ---- Table: trading ----
rows = []
for tk in TICKERS:
    for m in ORDER[1:]:
        r = T[(T.ticker == tk) & (T.model == m)].iloc[0]
        rows.append(f"{tk} & {NAMES[m]} & {100*r.cum_return:.1f}\\% & {100*r.ann_return:.1f}\\% & {f(r.sharpe,2)} & {100*r.max_drawdown:.1f}\\% & {r.turnover:.3f} & {int(r.trades)} & {100*r.cost_paid:.2f}\\% \\\\")
    rows.append("\\midrule") if tk != TICKERS[-1] else None
write("tab_trading.tex", "\\begin{tabular}{llrrrrrrr}\\toprule Stock & Model & Cum.\\ ret. & Ann.\\ ret. & Sharpe & Max DD & Turnover & Trades & Costs paid \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

# ---- buy-and-hold reference & seeds ----
panel = pd.read_csv(RESULTS / "panel.csv", parse_dates=["date"]); bh = {}
for tk in TICKERS:
    g = P[(P.ticker == tk) & (P.model == "random_walk")].sort_values("date"); bh[tk] = float(np.prod(1 + g.y_true) - 1)
sd = SR.groupby(["ticker", "fold", "model"]).RMSE.agg(["mean", "std"]).reset_index(); sd["cv"] = 100 * sd["std"] / sd["mean"]
macros = {"bhNVDA": f"{100*bh['NVDA']:.1f}\\%", "bhJPM": f"{100*bh['JPM']:.1f}\\%",
          "nobs": str(int(M[(M.ticker=='ALL')&(M.model=='random_walk')].n.iloc[0])),
          "lgbmSeedCv": f"{sd['cv'].max():.1f}\\%"}
write("macros.tex", "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()))

# ---- Figures ----
# 1 architecture
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
def box(x, y, w, h, t, c="#e8eef7"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=c, ec="#33415c", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6)
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#33415c"))
box(1, 26, 17, 9, "Daily OHLCV\n+ SPY / sector ETF"); box(1, 4, 17, 9, "News headlines\n(date-stamped)")
box(24, 26, 18, 9, "Technical features\n(lags, vol, range)\nfitted on train only"); box(24, 4, 18, 9, "Session assignment\n+ VADER (FinBERT)\n+ 1-day lag")
box(47, 4, 17, 9, "Causal sentiment\nzero if none, else\nexp.-decayed carry", "#fdf1d6"); box(47, 26, 17, 9, "Abnormal 3-day return\n= stock - sector ETF", "#fdf1d6")
box(68.5, 26, 15, 9, "Labels: pos/neu/neg\n$\\theta$ = k$\\sigma_{train}$", "#fdf1d6"); box(69, 4, 14, 9, "Next-day return\nforecast $\\hat r_{t+1}$")
box(87, 26, 12, 9, "Market-impact\nclassifiers\n(vs. majority)", "#e8eef7"); box(87, 4, 12, 9, "Random walk, AR(1),\nRidge, LightGBM\n+ trading test", "#e8eef7")
for a in [(18, 30.5, 24, 30.5), (18, 8.5, 24, 8.5), (42, 8.5, 47, 8.5), (42, 30.5, 47, 30.5), (64, 30.5, 69, 30.5), (64, 8.5, 69, 8.5), (83, 30.5, 87, 30.5), (83, 8.5, 87, 8.5)]: arrow(*a)
ax.plot([33, 33, 76], [26, 18.5, 18.5], color="#33415c", lw=1); arrow(76, 18.5, 76, 13.4)
ax.text(50, 39, "Walk-forward expanding windows; every fitted quantity uses training rows only", ha="center", fontsize=8.5, weight="bold")
fig.savefig(FIGS / "fig1_architecture.png", bbox_inches="tight"); plt.close(fig)

# 2 label distribution
fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, tk in zip(axs, TICKERS):
    g = L[L.ticker == tk]; x = np.arange(len(g)); w = 0.12; cols = {"negative": "#c0504d", "neutral": "#9a9a9a", "positive": "#4f81bd"}
    for i, c in enumerate(cols):
        ax.bar(x - 0.3 + i * w, g[f"train_{c}"] / g.n_train, w, color=cols[c], label=f"train {c}")
        ax.bar(x + 0.05 + i * w, g[f"test_{c}"] / g.n_test, w, color=cols[c], alpha=.5, hatch="//", label=f"test {c}")
    ax.set_xticks(x); ax.set_xticklabels([f"fold {labels[k]}" for k in g.fold]); ax.set_title(tk)
axs[0].set_ylabel("Share of observations"); axs[1].legend(fontsize=6, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "fig2_label_distribution.png"); plt.close(fig)

# 3 confusion matrix (best non-trivial classifier)
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2)); labs = ["neg", "neu", "pos"]
for ax, m in zip(axs, ["majority_class", "logit_tech_sent"]):
    cm = np.array(json.loads(C[(C.ticker == "ALL") & (C.model == m)].confusion.iloc[0])); ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="black" if cm[i, j] < cm.max() * .6 else "white")
    ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_yticks(range(3)); ax.set_yticklabels(labs); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(CN[m], fontsize=8)
fig.tight_layout(); fig.savefig(FIGS / "fig3_confusion.png"); plt.close(fig)

# 4 actual vs predicted
fig, axs = plt.subplots(2, 1, figsize=(8, 4.8), sharex=False)
for ax, tk in zip(axs, TICKERS):
    g = P[(P.ticker == tk) & (P.model == "ridge_tech_sent")].sort_values("date")
    ax.plot(g.date, g.y_true * 100, color="#555", lw=.7, label="Actual next-day return"); ax.plot(g.date, g.y_pred * 100, color="#d1495b", lw=1, label="Ridge (tech + sentiment) forecast")
    ax.set_title(tk); ax.set_ylabel("%")
axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIGS / "fig4_actual_vs_pred.png"); plt.close(fig)

# 5 walk-forward
fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, tk in zip(axs, TICKERS):
    for i, m in enumerate(["ar1", "ridge_tech", "ridge_tech_sent", "lgbm_tech", "lgbm_tech_sent"]):
        v = [100 * (F[(F.ticker == tk) & (F.fold == k) & (F.model == m)].MSE.iloc[0] / F[(F.ticker == tk) & (F.fold == k) & (F.model == "random_walk")].MSE.iloc[0] - 1) for k in (0, 1)]
        ax.bar(np.arange(2) + i * .15 - .3, v, .15, label=NAMES[m])
    ax.axhline(0, color="k", lw=.8); ax.set_xticks([0, 1]); ax.set_xticklabels([labels[0], labels[1]]); ax.set_title(tk)
axs[0].set_ylabel("MSE change vs random walk (%)\n(negative = better)"); axs[1].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "fig5_walk_forward.png"); plt.close(fig)

# 6 CI forest
g = S[(S.base == "random_walk") | (S.base.isin(["ridge_tech", "lgbm_tech"]))].copy(); g = g[g.ticker == "ALL"]
fig, ax = plt.subplots(figsize=(7, 3.2)); y = np.arange(len(g))[::-1]
rel = g.rel_mse_change_pct.values; base_mse = (g.mean_sqerr_diff / (g.rel_mse_change_pct / 100)).values
lo, hi = g.ci_lo.values / base_mse * 100, g.ci_hi.values / base_mse * 100
ax.errorbar(rel, y, xerr=[rel - lo, hi - rel], fmt="o", color="#33415c", capsize=3); ax.axvline(0, color="k", lw=.8)
ax.set_yticks(y); ax.set_yticklabels([f"{NAMES[a]} vs {(NAMES[b] if b != 'random_walk' else 'random walk')}" for a, b in zip(g.alt, g.base)], fontsize=7)
ax.set_xlabel("Change in MSE (%), 95% paired block-bootstrap CI (pooled)"); fig.tight_layout(); fig.savefig(FIGS / "fig6_error_ci.png"); plt.close(fig)

# 7 equity curves
E = pd.read_csv(RESULTS / "equity_curves.csv", parse_dates=["date"])
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, tk in zip(axs, TICKERS):
    for m in ["ridge_tech", "ridge_tech_sent", "lgbm_tech_sent", "ar1"]:
        e = E[(E.ticker == tk) & (E.model == m)]; ax.plot(e.date, e.equity, label=NAMES[m], lw=1)
    g = P[(P.ticker == tk) & (P.model == "random_walk")].sort_values("date"); ax.plot(g.date, np.cumprod(1 + g.y_true), "k--", lw=1, label="Buy and hold")
    ax.set_title(tk); ax.tick_params(axis="x", rotation=30)
axs[0].legend(fontsize=6, frameon=False); axs[0].set_ylabel("Growth of 1 (net of costs)"); fig.tight_layout(); fig.savefig(FIGS / "fig7_trading.png"); plt.close(fig)
print("report built")
