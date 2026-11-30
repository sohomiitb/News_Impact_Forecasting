import numpy as np
import pandas as pd
from scipy import stats


def regression_metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    mse = float(np.mean(e ** 2)); rmse = float(np.sqrt(mse)); mae = float(np.mean(np.abs(e)))
    out = dict(n=len(y), MSE=mse, RMSE=rmse, MAE=mae)
    assert abs(rmse ** 2 - mse) < 1e-12 * max(1, mse), "RMSE != sqrt(MSE)"   # consistency guard
    nz = yhat != 0
    out["DirAcc"] = float(np.mean(np.sign(yhat[nz]) == np.sign(y[nz]))) if nz.any() else np.nan
    out["Corr"] = float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 0 else np.nan
    pos = yhat > 0; neg = yhat < 0
    out["Prec_up"] = float(np.mean(y[pos] > 0)) if pos.any() else np.nan
    out["Prec_down"] = float(np.mean(y[neg] < 0)) if neg.any() else np.nan
    return out


def check_table(df):
    """Program check: reject any table whose RMSE column is not sqrt(MSE)."""
    bad = df[~np.isclose(df["RMSE"] ** 2, df["MSE"], rtol=1e-9, atol=1e-15)]
    if len(bad):
        raise ValueError(f"Inconsistent RMSE/MSE in {len(bad)} rows:\n{bad}")


def diebold_mariano(e1, e2, h=1):
    """DM test on squared-error differences d = e1^2 - e2^2 (H0: equal accuracy), Newey-West variance,
    Harvey-Leybourne-Newbold small-sample correction. Negative statistic => model 1 more accurate."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    T = len(d); dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * (1 - stats.t.cdf(abs(dm), df=T - 1))
    return float(dm), float(p)


def block_bootstrap_ci(d, block=10, n_boot=2000, seed=0, alpha=0.05):
    """Moving-block bootstrap CI for mean of paired loss differences d."""
    rng = np.random.default_rng(seed); d = np.asarray(d); T = len(d)
    nb = int(np.ceil(T / block)); starts = np.arange(T - block + 1)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, nb)])[:T]
        means[b] = d[idx].mean()
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def classification_report(y_true, y_pred, labels=("negative", "neutral", "positive")):
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score, accuracy_score, f1_score
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(labels), zero_division=0)
    return dict(
        accuracy=accuracy_score(y_true, y_pred), balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0),
        weighted_f1=f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0),
        per_class={l: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i])) for i, l in enumerate(labels)},
        confusion=confusion_matrix(y_true, y_pred, labels=list(labels)).tolist())
