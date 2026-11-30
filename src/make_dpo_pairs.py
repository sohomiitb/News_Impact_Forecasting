"""Writes DPO preference pairs per walk-forward fold (training articles only).
Chosen = market label (abnormal 3-day return, training-fitted threshold). Rejected = a random wrong label,
or the reference model's wrong prediction if you pass --ref-preds <csv with url,pred>.
Training the Llama-3-8B LoRA/DPO model itself needs a GPU and is not included in this version."""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from config import *
from labels import fit_threshold, make_labels

ap = argparse.ArgumentParser(); ap.add_argument("--ref-preds", default=None); a = ap.parse_args()
panel = pd.read_csv(RESULTS / "panel.csv", parse_dates=["date"]); art = pd.read_csv(DATA / "articles.csv", parse_dates=["date"])
ref = pd.read_csv(a.ref_preds).set_index("url")["pred"].to_dict() if a.ref_preds else {}
rng = np.random.default_rng(0); out = RESULTS / "dpo_pairs"; out.mkdir(exist_ok=True); CL = ["negative", "neutral", "positive"]
for tk in TICKERS:
    df = panel[panel.ticker == tk]
    for k, (tre, _, _) in enumerate(FOLDS):
        tr = df[df.date <= tre].dropna(subset=["ar_h"]).iloc[:-HORIZON]
        theta = fit_threshold(tr["ar_h"], THRESH_K); tr = tr.assign(lab=make_labels(tr["ar_h"].values, theta))
        m = art[(art.ticker == tk)].merge(tr[["date", "lab"]], on="date")
        with open(out / f"{tk}_fold{k}.jsonl", "w") as f:
            for _, r in m.iterrows():
                wrong = [c for c in CL if c != r.lab]; rej = ref.get(r.url)
                rej = rej if rej in wrong else rng.choice(wrong)
                f.write(json.dumps(dict(prompt=f"Classify the market impact of this headline for {tk}: {r.text}", chosen=r.lab, rejected=str(rej))) + "\n")
        print(tk, k, len(m))
