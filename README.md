# News sentiment and next-day return forecasts: a leakage-controlled evaluation

Author: Sohom Mandal (sole author).
Paper: `paper/main.tex` (compiled: `paper/main.pdf`). The original submission is kept in `paper/original_submission.tex` for reference.

## Run
```
pip install -r requirements.txt
python src/run_experiments.py   # walk-forward models, tests, labels, trading  -> results/
python src/make_report.py       # figures/ and paper/generated/*.tex (no numbers typed by hand)
python src/make_dpo_pairs.py    # DPO preference pairs per fold -> results/dpo_pairs/
python -m pytest -q tests       # includes the RMSE == sqrt(MSE) guard and a causality test
cd paper && tectonic main.tex   # or pdflatex/xelatex
```

## Reviewer points: where each is handled
| # | Point | Where |
|---|-------|-------|
| 1 | Remove spline; causal sentiment | `features.causal_sentiment`, test `test_sentiment_is_causal` |
| 2 | RMSE = sqrt(MSE) | `metrics.regression_metrics`, `metrics.check_table` (raises on mismatch) |
| 3 | Baselines | random walk, mean, AR(1), Ridge, LightGBM (`run_experiments.py`); plain LSTM and GAN-LSTM pending |
| 4 | Return target + metrics | next-day return; MAE, directional accuracy, correlation, precision |
| 5 | Complete label rule | `labels.make_labels` (no gap, none dropped) |
| 6 | Training-only fitting | thresholds, scalers, ridge penalty fitted per fold on train rows (last 3 rows purged) |
| 7 | Abnormal returns | stock minus SOXX (NVDA) or XLF (JPM) |
| 8 | Timing | `paper` Section 3; one-day lag; only 0.4% of items have a time of day |
| 9 | Walk-forward | `config.FOLDS` (2 expanding folds inside the news window) |
| 10 | Significance | Diebold-Mariano (HLN-corrected), paired block bootstrap, 5 seeds |
| 11 | Class-level results | `results/classification.csv`, confusion matrices, majority baseline |
| 12 | FinGPT comparison | dropped; contextual only |
| 13 | Task name | "market-impact classification" |
| 14 | Architecture text | sentiment adds an input feature (7 to 8), output unchanged |
| 15 | More stocks | not done: news file covers only NVDA and JPM, and ends June 2020 |
| 16 | Sensitivity | parameters in `config.py`; grid not yet run |
| 17 | Trading test | `results/trading.csv`, 5 bp cost |

## Not done in this version
* GAN-LSTM and DPO model training (needs the original code and a GPU). `make_dpo_pairs.py` prepares leak-free pairs.
* FinBERT scores (VADER only), more tickers, post-2020 news, sensitivity grid.
* Data limits: news ends 2020-06-11; 99.6% of headlines have no time of day.
