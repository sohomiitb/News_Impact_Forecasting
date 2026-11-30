# Reviewer-response plan: "Decoding Financial News with AI"

## Key findings from data audit (blocking)
1. Data changed: files now cover NVDA and JPM, not AMD/AT&T. 4,843 articles (paper says 17,588). All paper numbers need a full rerun.
2. News ends mid-2020 (JPM 2018-09..2020-06; NVDA 2016..2020) but prices run to 2023-12. Walk-forward on 2021-2023 would have no news. Restrict to news period or source later news.
3. Only 0.4% of articles have a timestamp; 0.1% after close. Point 8 is a stated limitation; assign news date to next session.

## Order of work
1. Decide dataset scope; update paper text to match.
2. Rerun pipeline: causal sentiment (zero / exponential decay), training-only parameters (thresholds, normalisers, scalers, temperature, hyperparameters), return target, one prediction file, assert RMSE == sqrt(MSE).
3. Baselines (random walk, mean, Ridge, LSTM, LightGBM, ARIMA) + walk-forward + Diebold-Mariano + block bootstrap + seeds.
4. Rewrite claims to match results; figures.

## Reviewer points: status
| # | Item | Plan | Status |
|---|------|------|--------|
| 1 | Remove cubic spline | zero / exp. decay / pre-prediction aggregation | todo |
| 2 | RMSE=sqrt(MSE) | regenerate from one file + assertion | todo |
| 3 | Baselines | RW, mean, Ridge, LSTM, LightGBM, ARIMA | todo |
| 4 | Return target | next-day return; MAE, directional acc, corr, precision | todo |
| 5 | Label rule | complete 3-way rule, report removals | todo |
| 6 | Training-only fitting | thresholds, normalisers, scalers, temperature, HPs | todo |
| 7 | Abnormal returns | SPY, SOXX (NVDA), XLF (JPM) | todo |
| 8 | Timing | next-session rule; limitation (0.4% timestamps) | todo |
| 9 | Walk-forward | expanding windows within news period | todo |
| 10 | Significance | DM test, paired block bootstrap, seeds | todo |
| 11 | Class-level DPO results | distribution, macro-F1, per-class, confusion matrix, majority baseline | todo |
| 12 | FinGPT comparison | contextual only unless same split | todo |
| 13 | Rename task | "market-impact classification" | todo |
| 14 | Architecture text | 7 to 8 input features, not output neurons | todo |
| 15 | More stocks | add 4-6 if news available; else limitation | deferred |
| 16 | Sensitivity | horizon 1/3/5, threshold 0.5-2.0 sd, decay, seq length, beta, epochs | reduced |
| 17 | Trading eval | simple long/short with costs | reduced |
| - | Figures / dates | replace placeholders; fix Saturday split dates | todo |

## Open need
Actual GAN-LSTM and DPO training/evaluation code (only data prep script and .tex were provided).
