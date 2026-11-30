# Does news sentiment help predict stock returns?

Author: Sohom Mandal. Repository: https://github.com/sohomiitb/News_Impact_Forecasting

A simple idea tested on market data: add a causal headline-sentiment signal to price-based features and check, out of sample, whether next-day return forecasts for NVDA and JPM improve.

## Method in brief
* Sentiment: VADER score per headline, averaged by session, zero when there is no news, otherwise carried forward with exponential decay after a one-day lag (`src/features.py`).
* Target: next-day return. Labels for the classification test: three-day abnormal return against SOXX (NVDA) or XLF (JPM), with a training-fitted threshold and a three-class rule that covers every case (`src/labels.py`).
* Models: random walk, historical mean, AR(1), Ridge, LightGBM, with and without sentiment. Walk-forward expanding windows; everything fitted on training rows only.
* Tests: Diebold-Mariano (Harvey-Leybourne-Newbold correction), paired block bootstrap, five seeds, class-level metrics, simple long/short trading test with costs.
* Guard: every table is rejected if RMSE differs from sqrt(MSE) (`src/metrics.py`).

## Run
```
pip install -r requirements.txt
python src/run_experiments.py   # results/*.csv
python src/make_report.py       # figures/ and paper/generated/*.tex
python -m pytest -q tests
cd paper && tectonic main.tex   # or pdflatex / xelatex
```

## Data
`data/prices.csv` (OHLCV for NVDA, JPM, SPY, SOXX, XLF) and `data/articles.csv` (4,843 headlines from FNSPID, news ends June 2020). `src/prepare_real_data.py` rebuilds them; `data/audit/` documents coverage, filtering counts and checksums.

## Future work
More stocks and news after 2020, FinBERT scores, sensitivity over horizon / threshold / half-life / lag, exact handling of after-close news, richer trading tests.
