"""Central configuration. Every choice that could be tuned is declared here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

TICKERS = ["NVDA", "JPM"]
BENCHMARK = {"NVDA": "SOXX", "JPM": "XLF"}   # sector benchmark (abnormal returns)
MARKET = "SPY"

# News coverage ends in mid-2020 (see data/news_coverage.csv, data/articles_by_year.csv),
# so every experiment is restricted to the window in which news exists.
NEWS_END = "2020-06-10"
# Expanding-window walk-forward: (train_end, test_start, test_end)
FOLDS = [
    ("2019-06-28", "2019-07-01", "2019-12-31"),
    ("2019-12-31", "2020-01-02", "2020-06-10"),
]
FIRST_DATE = {"NVDA": "2016-12-01", "JPM": "2018-09-17"}  # first date with news per ticker

HORIZON = 3            # label horizon (trading days)
THRESH_K = 1.0         # label threshold = THRESH_K * training std of abnormal returns
HALF_LIFE = 3.0        # sentiment decay half-life in trading days
NEWS_LAG = 1           # news dated session s is usable for predictions made at close of s+NEWS_LAG
SEEDS = [0, 1, 2, 3, 4]
COST_BPS = 5.0         # one-way transaction cost for the trading test
BLOCK = 10             # block length for the paired block bootstrap
N_BOOT = 2000
