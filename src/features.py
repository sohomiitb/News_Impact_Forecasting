"""Causal feature construction. Nothing here looks at t+1 or later when building features at t."""
import numpy as np
import pandas as pd
from config import *


def load_prices():
    p = pd.read_csv(DATA / "prices.csv", parse_dates=["date"])
    return p


def sentiment_daily():
    """VADER compound score of each headline, averaged by (ticker, session date)."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    a = pd.read_csv(DATA / "articles.csv", parse_dates=["date"])
    sia = SentimentIntensityAnalyzer()
    a["vader"] = a["text"].fillna("").map(lambda s: sia.polarity_scores(s)["compound"])
    d = a.groupby(["ticker", "date"]).agg(sent=("vader", "mean"), n_news=("vader", "size")).reset_index()
    return d


def causal_sentiment(dates, daily, half_life=HALF_LIFE, lag=NEWS_LAG):
    """Zero when no news ever; otherwise last score carried forward with exponential decay.
    s_t = score of news available at close of t (session dates <= t - lag), decayed by
    lambda^(days since that news). A weighted state is used so same-day multiple items are averaged
    and fresh news adds to (not replaces) a decayed carry-over:  s_t = lam*s_{t-1} + (1-lam)... -> we use
    replacement-with-decay: s_t = a_t if news at t-lag else lam*s_{t-1}.
    No value at t depends on any date after t."""
    lam = 0.5 ** (1.0 / half_life)
    m = daily.set_index("date")
    s = np.zeros(len(dates)); cnt = np.zeros(len(dates)); prev = 0.0
    for i, dt in enumerate(dates):
        j = i - lag
        if j >= 0 and dates[j] in m.index:
            prev = float(m.loc[dates[j], "sent"]); cnt[i] = float(m.loc[dates[j], "n_news"])
        else:
            prev = lam * prev
        s[i] = prev
    return s, cnt


def build_panel():
    p = load_prices()
    daily_all = sentiment_daily()
    frames = []
    for tk in TICKERS:
        x = p[p.ticker == tk].set_index("date").sort_index()
        mk = p[p.ticker == MARKET].set_index("date").sort_index()["close"]
        bm = p[p.ticker == BENCHMARK[tk]].set_index("date").sort_index()["close"]
        x = x.loc[FIRST_DATE[tk]:NEWS_END].copy()
        mk, bm = mk.reindex(x.index), bm.reindex(x.index)
        c = x["close"]
        f = pd.DataFrame(index=x.index)
        r = c.pct_change()
        f["ret1"] = r; f["ret2"] = c.pct_change(2); f["ret3"] = c.pct_change(3); f["ret5"] = c.pct_change(5)
        f["vol5"] = r.rolling(5).std(); f["vol20"] = r.rolling(20).std()
        f["hl"] = (x["high"] - x["low"]) / c
        f["oc"] = (c - x["open"]) / x["open"]
        f["vol_chg"] = np.log(x["volume"]).diff()
        f["mkt_ret1"] = mk.pct_change()
        # sentiment (causal)
        d = daily_all[daily_all.ticker == tk]
        s, cnt = causal_sentiment(list(x.index), d)
        f["sent"] = s; f["log_news"] = np.log1p(cnt)
        # targets / labels (use FUTURE data by construction; never used as features)
        f["close"] = c
        f["y"] = c.shift(-1) / c - 1                         # next-day return
        f["fwd_h"] = c.shift(-HORIZON) / c - 1               # H-day forward return
        f["bench_fwd_h"] = bm.shift(-HORIZON) / bm - 1
        f["ar_h"] = f["fwd_h"] - f["bench_fwd_h"]            # abnormal return vs sector benchmark
        f["ticker"] = tk
        frames.append(f.reset_index().rename(columns={"index": "date"}))
    return pd.concat(frames, ignore_index=True)


TECH = ["ret1", "ret2", "ret3", "ret5", "vol5", "vol20", "hl", "oc", "vol_chg", "mkt_ret1"]
SENT = ["sent", "log_news"]
