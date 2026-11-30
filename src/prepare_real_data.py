"""
prepare_real_data.py
--------------------
Builds the real input files for the market_news_llm pipeline (NVDA, JPM):

  data/prices.csv          date,ticker,open,high,low,close,volume   (NVDA, JPM + benchmarks)
  data/articles.csv        date,ticker,text,published_utc,publisher,url
  data/audit/*.csv|json    small summary files to share for analysis (no article text)

Usage (run on a machine with internet, e.g. Colab):
  pip install pandas pyarrow huggingface_hub yfinance pandas_market_calendars
  python prepare_real_data.py --news-csv /path/to/nasdaq_exteral_data.csv
  # or let it download from Hugging Face:
  python prepare_real_data.py --download

Timing rules (addresses reviewer point 8):
  * FNSPID timestamps are treated as UTC and converted to US/Eastern.
  * News published at or after 16:00 ET is assigned to the NEXT trading session.
  * Weekend/holiday news is assigned to the next trading session.
  * Articles with a date but no time are kept, flagged, and assigned to that day's
    session only if it is a trading day (otherwise the next one).
  * Duplicates are removed by URL, then by (ticker, normalized title, session date).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = ["NVDA", "JPM"]
BENCHMARKS = ["SPY", "SOXX", "XLF"]  # market, semis (NVDA), financials (JPM)
START, END = "2016-12-01", "2023-12-31"
CLOSE_HOUR_ET = 16
HF_REPO = "Zihan1004/FNSPID"
HF_FILES = {
    "all": "Stock_news/All_external.csv",           # ~5.7 GB, mostly headlines
    "nasdaq": "Stock_news/nasdaq_exteral_data.csv",  # ~23 GB, includes article text/summaries
}
# Words that indicate an article is actually about the company (not a market roundup).
COMPANY_TERMS = {
    "NVDA": ["nvidia", "nvda", "jensen huang", "geforce", "cuda"],
    "JPM": ["jpmorgan", "jp morgan", "j.p. morgan", "jpm", "chase", "dimon"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trading_calendar(start: str, end: str) -> pd.DatetimeIndex:
    try:
        import pandas_market_calendars as mcal

        days = mcal.get_calendar("NYSE").valid_days(start_date=start, end_date=end)
        return pd.DatetimeIndex(days.tz_convert(None).normalize())
    except ImportError:
        print("pandas_market_calendars not installed; using price dates as the calendar.")
        return pd.DatetimeIndex([])


# ---------------------------------------------------------------- news
def load_news(csv_path: Path, tickers: list[str]) -> pd.DataFrame:
    """Stream the (very large) FNSPID CSV and keep only the tickers we need."""
    keep = []
    cols = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Article",
            "Lsa_summary"]
    for chunk in pd.read_csv(csv_path, usecols=lambda c: c in cols, chunksize=500_000,
                             dtype=str, on_bad_lines="skip"):
        chunk = chunk[chunk["Stock_symbol"].str.upper().isin(tickers)]
        if not chunk.empty:
            keep.append(chunk)
    if not keep:
        raise ValueError("No articles found for the requested tickers.")
    return pd.concat(keep, ignore_index=True)


def assign_sessions(news: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    raw = news["Date"].astype(str).str.strip()
    ts = pd.to_datetime(raw, utc=True, errors="coerce", format="mixed")
    # "00:00:00" stamps are date-only records in FNSPID, not real midnight releases.
    midnight = raw.str.contains(r"(?:^|\s|T)00:00(?::00)?(?:\s|$|[+Z])", regex=True)
    has_time = raw.str.contains(r"\d{1,2}:\d{2}", regex=True) & ts.notna() & ~midnight
    et = ts.dt.tz_convert("America/New_York")

    # Timestamped rows use their Eastern-time date; date-only rows keep the stated
    # calendar date (converting midnight UTC to ET would wrongly shift them a day).
    date_only = pd.to_datetime(raw.str.slice(0, 10), errors="coerce", format="%Y-%m-%d")
    base_day = et.dt.tz_localize(None).dt.normalize().where(has_time, date_only)
    after_close = has_time & (et.dt.hour >= CLOSE_HOUR_ET)
    candidate = base_day + pd.to_timedelta(after_close.astype(int), unit="D")

    cal = np.array(sorted(calendar.unique()), dtype="datetime64[ns]")
    idx = np.searchsorted(cal, candidate.to_numpy(dtype="datetime64[ns]"), side="left")
    # Articles dated before the study window must be DROPPED, not snapped onto the
    # first trading day (searchsorted would otherwise map them all to cal[0]).
    cand = candidate.to_numpy(dtype="datetime64[ns]")
    in_window = candidate.notna().to_numpy() & (cand >= cal[0])
    valid = (idx < len(cal)) & in_window
    session = pd.Series(pd.NaT, index=news.index, dtype="datetime64[ns]")
    session[valid] = cal[idx[valid]]

    out = news.copy()
    out["published_utc"] = ts
    out["has_time"] = has_time
    out["after_close"] = after_close
    out["date"] = session
    return out


def clean_news(news: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    stats = {"raw_rows": int(len(news))}
    pub = news["published_utc"]
    stats["raw_date_range_by_ticker"] = {
        t: [str(g.min().date()) if g.notna().any() else None,
            str(g.max().date()) if g.notna().any() else None]
        for t, g in pub.groupby(news["Stock_symbol"].str.upper())
    }
    news = news.rename(columns={"Stock_symbol": "ticker", "Url": "url",
                                "Publisher": "publisher"})
    news["ticker"] = news["ticker"].str.upper()
    empty = pd.Series("", index=news.index)
    title = news.get("Article_title", empty).fillna("").str.strip()
    body = news.get("Article", empty).fillna("").str.strip()
    summary = news.get("Lsa_summary", empty).fillna("").str.strip()
    # Title + summary keeps inputs short for LLMs; fall back to truncated body.
    news["text"] = np.where(summary.str.len() > 0, title + ". " + summary,
                            title + ". " + body.str.slice(0, 1500))
    news["text"] = news["text"].str.strip(". ").str.strip()
    lowered = title.str.lower() + " " + summary.str.lower()
    news["mentions_company"] = False
    for tkr, terms in COMPANY_TERMS.items():
        mask = news["ticker"] == tkr
        news.loc[mask, "mentions_company"] = lowered[mask].str.contains(
            "|".join(terms), regex=True)

    news = news.dropna(subset=["date"])
    stats["dropped_no_session"] = stats["raw_rows"] - int(len(news))
    news = news[(news["date"] >= start) & (news["date"] <= end)]
    news = news[news["text"].str.len() > 20]
    stats["after_date_and_empty_filter"] = int(len(news))

    before = len(news)
    news = news.drop_duplicates(subset=["url"], keep="first") if news["url"].notna().any() else news
    news["title_norm"] = title.loc[news.index].str.lower().str.replace(r"\W+", " ", regex=True)
    news = news.drop_duplicates(subset=["ticker", "title_norm", "date"], keep="first")
    stats["duplicates_removed"] = int(before - len(news))
    stats["final_rows"] = int(len(news))

    stats["pct_mentioning_company"] = round(100 * float(news["mentions_company"].mean()), 1)
    cols = ["date", "ticker", "text", "mentions_company", "published_utc", "has_time",
            "after_close", "publisher", "url"]
    return news[[c for c in cols if c in news.columns]].sort_values(["ticker", "date"]), stats


# ---------------------------------------------------------------- prices
def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    frames = []
    for t in tickers:
        df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No price data for {t}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index().rename(columns=str.lower)
        df["ticker"] = t
        frames.append(df[["date", "ticker", "open", "high", "low", "close", "volume"]])
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    return prices


# ---------------------------------------------------------------- audit
def audit(articles: pd.DataFrame, prices: pd.DataFrame, stats: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    a = articles.copy()
    a["year"] = a["date"].dt.year
    a.groupby(["ticker", "year"]).agg(
        articles=("text", "size"), mentions_company=("mentions_company", "sum")
    ).to_csv(out / "articles_by_year.csv")
    a.groupby("ticker").head(15)[["date", "ticker", "mentions_company", "text"]].assign(
        text=lambda d: d["text"].str.slice(0, 160)
    ).to_csv(out / "sample_headlines.csv", index=False)

    daily = a.groupby(["ticker", "date"]).size().rename("n").reset_index()
    daily.to_csv(out / "articles_per_day.csv", index=False)

    main = prices[prices["ticker"].isin(TICKERS)]
    coverage = []
    for t, g in main.groupby("ticker"):
        days = set(g["date"])
        with_news = set(daily.loc[daily["ticker"] == t, "date"])
        coverage.append({"ticker": t, "trading_days": len(days),
                         "days_with_news": len(days & with_news),
                         "pct_days_with_news": round(100 * len(days & with_news) / len(days), 1)})
    pd.DataFrame(coverage).to_csv(out / "news_coverage.csv", index=False)

    for t, g in main.groupby("ticker"):
        r = g.sort_values("date")["close"].pct_change().dropna()
        stats[f"{t}_daily_vol_full_period"] = round(float(r.std()), 5)

    stats.update({
        "pct_with_timestamp": round(100 * float(a["has_time"].mean()), 1),
        "pct_after_close": round(100 * float(a["after_close"].mean()), 1),
        "first_trading_day": str(main["date"].min().date()),
        "last_trading_day": str(main["date"].max().date()),
        "trading_days_per_ticker": main.groupby("ticker")["date"].nunique().to_dict(),
        "top_publishers": a["publisher"].value_counts().head(10).to_dict()
        if "publisher" in a else {},
    })
    (out / "audit_summary.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--news-csv", type=Path, help="Local FNSPID news CSV")
    p.add_argument("--download", action="store_true", help="Download news CSV from Hugging Face")
    p.add_argument("--news-file", choices=sorted(HF_FILES), default="all",
                   help="'all' = All_external.csv (5.7 GB, headlines); "
                        "'nasdaq' = nasdaq_exteral_data.csv (23 GB, full text)")
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data",
                   help="Output folder (default: data/ next to this script)")
    args = p.parse_args()
    if not args.download and not args.news_csv:
        p.error("Provide --download (fetch FNSPID from Hugging Face) or --news-csv PATH")
    args.output = args.output.expanduser()
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Writing outputs to: {args.output}")

    if args.download:
        from huggingface_hub import hf_hub_download

        print(f"Downloading {HF_FILES[args.news_file]} from {HF_REPO} (large; first run is slow)...")
        args.news_csv = Path(hf_hub_download(HF_REPO, HF_FILES[args.news_file],
                                             repo_type="dataset"))

    prices = download_prices(TICKERS + BENCHMARKS, START, END)
    calendar = trading_calendar(START, END)
    if len(calendar) == 0:
        calendar = pd.DatetimeIndex(sorted(prices["date"].unique()))

    news = assign_sessions(load_news(args.news_csv, TICKERS), calendar)
    articles, stats = clean_news(news, START, END)

    prices_path = args.output / "prices.csv"
    articles_path = args.output / "articles.csv"
    prices.to_csv(prices_path, index=False)
    articles.to_csv(articles_path, index=False)

    stats["checksums"] = {"prices.csv": sha256(prices_path), "articles.csv": sha256(articles_path)}
    audit(articles, prices, stats, args.output / "audit")
    print(f"\nWrote {prices_path}, {articles_path}, and {args.output / 'audit'}/")


if __name__ == "__main__":
    main()