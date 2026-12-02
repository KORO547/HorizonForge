"""Branch "news": headlines per ticker from public RSS feeds.

RSS only shows the most recent items, so history is built by running the whale regularly
(e.g. daily). `fetched_utc` records when the whale first saw a headline.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import pandas as pd

from ..core.registry import Context, branch, source

branch("news", "News headlines per company (accumulates over time)")


def _parse_rss(raw: bytes, ticker: str, feed: str) -> list[dict]:
    root = ET.fromstring(raw)
    now = datetime.now(timezone.utc)
    rows = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not title or not link:
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            published = None
        src = item.find("source")
        rows.append({"ticker": ticker, "feed": feed, "published_utc": published, "title": title, "link": link,
                     "publisher": (src.text or "").strip() if src is not None else feed, "fetched_utc": now})
    return rows


def _run_feed(ctx: Context, feed: str, url_for) -> pd.DataFrame:
    f = ctx.fetcher("Mozilla/5.0 (compatible; HorizonForge-Whale/0.1)")
    rows = []
    for t in ctx.tickers:
        try:
            got = _parse_rss(f.get(url_for(t), ttl_hours=3), t, feed)
        except Exception as e:
            print(f"  ! {t}: {e}")
            continue
        rows += got
        print(f"  {t}: {len(got)} headlines")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["published_utc"] = pd.to_datetime(df["published_utc"], utc=True, errors="coerce")
    # keep the first time we saw each headline
    old = ctx.lake.read("news_headlines")
    if not old.empty:
        seen = old.set_index("link")["fetched_utc"]
        df["fetched_utc"] = df["link"].map(seen).fillna(df["fetched_utc"])
    df["fetched_utc"] = pd.to_datetime(df["fetched_utc"], utc=True)
    return df


@source("news.yahoo", "Yahoo Finance headlines per ticker", "news_headlines", ["link"], per_ticker=True)
def run_yahoo(ctx: Context) -> pd.DataFrame:
    return _run_feed(ctx, "yahoo",
                     lambda t: f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={t}&region=US&lang=en-US")


@source("news.google", "Google News headlines per ticker", "news_headlines", ["link"], per_ticker=True)
def run_google(ctx: Context) -> pd.DataFrame:
    return _run_feed(ctx, "google",
                     lambda t: f"https://news.google.com/rss/search?q={quote_plus(t + ' stock')}&hl=en-US&gl=US&ceid=US:en")
