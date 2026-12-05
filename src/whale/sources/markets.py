"""Branches "crypto" and "markets": daily price history (no API keys).

crypto  - Binance public market-data mirror (data-api.binance.vision), USDT pairs, history since 2017.
markets - Yahoo Finance chart API: world indices, gold, oil, dollar, VIX, full history.

Both are incremental: a run only fetches days after the last date already in the lake.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from ..core.registry import Context, branch, source

branch("crypto", "Crypto: daily prices and volumes of the top coins")
branch("markets", "World markets: stock indices, gold, oil, dollar, volatility")

COINS = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "BNB": "BNB", "SOL": "Solana", "XRP": "XRP",
    "ADA": "Cardano", "DOGE": "Dogecoin", "TRX": "TRON", "AVAX": "Avalanche", "LINK": "Chainlink",
    "DOT": "Polkadot", "LTC": "Litecoin", "BCH": "Bitcoin Cash", "XLM": "Stellar", "ATOM": "Cosmos",
    "UNI": "Uniswap", "NEAR": "NEAR", "ETC": "Ethereum Classic", "FIL": "Filecoin", "HBAR": "Hedera",
}

INDICES = {
    "^GSPC": "S&P 500 (USA)", "^IXIC": "Nasdaq (USA)", "^DJI": "Dow Jones (USA)",
    "^GDAXI": "DAX (Germany)", "^SSMI": "SMI (Switzerland)", "^STOXX50E": "Euro Stoxx 50",
    "^FTSE": "FTSE 100 (UK)", "^N225": "Nikkei 225 (Japan)", "000001.SS": "Shanghai Composite (China)",
    "^BSESN": "Sensex (India)", "GC=F": "Gold", "CL=F": "Crude oil WTI", "DX-Y.NYB": "US dollar index",
    "^VIX": "VIX (fear index)",
    "^SP500TR": "S&P 500 total return (with dividends)",
}

DAY_MS = 86_400_000


def _last_dates(ctx: Context, table: str) -> dict[str, pd.Timestamp]:
    df = ctx.lake.read(table)
    return {} if df.empty else df.groupby("symbol")["date"].max().to_dict()


@source("crypto.binance", f"{len(COINS)} coins, daily OHLCV since 2017 (Binance)", "crypto_daily",
        ["symbol", "date"], note="USDT pairs; prices in USD")
def run_binance(ctx: Context) -> pd.DataFrame:
    f = ctx.fetcher()
    last = _last_dates(ctx, "crypto_daily")
    today_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    frames = []
    for sym, name in COINS.items():
        start = int((last[sym] - timedelta(days=3)).timestamp() * 1000) if sym in last else 0
        rows = []
        while start < today_ms:
            url = (f"https://data-api.binance.vision/api/v3/klines?symbol={sym}USDT"
                   f"&interval=1d&startTime={start}&limit=1000")
            try:
                page = json.loads(f.get(url, ttl_hours=6))
            except Exception as e:
                print(f"  ! {sym}: {e}")
                break
            if not page:
                break
            rows += page
            start = page[-1][0] + DAY_MS
            if len(page) < 1000:
                break
        if not rows:
            continue
        df = pd.DataFrame([r[:8] for r in rows],
                          columns=["t", "open", "high", "low", "close", "volume", "t_close", "volume_usd"])
        df["date"] = pd.to_datetime(df["t"], unit="ms")
        df = df[df["t_close"] < today_ms]  # only finished days
        for c in ["open", "high", "low", "close", "volume", "volume_usd"]:
            df[c] = df[c].astype(float)
        df["symbol"], df["name"] = sym, name
        frames.append(df[["symbol", "name", "date", "open", "high", "low", "close", "volume", "volume_usd"]])
        print(f"  {sym}: {len(df)} days, from {df['date'].min().date()} to {df['date'].max().date()}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@source("markets.indices", f"{len(INDICES)} indices & commodities, daily since inception (Yahoo)",
        "market_daily", ["symbol", "date"], note="index levels; gold/oil are front-month futures")
def run_indices(ctx: Context) -> pd.DataFrame:
    f = ctx.fetcher()
    last = _last_dates(ctx, "market_daily")
    hdr = {"User-Agent": "Mozilla/5.0"}  # Yahoo rejects non-browser agents
    frames = []
    for sym, name in INDICES.items():
        # range=max silently downsamples to monthly; explicit period1/period2 keeps daily bars
        p1 = int((last[sym] - timedelta(days=10)).timestamp()) if sym in last else -2208988800  # 1900
        p2 = int(datetime.now(timezone.utc).timestamp())
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
               f"?period1={p1}&period2={p2 // 3600 * 3600}&interval=1d")
        try:
            res = json.loads(f.get(url, ttl_hours=6, headers=hdr))["chart"]["result"][0]
        except Exception as e:
            print(f"  ! {sym}: {e}")
            continue
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({"date": pd.to_datetime(res["timestamp"], unit="s").normalize(),
                           "open": q["open"], "high": q["high"], "low": q["low"],
                           "close": q["close"], "volume": q["volume"]}).dropna(subset=["close"])
        df["symbol"], df["name"] = sym, name
        df["currency"] = res["meta"].get("currency", "")
        frames.append(df[["symbol", "name", "currency", "date", "open", "high", "low", "close", "volume"]])
        print(f"  {sym}: {len(df)} days, from {df['date'].min().date()} to {df['date'].max().date()}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
