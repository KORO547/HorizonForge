"""Branch "history": long-run data — the first bricks of the Chronicle.

shiller - Robert Shiller's monthly US stock market data since 1871 (Yale): S&P price, dividends, earnings,
          CPI, 10-year rate, CAPE. Used for dividends in the zone test and for 150-year history.
"""
from __future__ import annotations

import io

import pandas as pd

from ..core.registry import Context, branch, source

branch("history", "Long-run history: 150 years of US markets (Shiller); more layers to come")

COLS = {0: "date_frac", 1: "price", 2: "dividend", 3: "earnings", 4: "cpi", 6: "gs10", 12: "cape"}


@source("history.shiller", "Shiller monthly S&P data since 1871 (price, dividend, earnings, CPI, CAPE)",
        "shiller_monthly", ["date"], note="dividends/earnings lag a few months behind prices")
def run_shiller(ctx: Context) -> pd.DataFrame:
    raw = ctx.fetcher().get("http://www.econ.yale.edu/~shiller/data/ie_data.xls", ttl_hours=24 * 7)
    d = pd.read_excel(io.BytesIO(raw), sheet_name="Data", header=None, skiprows=8)
    d = d[list(COLS)].rename(columns=COLS)
    d["date_frac"] = pd.to_numeric(d["date_frac"], errors="coerce")
    d = d.dropna(subset=["date_frac"])
    year = d["date_frac"].astype(int)
    month = ((d["date_frac"] - year) * 100).round().astype(int)  # 1871.1 means October (".1" = 10)
    d["date"] = pd.to_datetime(dict(year=year, month=month, day=1))
    for c in ["price", "dividend", "earnings", "cpi", "gs10", "cape"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.drop(columns="date_frac").dropna(subset=["price"])
    print(f"  {len(d)} months, {d['date'].min():%Y-%m} .. {d['date'].max():%Y-%m}; "
          f"dividends until {d.dropna(subset=['dividend'])['date'].max():%Y-%m}")
    return d[["date", "price", "dividend", "earnings", "cpi", "gs10", "cape"]]
