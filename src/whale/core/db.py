"""DuckDB over the lake: every parquet table becomes a SQL view. No server, nothing copied.

    from src.whale.core.db import connect
    con = connect()
    con.sql("select symbol, max(date) from crypto_daily group by 1").show()
"""
from __future__ import annotations

from pathlib import Path

import duckdb

from .registry import WHALE_DIR


def connect(lake: Path = WHALE_DIR / "lake") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()  # in memory; the data stays in the parquet files
    for p in sorted(Path(lake).glob("*.parquet")):
        con.execute(f"create view {p.stem} as select * from read_parquet('{p.as_posix()}')")
    return con
