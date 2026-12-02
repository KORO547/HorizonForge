"""The lake: one parquet file per table, upserted by key columns, plus a run log."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class Lake:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, table: str) -> Path:
        return self.root / f"{table}.parquet"

    def exists(self, table: str) -> bool:
        return self.path(table).exists()

    def read(self, table: str) -> pd.DataFrame:
        p = self.path(table)
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    def upsert(self, table: str, df: pd.DataFrame, keys: list[str]) -> tuple[int, int]:
        """Merge df into table; new rows win on duplicate keys. Returns (new_rows, total_rows)."""
        if df is None or df.empty:
            return 0, len(self.read(table))
        old = self.read(table)
        before = len(old.drop_duplicates(keys)) if not old.empty else 0
        merged = pd.concat([old, df], ignore_index=True) if not old.empty else df
        merged = merged.drop_duplicates(keys, keep="last").reset_index(drop=True)
        merged.to_parquet(self.path(table), index=False)
        return len(merged) - before, len(merged)

    def log_run(self, source: str, status: str, rows_new: int, rows_total: int, note: str = "") -> None:
        row = pd.DataFrame([{
            "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "source": source, "status": status,
            "rows_new": rows_new, "rows_total": rows_total, "note": note[:300],
        }])
        log = self.root / "_runs.csv"
        row.to_csv(log, mode="a", header=not log.exists(), index=False)

    def last_runs(self) -> pd.DataFrame:
        log = self.root / "_runs.csv"
        if not log.exists():
            return pd.DataFrame()
        return pd.read_csv(log).groupby("source").tail(1).set_index("source")
