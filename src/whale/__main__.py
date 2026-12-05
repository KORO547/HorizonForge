"""CLI of the whale. See src/whale/__init__.py for examples."""
from __future__ import annotations

import argparse
import sys
import time

try:
    from dotenv import load_dotenv
except ImportError:  # optional
    load_dotenv = None

from .core.registry import BRANCHES, REPO, SOURCES, Context, default_universe
from .sources import PLANNED


def tree(ctx: Context) -> None:
    runs = ctx.lake.last_runs()
    print("HorizonForge Whale  (lake: data/whale/lake)")
    names = list(BRANCHES)
    for bi, b in enumerate(names):
        last_b = bi == len(names) - 1 and not PLANNED
        print(f"{'└──' if last_b else '├──'} {b}: {BRANCHES[b]}")
        leaves = [s for s in SOURCES.values() if s.branch == b]
        for li, s in enumerate(leaves):
            pre = "    " if last_b else "│   "
            elbow = "└──" if li == len(leaves) - 1 else "├──"
            state = ""
            if s.key in runs.index:
                r = runs.loc[s.key]
                state = f"  [{r['status']}, {int(r['rows_total'])} rows, {r['time_utc']} UTC]"
            missing = [e for e in s.needs_env if not ctx.env(e)]
            if missing:
                state += f"  (needs {', '.join(missing)})"
            print(f"{pre}{elbow} {s.key:<12} {s.title}{state}")
    for i, (b, d) in enumerate(PLANNED.items()):
        print(f"{'└──' if i == len(PLANNED) - 1 else '├──'} {b}: {d}  (planned)")


def select(target: str) -> list[str]:
    if target == "all":
        keys = list(SOURCES)
    elif target in BRANCHES:
        keys = [k for k, s in SOURCES.items() if s.branch == target]
    elif target in SOURCES:
        keys = [target]
    else:
        sys.exit(f"unknown source or branch: {target}. Try: python -m src.whale tree")
    # dependencies first
    ordered: list[str] = []

    def add(k):
        for d in SOURCES[k].depends:
            add(d)
        if k not in ordered:
            ordered.append(k)
    for k in keys:
        add(k)
    return ordered


def run(ctx: Context, target: str) -> int:
    failed = 0
    for key in select(target):
        s = SOURCES[key]
        missing = [e for e in s.needs_env if not ctx.env(e)]
        if missing:
            print(f"- {key}: skipped, set {', '.join(missing)} (see module doc)")
            ctx.lake.log_run(key, "skipped", 0, len(ctx.lake.read(s.table)), f"missing {missing}")
            continue
        n = f"{len(ctx.tickers)} tickers" if s.per_ticker else "global"
        print(f"> {key} ({n}) -> {s.table}")
        t0 = time.time()
        try:
            df = s.fn(ctx)
            new, total = ctx.lake.upsert(s.table, df, s.keys)
        except Exception as e:
            failed += 1
            print(f"  FAILED: {e}")
            ctx.lake.log_run(key, "failed", 0, len(ctx.lake.read(s.table)), str(e))
            continue
        print(f"  ok: +{new} new rows, {total} total, {time.time() - t0:.0f}s")
        ctx.lake.log_run(key, "ok", new, total)
    return failed


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if load_dotenv:
        load_dotenv(REPO / ".env")
    ap = argparse.ArgumentParser(prog="python -m src.whale", description="HorizonForge Whale — data intake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tree", help="show branches, sources and what is stored")
    r = sub.add_parser("run", help="run a source, a branch or 'all'")
    r.add_argument("target")
    r.add_argument("--tickers", help="comma list; default = all tickers in data/raw/stocks/sp500")
    r.add_argument("--limit", type=int, help="only the first N tickers")
    r.add_argument("--offline", action="store_true", help="use cache only, no network")
    q = sub.add_parser("sql", help="ask the lake a SQL question (DuckDB), e.g. \"select count(*) from crypto_daily\"")
    q.add_argument("query")
    a = ap.parse_args(argv)

    if a.cmd == "sql":
        from .core.db import connect
        connect().sql(a.query).show(max_width=200)
        return 0

    if a.cmd == "tree":
        tree(Context(tickers=[]))
        return 0
    tickers = a.tickers.upper().split(",") if a.tickers else default_universe()
    if a.limit:
        tickers = tickers[: a.limit]
    return 1 if run(Context(tickers=tickers, offline=a.offline), a.target) else 0


if __name__ == "__main__":
    sys.exit(main())
