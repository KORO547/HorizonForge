"""Phase 2: do the "zones" on the website actually help? An honest test.

Rules (parameters fixed in advance, not fitted):
  hold    buy & hold
  zone    buy when the price is in the bottom third of its 1-year range, sell when it reaches the top third
  trend   hold only while the price is above its 200-day average, otherwise cash

Honesty rules:
  * a decision on day t uses only data up to day t and is executed at the close of day t+1
  * costs on every switch: 0.10% crypto, 0.05% indices / gold
  * cash earns 0% (no interest) and index prices exclude dividends; both make timing rules look a bit
    better relative to holding than in reality would be, so a "win" here still needs care
  * robustness: other thresholds / averages are shown too, and results are split by period

Also: average return over the next 12 months, depending on the zone the market was in (descriptive).

    python scripts/zone_backtest.py        -> results/zones/*.csv, summary in docs/stats.json via build_site
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.whale.core.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "zones"

ASSETS = {  # symbol -> (table, English, Russian, cost per switch)
    "^GSPC": ("market_daily", "S&P 500", "S&P 500", 0.0005),
    "^GDAXI": ("market_daily", "DAX", "DAX", 0.0005),
    "^SSMI": ("market_daily", "SMI", "SMI", 0.0005),
    "^N225": ("market_daily", "Nikkei 225", "Nikkei 225", 0.0005),
    "GC=F": ("market_daily", "Gold", "Золото", 0.0005),
    "BTC": ("crypto_daily", "Bitcoin", "Биткоин", 0.0010),
    "ETH": ("crypto_daily", "Ethereum", "Эфириум", 0.0010),
}
PERIODS = {
    "^GSPC": [("1929", "1949"), ("1950", "1974"), ("1975", "1999"), ("2000", "2026")],
    "BTC": [("2018", "2021"), ("2022", "2026")],
    "ETH": [("2018", "2021"), ("2022", "2026")],
}


def load(con, sym: str, table: str) -> pd.Series:
    df = con.execute(f"select date, close from {table} where symbol = ? order by date", [sym]).df()
    return df.set_index("date")["close"].astype(float)


def features(close: pd.Series) -> pd.DataFrame:
    lo = close.rolling("365D").min()
    hi = close.rolling("365D").max()
    f = pd.DataFrame({"close": close, "pos": 100 * (close - lo) / (hi - lo)})
    f["ok"] = close.index >= close.index[0] + pd.Timedelta(days=365)  # full 1-year window available
    for n in (100, 150, 200, 250):
        f[f"ma{n}"] = close.rolling(n).mean()
    return f


def zone_position(pos: pd.Series, low: float, high: float) -> pd.Series:
    """1 after pos <= low, 0 after pos >= high, otherwise keep the previous state (start: in the market)."""
    state, out = 1.0, []
    for p in pos.to_numpy():
        if p <= low:
            state = 1.0
        elif p >= high:
            state = 0.0
        out.append(state)
    return pd.Series(out, index=pos.index)


def run(close: pd.Series, held: pd.Series, cost: float) -> pd.Series:
    """Daily strategy returns; held[t] is decided at day t and earns the return of day t+1."""
    r = close.pct_change().fillna(0)
    pos = held.shift(1).fillna(0)
    switches = pos.diff().abs().fillna(pos.iloc[0])
    return pos * r - switches * cost


def stats(ret: pd.Series, held: pd.Series) -> dict:
    eq = (1 + ret).cumprod()
    years = (ret.index[-1] - ret.index[0]).days / 365.25
    per_year = len(ret) / years
    vol = ret.std() * np.sqrt(per_year)
    cagr = eq.iloc[-1] ** (1 / years) - 1
    return {
        "cagr": 100 * cagr,
        "max_dd": 100 * (eq / eq.cummax() - 1).min(),
        "sharpe": (ret.mean() * per_year) / vol if vol > 0 else 0.0,
        "in_market": 100 * held.mean(),
        "trades": int(held.diff().abs().sum()),
        "growth": float(eq.iloc[-1]),
    }


def strategies(f: pd.DataFrame, cost: float, zone=(33, 67), ma=200) -> dict:
    close = f["close"]
    held = {
        "hold": pd.Series(1.0, index=f.index),
        "zone": zone_position(f["pos"], *zone),
        "trend": (close > f[f"ma{ma}"]).astype(float),
    }
    return {k: (run(close, h, cost), h) for k, h in held.items()}


def forward_by_zone(f: pd.DataFrame) -> dict:
    """Average and share-of-positive 12-month forward return by zone (overlapping windows: descriptive only)."""
    nxt = f["close"].reindex(f.index + pd.Timedelta(days=365), method="ffill").to_numpy()
    fwd = pd.Series(nxt / f["close"].to_numpy() - 1, index=f.index)
    fwd[f.index > f.index[-1] - pd.Timedelta(days=365)] = np.nan
    zone = pd.cut(f["pos"], [-1, 33, 67, 101], labels=["low", "mid", "high"])
    out = {}
    for z in ["low", "mid", "high"]:
        x = fwd[(zone == z) & f["ok"]].dropna()
        out[z] = {"avg": 100 * x.mean(), "median": 100 * x.median(), "pos_share": 100 * (x > 0).mean(), "n_days": len(x)}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    main_rows, robust_rows, period_rows, fwd_rows = [], [], [], []
    for sym, (table, en, ru, cost) in ASSETS.items():
        f = features(load(con, sym, table))
        f = f[f["ok"] & f["ma250"].notna()]
        start, end = f.index[0].date(), f.index[-1].date()

        for name, (ret, held) in strategies(f, cost).items():
            main_rows.append({"symbol": sym, "en": en, "ru": ru, "rule": name, "start": str(start), "end": str(end),
                              **stats(ret, held)})

        for z in [(20, 80), (25, 75), (33, 67), (40, 60)]:
            ret, held = strategies(f, cost, zone=z)["zone"]
            robust_rows.append({"symbol": sym, "rule": "zone", "param": f"{z[0]}/{z[1]}", **stats(ret, held)})
        for n in (100, 150, 200, 250):
            ret, held = strategies(f, cost, ma=n)["trend"]
            robust_rows.append({"symbol": sym, "rule": "trend", "param": f"MA{n}", **stats(ret, held)})

        full = strategies(f, cost)
        for a, b in PERIODS.get(sym, []):
            for name, (ret, held) in full.items():
                s = stats(ret[a:b], held[a:b])
                period_rows.append({"symbol": sym, "period": f"{a}–{b}", "rule": name, **s})

        for z, v in forward_by_zone(f).items():
            fwd_rows.append({"symbol": sym, "en": en, "ru": ru, "zone": z, **v})
        print(f"{en}: {start} .. {end}")

    main_df, robust_df = pd.DataFrame(main_rows), pd.DataFrame(robust_rows)
    period_df, fwd_df = pd.DataFrame(period_rows), pd.DataFrame(fwd_rows)
    for name, df in [("main", main_df), ("robustness", robust_df), ("periods", period_df), ("forward_by_zone", fwd_df)]:
        df.round(3).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps({
        "main": main_df.round(2).to_dict("records"),
        "periods": period_df.round(2).to_dict("records"),
        "forward": fwd_df.round(1).to_dict("records"),
        "robust": robust_df.round(2).to_dict("records"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    pd.set_option("display.width", 200)
    cols = ["en", "rule", "cagr", "max_dd", "sharpe", "in_market", "trades"]
    print("\n== Full period ==\n", main_df[cols].round(1).to_string(index=False))
    print("\n== Robustness ==\n", robust_df[["symbol", "rule", "param", "cagr", "max_dd", "sharpe"]].round(1).to_string(index=False))
    print("\n== By period ==\n", period_df[["symbol", "period", "rule", "cagr", "max_dd", "sharpe"]].round(1).to_string(index=False))
    print("\n== 12-month forward return by zone ==\n", fwd_df[["en", "zone", "avg", "median", "pos_share", "n_days"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
