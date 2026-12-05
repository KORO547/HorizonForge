"""Phase 2: do the "zones" on the website actually help? An honest test.

Rules (parameters fixed in advance, not fitted):
  hold    buy & hold
  zone    buy when the price is in the bottom third of its 1-year range, sell when it reaches the top third
  trend   hold only while the price is above its 200-day average, otherwise cash

Honesty rules:
  * a decision on day t uses only data up to day t and is executed at the close of day t+1
  * costs on every switch: 0.10% crypto, 0.05% indices / gold
  * cash earns the local short-term rate (FRED: US T-bill, German / Swiss interbank, Japanese call rate)
  * dividends: S&P 500 via Shiller dividend yield (before 1988) and the S&P 500 total-return index (since 1988);
    DAX is already a total-return index; SMI and Nikkei are price indices (dividends missing -> hold is understated)
  * robustness: other thresholds / averages, results by period, and the trend rule on 25 markets it was not
    designed on ("new markets")

Signals always use the price index; returns use total return where we have it.

    python scripts/zone_backtest.py   -> results/zones/*.csv + summary.json (read by scripts/build_site.py)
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

US, DE, CH, JP = ["TB3MS"], ["IR3TIB01DEM156N"], ["IR3TIB01CHM156N", "IR3TIB01DEM156N"], ["IRSTCI01JPM156N", "INTDSRJPM193N"]

ASSETS = {  # symbol -> (table, English, Russian, cost per switch, cash rate, dividends note)
    "^GSPC": ("market_daily", "S&P 500", "S&P 500", 0.0005, US, "total return"),
    "^GDAXI": ("market_daily", "DAX", "DAX", 0.0005, DE, "total return index"),
    "^SSMI": ("market_daily", "SMI", "SMI", 0.0005, CH, "no dividends"),
    "^N225": ("market_daily", "Nikkei 225", "Nikkei 225", 0.0005, JP, "no dividends"),
    "GC=F": ("market_daily", "Gold", "Золото", 0.0005, US, ""),
    "BTC": ("crypto_daily", "Bitcoin", "Биткоин", 0.0010, US, ""),
    "ETH": ("crypto_daily", "Ethereum", "Эфириум", 0.0010, US, ""),
}
NEW_MARKETS = {  # trend rule only, never looked at while choosing the rules; price indices, approx. cash rate
    "^IXIC": ("market_daily", "Nasdaq", US), "^DJI": ("market_daily", "Dow Jones", US),
    "^FTSE": ("market_daily", "FTSE 100", DE), "^STOXX50E": ("market_daily", "Euro Stoxx 50", DE),
    "000001.SS": ("market_daily", "Shanghai", US), "^BSESN": ("market_daily", "Sensex", US),
    # oil (CL=F) left out: the futures price went below zero in April 2020, percentage returns break there
    **{c: ("crypto_daily", c, US) for c in ["BNB", "SOL", "XRP", "ADA", "DOGE", "TRX", "AVAX", "LINK", "DOT", "LTC",
                                            "BCH", "XLM", "ATOM", "UNI", "NEAR", "ETC", "FIL", "HBAR"]},
}
PERIODS = {
    "^GSPC": [("1929", "1949"), ("1950", "1974"), ("1975", "1999"), ("2000", "2026")],
    "BTC": [("2018", "2021"), ("2022", "2026")],
    "ETH": [("2018", "2021"), ("2022", "2026")],
}


def load(con, sym: str, table: str) -> pd.Series:
    df = con.execute(f"select date, close from {table} where symbol = ? order by date", [sym]).df()
    return df.set_index("date")["close"].astype(float)


def rate(con, ids: list[str], index: pd.DatetimeIndex) -> pd.Series:
    """Annual % rate on each day of index: first series in ids that has a value (monthly, carried forward); else 0."""
    out = pd.Series(np.nan, index=index)
    for sid in ids:
        m = con.execute("select date, value from macro_fred where series = ? order by date", [sid]).df()
        s = m.set_index("date")["value"].reindex(index, method="ffill")
        s[index < m["date"].min()] = np.nan
        out = out.fillna(s)
    return out.fillna(0.0)


def total_return(con, sym: str, close: pd.Series) -> pd.Series:
    r = close.pct_change().fillna(0)
    if sym != "^GSPC":
        return r
    sh = con.execute("select date, dividend / price as dy from shiller_monthly where dividend is not null order by date").df()
    dy = sh.set_index("date")["dy"].reindex(close.index, method="ffill").fillna(0)
    gap = close.index.to_series().diff().dt.days.fillna(0)
    r = r + dy * gap / 365.0
    tr = load(con, "^SP500TR", "market_daily").pct_change()
    later = r.index >= tr.index[1]
    r[later] = tr.reindex(r.index[later]).fillna(0)
    return r


def features(con, sym: str, table: str, cash_ids: list[str]) -> pd.DataFrame:
    close = load(con, sym, table)
    lo, hi = close.rolling("365D").min(), close.rolling("365D").max()
    f = pd.DataFrame({"close": close, "pos": 100 * (close - lo) / (hi - lo)})
    f["ret"] = total_return(con, sym, close)
    gap = close.index.to_series().diff().dt.days.fillna(0)
    f["cash"] = rate(con, cash_ids, close.index) / 100 * gap / 365.0
    for n in (100, 150, 200, 250):
        f[f"ma{n}"] = close.rolling(n).mean()
    ok = (close.index >= close.index[0] + pd.Timedelta(days=365)) & f["ma250"].notna()
    return f[ok]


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


def run(f: pd.DataFrame, held: pd.Series, cost: float) -> pd.Series:
    """Daily strategy returns; held[t] is decided at day t and earns day t+1 (asset if in, cash if out)."""
    pos = held.shift(1).fillna(1.0)  # start invested, like hold
    switches = pos.diff().abs().fillna(0)
    return pos * f["ret"] + (1 - pos) * f["cash"] - switches * cost


def stats(ret: pd.Series, held: pd.Series, cash: pd.Series) -> dict:
    eq = (1 + ret).cumprod()
    years = (ret.index[-1] - ret.index[0]).days / 365.25
    per_year = len(ret) / years
    vol = ret.std() * np.sqrt(per_year)
    return {
        "cagr": 100 * (eq.iloc[-1] ** (1 / years) - 1),
        "max_dd": 100 * (eq / eq.cummax() - 1).min(),
        "sharpe": ((ret - cash).mean() * per_year) / vol if vol > 0 else 0.0,  # excess over cash
        "in_market": 100 * held.mean(),
        "trades": int(held.diff().abs().sum()),
        "growth": float(eq.iloc[-1]),
    }


def strategies(f: pd.DataFrame, cost: float, zone=(33, 67), ma=200) -> dict:
    held = {
        "hold": pd.Series(1.0, index=f.index),
        "zone": zone_position(f["pos"], *zone),
        "trend": (f["close"] > f[f"ma{ma}"]).astype(float),
    }
    return {k: (run(f, h, cost), h) for k, h in held.items()}


def forward_by_zone(f: pd.DataFrame) -> dict:
    """Share of positive and median 12-month forward price change by zone (overlapping windows: descriptive)."""
    nxt = f["close"].reindex(f.index + pd.Timedelta(days=365), method="ffill").to_numpy()
    fwd = pd.Series(nxt / f["close"].to_numpy() - 1, index=f.index)
    fwd[f.index > f.index[-1] - pd.Timedelta(days=365)] = np.nan
    zone = pd.cut(f["pos"], [-1, 33, 67, 101], labels=["low", "mid", "high"])
    out = {}
    for z in ["low", "mid", "high"]:
        x = fwd[zone == z].dropna()
        out[z] = {"avg": 100 * x.mean(), "median": 100 * x.median(), "pos_share": 100 * (x > 0).mean(), "n_days": len(x)}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    main_rows, robust_rows, period_rows, fwd_rows, new_rows = [], [], [], [], []
    for sym, (table, en, ru, cost, cash_ids, div) in ASSETS.items():
        f = features(con, sym, table, cash_ids)
        start, end = f.index[0].date(), f.index[-1].date()
        full = strategies(f, cost)
        for name, (ret, held) in full.items():
            main_rows.append({"symbol": sym, "en": en, "ru": ru, "rule": name, "start": str(start), "end": str(end),
                              "dividends": div, **stats(ret, held, f["cash"])})
        for z in [(20, 80), (25, 75), (33, 67), (40, 60)]:
            ret, held = strategies(f, cost, zone=z)["zone"]
            robust_rows.append({"symbol": sym, "rule": "zone", "param": f"{z[0]}/{z[1]}", **stats(ret, held, f["cash"])})
        for n in (100, 150, 200, 250):
            ret, held = strategies(f, cost, ma=n)["trend"]
            robust_rows.append({"symbol": sym, "rule": "trend", "param": f"MA{n}", **stats(ret, held, f["cash"])})
        for a, b in PERIODS.get(sym, []):
            for name, (ret, held) in full.items():
                period_rows.append({"symbol": sym, "period": f"{a}–{b}", "rule": name,
                                    **stats(ret[a:b], held[a:b], f["cash"][a:b])})
        for z, v in forward_by_zone(f).items():
            fwd_rows.append({"symbol": sym, "en": en, "ru": ru, "zone": z, **v})
        print(f"{en}: {start} .. {end}")

    for sym, (table, en, cash_ids) in NEW_MARKETS.items():
        f = features(con, sym, table, cash_ids)
        if len(f) < 500:
            continue
        cost = 0.0010 if table == "crypto_daily" else 0.0005
        s = strategies(f, cost)
        h, t = stats(*s["hold"], f["cash"]), stats(*s["trend"], f["cash"])
        new_rows.append({"symbol": sym, "name": en, "kind": "crypto" if table == "crypto_daily" else "market",
                         "start": str(f.index[0].date()), "hold_cagr": h["cagr"], "trend_cagr": t["cagr"],
                         "hold_dd": h["max_dd"], "trend_dd": t["max_dd"], "hold_sharpe": h["sharpe"], "trend_sharpe": t["sharpe"]})

    main_df, robust_df, period_df = pd.DataFrame(main_rows), pd.DataFrame(robust_rows), pd.DataFrame(period_rows)
    fwd_df, new_df = pd.DataFrame(fwd_rows), pd.DataFrame(new_rows)
    for name, df in [("main", main_df), ("robustness", robust_df), ("periods", period_df),
                     ("forward_by_zone", fwd_df), ("new_markets", new_df)]:
        df.round(3).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    def wins(df):
        return {"n": len(df), "return": int((df.trend_cagr > df.hold_cagr).sum()),
                "drawdown": int((df.trend_dd > df.hold_dd).sum()), "sharpe": int((df.trend_sharpe > df.hold_sharpe).sum())}
    new_summary = {k: wins(new_df[new_df.kind == k]) for k in ("market", "crypto")}
    (OUT / "summary.json").write_text(json.dumps({
        "main": main_df.round(2).to_dict("records"), "periods": period_df.round(2).to_dict("records"),
        "forward": fwd_df.round(1).to_dict("records"), "robust": robust_df.round(2).to_dict("records"),
        "new_markets": new_df.round(1).to_dict("records"), "new_summary": new_summary,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n== Full period ==\n", main_df[["en", "rule", "cagr", "max_dd", "sharpe", "in_market", "trades"]].round(1).to_string(index=False))
    print("\n== Robustness ==\n", robust_df[["symbol", "rule", "param", "cagr", "max_dd", "sharpe"]].round(1).to_string(index=False))
    print("\n== By period ==\n", period_df[["symbol", "period", "rule", "cagr", "max_dd", "sharpe"]].round(1).to_string(index=False))
    print("\n== New markets (trend vs hold) ==\n", new_df.round(1).to_string(index=False))
    print("\n== Trend beats hold on new markets ==\n", json.dumps(new_summary))


if __name__ == "__main__":
    main()
