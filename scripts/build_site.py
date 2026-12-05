"""Build the HorizonForge website (docs/index.html, served by GitHub Pages).

Numbers come from the Whale lake (data/whale/lake) and the honest backtest (results/honest_backtest).
Run after `python -m src.whale run all` to refresh:  python scripts/build_site.py
"""
from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAKE = ROOT / "data" / "whale" / "lake"
RES = ROOT / "results" / "honest_backtest"
OUT = ROOT / "docs" / "index.html"
REPO = "https://github.com/horizonforge-data/HorizonForge"

STRATEGIES = [  # (row in summary.csv, English label, highlight)
    ("Ежедневно, топ-20", "Daily top-20", False),
    ("Ежедневно, топ-20 (без комиссии)", "Daily top-20, before costs", False),
    ("Раз в неделю, топ-20, буфер 40", "Weekly top-20, buffer 40", True),
    ("Раз в месяц, топ-20, буфер 40", "Monthly top-20, buffer 40", False),
    ("SPY buy & hold", "SPY buy &amp; hold", False),
    ("Равновесный (все акции)", "Equal-weight, all stocks", False),
]
MACRO = [  # series, label, unit, decimals
    ("DGS10", "10-year Treasury", "%", 2),
    ("T10Y2Y", "10y – 2y spread", "pp", 2),
    ("FEDFUNDS", "Fed funds rate", "%", 2),
    ("VIXCLS", "VIX", "", 1),
    ("DCOILWTICO", "WTI oil", "$", 1),
    ("BAMLH0A0HYM2", "High-yield spread", "pp", 2),
]


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def lake_stats() -> dict:
    def rd(name):
        p = LAKE / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    f, fl, m, n = rd("sec_facts"), rd("sec_filings"), rd("macro_fred"), rd("news_headlines")
    runs = pd.read_csv(LAKE / "_runs.csv") if (LAKE / "_runs.csv").exists() else pd.DataFrame()
    macro = []
    for sid, label, unit, dec in MACRO:
        s = m[m.series == sid].sort_values("date") if not m.empty else pd.DataFrame()
        if s.empty:
            continue
        last = s.iloc[-1]
        year_ago = s[s.date <= last.date - pd.Timedelta(days=365)]
        delta = last.value - year_ago.iloc[-1].value if not year_ago.empty else None
        macro.append((label, unit, dec, last.value, delta, last.date))
    return {
        "facts": len(f), "companies": f.ticker.nunique() if not f.empty else 0,
        "filings": len(fl), "macro": len(m), "series": m.series.nunique() if not m.empty else 0,
        "news": len(n), "news_tickers": n.ticker.nunique() if not n.empty else 0,
        "since": int(f.filed.min().year) if not f.empty else None,
        "updated": runs.time_utc.max()[:10] if not runs.empty else "—",
        "macro_rows": macro,
    }


def macro_cards(rows) -> str:
    out = []
    for label, unit, dec, val, delta, date in rows:
        v = f"{'$' if unit == '$' else ''}{val:.{dec}f}{unit if unit not in ('$',) else ''}"
        if delta is None:
            d = ""
        else:
            arrow = "▲" if delta > 0 else "▼" if delta < 0 else "•"
            d = f'<span class="delta">{arrow} {abs(delta):.{dec}f} vs 1y ago</span>'
        out.append(f'<div class="macro"><p class="k">{label}</p><p class="v">{v}</p>{d}'
                   f'<p class="date">{date:%d %b %Y}</p></div>')
    return "\n".join(out)


def results_table() -> str:
    df = pd.read_csv(RES / "summary.csv", index_col=0, encoding="utf-8-sig")
    rows = []
    for key, label, hi in STRATEGIES:
        r = df.loc[key]
        cagr = r["CAGR, %"]
        rows.append(
            f'<tr class="{"hi" if hi else ""}"><td>{label}</td>'
            f'<td class="{"neg" if cagr < 0 else ""}">{cagr:+.1f}%</td>'
            f'<td>{r["Sharpe"]:.2f}</td><td>{r["Макс. просадка, %"]:.1f}%</td></tr>'
        )
    return "\n".join(rows)


def build() -> str:
    s = lake_stats()
    tiles = [
        (fmt(s["facts"]), "fundamental facts", f"from 10-K / 10-Q reports of {s['companies']} companies"),
        (fmt(s["filings"]), "SEC filings", "annual reports, 8-K news, insider trades"),
        (fmt(s["macro"]), "macro data points", f"{s['series']} FRED series, back to 1919"),
        (fmt(s["news"]), "news headlines", f"for {s['news_tickers']} tickers, growing every run"),
    ]
    tiles_html = "\n".join(
        f'<div class="tile"><p class="num">{n}</p><p class="lbl">{l}</p><p class="sub">{d}</p></div>' for n, l, d in tiles)
    return TEMPLATE.format(
        tiles=tiles_html, updated=html.escape(s["updated"]), macro=macro_cards(s["macro_rows"]),
        results=results_table(), repo=REPO, built=datetime.now(timezone.utc).strftime("%d %b %Y"),
    )


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>HorizonForge — the market whale</title>
<meta name="description" content="HorizonForge: a data whale that swallows company reports, filings, macro data and news — and tests honestly whether any of it predicts stocks.">
<style>
:root {{
  --bg: #04101c; --bg2: #071a2c; --card: rgba(255,255,255,.04); --line: rgba(255,255,255,.10);
  --text: #e6f0f8; --muted: #8ba3b8; --accent: #38bdf8; --accent2: #f5b14c; --neg: #f87171; --pos: #4ade80;
  color-scheme: dark;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
a {{ color: var(--accent); }}
.wrap {{ max-width: 1080px; margin: 0 auto; padding-inline: 20px; }}
header.hero {{ background: radial-gradient(ellipse at 70% 0%, #0e4a73 0%, transparent 60%),
  linear-gradient(180deg, var(--bg2), var(--bg)); padding-block: 72px 56px; border-bottom: 1px solid var(--line); }}
.eyebrow {{ text-transform: uppercase; letter-spacing: .3em; font-size: 13px; color: var(--accent); margin: 0; }}
h1 {{ font-size: clamp(40px, 7vw, 72px); line-height: 1.05; margin: 12px 0 16px; letter-spacing: -.02em; }}
h1 span {{ color: var(--accent2); }}
.lead {{ font-size: clamp(18px, 2.4vw, 21px); color: #c3d4e2; max-width: 720px; margin: 0; }}
.cta {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 28px; }}
.btn {{ display: inline-block; padding: 10px 18px; border-radius: 999px; text-decoration: none; font-weight: 600;
  border: 1px solid var(--line); color: var(--text); }}
.btn.primary {{ background: var(--accent); color: #032033; border-color: var(--accent); }}
section {{ padding-block: 56px; border-bottom: 1px solid var(--line); }}
h2 {{ font-size: clamp(26px, 3.6vw, 34px); margin: 0 0 8px; letter-spacing: -.01em; }}
.intro {{ color: var(--muted); max-width: 720px; margin: 0 0 28px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
.tile, .macro, .branch {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 20px; }}
.num {{ font-size: 34px; font-weight: 800; margin: 0; color: var(--accent); font-variant-numeric: tabular-nums; }}
.lbl {{ margin: 2px 0 0; font-weight: 600; }}
.sub, .date {{ margin: 4px 0 0; color: var(--muted); font-size: 14px; }}
.updated {{ color: var(--muted); font-size: 14px; margin-top: 16px; }}
.tree {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; }}
.branch h3 {{ margin: 0 0 6px; font-size: 18px; }}
.branch p {{ margin: 0; color: #c3d4e2; font-size: 15px; }}
.tag {{ display: inline-block; font-size: 12px; padding: 2px 10px; border-radius: 999px; margin-bottom: 10px;
  background: rgba(74,222,128,.12); color: var(--pos); }}
.tag.plan {{ background: rgba(245,177,76,.12); color: var(--accent2); }}
.split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 32px; align-items: start; }}
@media (max-width: 820px) {{ .split {{ grid-template-columns: 1fr; }} }}
.verdict {{ font-size: 22px; font-weight: 700; margin: 0 0 12px; }}
.verdict span {{ color: var(--accent2); }}
.story p {{ margin: 0 0 12px; color: #c3d4e2; }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 16px; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; min-width: 420px; }}
th, td {{ text-align: right; padding: 10px 14px; border-bottom: 1px solid var(--line); }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ color: var(--muted); font-weight: 600; font-size: 14px; }}
tr:last-child td {{ border-bottom: 0; }}
tr.hi td {{ background: rgba(56,189,248,.08); font-weight: 600; }}
td.neg {{ color: var(--neg); }}
figure {{ margin: 0; }}
figure img {{ width: 100%; border-radius: 16px; border: 1px solid var(--line); background: #fff; }}
figcaption {{ color: var(--muted); font-size: 14px; margin-top: 8px; }}
.quality {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 16px; }}
.quality div {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; font-size: 14px; }}
.quality b {{ color: var(--accent); }}
.macros {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
.macro .k {{ margin: 0; color: var(--muted); font-size: 14px; }}
.macro .v {{ margin: 2px 0; font-size: 26px; font-weight: 800; font-variant-numeric: tabular-nums; }}
.delta {{ font-size: 13px; color: #c3d4e2; }}
ol.road {{ counter-reset: r; list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }}
ol.road li {{ counter-increment: r; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 14px 16px 14px 56px; position: relative; }}
ol.road li::before {{ content: counter(r, decimal-leading-zero); position: absolute; left: 16px; top: 14px;
  color: var(--accent2); font-weight: 800; }}
ol.road b {{ display: block; }}
ol.road span {{ color: var(--muted); font-size: 15px; }}
footer {{ padding-block: 36px; color: var(--muted); font-size: 14px; }}
code {{ background: rgba(255,255,255,.08); padding: 1px 6px; border-radius: 6px; font-size: 14px; }}
</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <p class="eyebrow">HorizonForge</p>
    <h1>The market <span>whale</span>.</h1>
    <p class="lead">A research engine that swallows company reports, SEC filings, macro data and news —
      and then tests, honestly, whether any of it can pick stocks that beat the market.</p>
    <div class="cta">
      <a class="btn primary" href="{repo}">View the code on GitHub</a>
      <a class="btn" href="#results">See the honest results</a>
    </div>
  </div>
</header>

<section>
  <div class="wrap">
    <h2>What the whale has swallowed</h2>
    <p class="intro">Everything lives in one local data lake. Every number from a company report keeps the date it
      was filed, so a backtest only sees what the market actually knew on that day.</p>
    <div class="tiles">
{tiles}
    </div>
    <p class="updated">Last whale run: {updated}</p>
  </div>
</section>

<section>
  <div class="wrap">
    <h2>One trunk, many branches</h2>
    <p class="intro">Each data provider is a branch on a shared trunk: a polite HTTP client with per-site rate
      limits, retries and a disk cache. Adding a new source means adding one module.</p>
    <div class="tree">
      <div class="branch"><span class="tag">live</span><h3>SEC EDGAR</h3>
        <p>Fundamentals from XBRL (revenue, margins, debt, cash flow, R&amp;D…), every filing with links, ticker→CIK map.</p></div>
      <div class="branch"><span class="tag">live</span><h3>Macro</h3>
        <p>Treasury yields, Fed funds, CPI, unemployment, VIX, oil, dollar index, credit spreads from FRED.</p></div>
      <div class="branch"><span class="tag">live</span><h3>News</h3>
        <p>Yahoo Finance and Google News headlines per ticker; history accumulates with each run.</p></div>
      <div class="branch"><span class="tag plan">next</span><h3>More to swallow</h3>
        <p>Earnings dates &amp; surprises, GDELT world events, insider trades in dollars, European and Swiss reports.</p></div>
    </div>
  </div>
</section>

<section id="results">
  <div class="wrap">
    <h2>The honest result</h2>
    <div class="split">
      <div class="story">
        <p class="verdict">Does the model beat the market? <span>Not yet.</span></p>
        <p>My first results looked brilliant: AUC 0.74 and +112%. They were wrong — the model was tested on data
          it had already seen, the time split was sorted by ticker instead of date, and some features were constant.</p>
        <p>Rebuilt as a purged walk-forward backtest (2019–2026, ~183 US stocks, monthly retraining, 0.1% costs),
          the edge disappeared. The best variant earns 11.5% a year — less than simply holding SPY.</p>
        <p>Trading daily turns a +24.7% paper return into −13.6%: costs eat everything. That lesson alone was worth it.</p>
        <div class="quality">
          <div>1-day AUC <b>0.508</b></div><div>5-day AUC <b>0.499</b></div><div>20-day AUC <b>0.494</b></div>
        </div>
      </div>
      <div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Strategy, 2019–2026</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th></tr></thead>
            <tbody>
{results}
            </tbody>
          </table>
        </div>
      </div>
    </div>
    <figure style="margin-top:32px">
      <img src="honest_backtest_equity.png" alt="Equity curves of the model strategies versus SPY and equal-weight, log scale">
      <figcaption>Growth of $1, log scale: model strategies vs SPY and an equal-weight portfolio.</figcaption>
    </figure>
  </div>
</section>

<section>
  <div class="wrap">
    <h2>Macro pulse</h2>
    <p class="intro">Latest values the whale pulled from FRED, with the change over the past year.</p>
    <div class="macros">
{macro}
    </div>
  </div>
</section>

<section>
  <div class="wrap">
    <h2>What comes next</h2>
    <ol class="road">
      <li><b>Feed the reports to the model</b><span>Revenue growth, margins, debt and valuation as point-in-time features — then the same honest backtest.</span></li>
      <li><b>Run the whale every day</b><span>So news and filings accumulate into a real history.</span></li>
      <li><b>Grow new branches</b><span>Earnings surprises, insider trades, GDELT events, European reports.</span></li>
      <li><b>A cost-aware objective</b><span>Optimise what is left after trading costs, not raw accuracy.</span></li>
    </ol>
  </div>
</section>

<footer>
  <div class="wrap">
    <p>Built with Python, pandas, LightGBM, scikit-learn and parquet. Data: SEC EDGAR, FRED, Yahoo Finance, Google News.</p>
    <p>Research project, not investment advice. · <a href="{repo}">GitHub</a> · Page built {built}.</p>
  </div>
</footer>

</body>
</html>
"""

if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print("written", OUT.relative_to(ROOT))
