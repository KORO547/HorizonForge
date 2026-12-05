"""Branch "trade": who sells what to whom — the first links of the world-economy graph.

Source: UN Comtrade public preview API (no key). Limits: ~1 request/s, max 500 rows per answer and a call
quota that refills after a while — so several countries go into one request, the biggest economies first,
and on "quota" the run waits and continues. One common year (YEAR) keeps the network comparable.
trade.areas     - Comtrade country codes -> ISO3, names, group flags
trade.partners  - each country's exports to every partner (total, US$), latest year it reported
trade.products  - each country's exports to the world by product chapter (HS 2-digit, ~97 chapters)

Exports reported by the exporter. A country that did not report that year is missing as an exporter,
but still appears as a partner of the others (mirror data can fill it later).
"""
from __future__ import annotations

import json
import re
import time

import pandas as pd

from ..core.registry import Context, branch, source

branch("trade", "Trade: exports of every country by partner and by product (UN Comtrade)")

REF = "https://comtradeapi.un.org/files/v1/app/reference"
API = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
YEAR = 2023  # most recent year almost every country has reported


def _areas(f) -> pd.DataFrame:
    rows = json.loads(f.get(f"{REF}/Reporters.json", ttl_hours=24 * 30))["results"]
    df = pd.DataFrame([{"code": r["reporterCode"], "iso3": r.get("reporterCodeIsoAlpha3"), "name": r["reporterDesc"],
                        "is_group": bool(r.get("isGroup")), "until": r.get("entryExpiredDate")} for r in rows])
    return df


def _reporters(ctx: Context, f) -> pd.DataFrame:
    """Countries (no groups), biggest economies first (IMF GDP), so a cut-off run still has the important ones."""
    a = _areas(f)
    a = a[~a.is_group & a.until.isna() & a.iso3.notna() & (a.code != 0)].copy()
    imf = ctx.lake.read("imf_weo")
    if not imf.empty:
        gdp = imf[(imf.indicator == "NGDPD") & (imf.year == YEAR)].set_index("iso3")["value"]
        a["gdp"] = a.iso3.map(gdp).fillna(0)
        a = a.sort_values("gdp", ascending=False)
    return a


def _get(f, params: str, waits: int = 8) -> list:
    """One API call; on 'out of quota' wait as long as the server says (max ~1 h in total), then retry."""
    url = f"{API}?{params}"
    for _ in range(waits):
        try:
            return json.loads(f.get(url, ttl_hours=24 * 30)).get("data") or []
        except Exception as e:
            if "403" not in str(e):
                raise
            body = f.session.get(url, timeout=60).text
            m = re.search(r"(\d\d):(\d\d):(\d\d)", body)
            wait = (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + 15) if m else 600
            print(f"  ... quota used up, waiting {wait // 60} min", flush=True)
            time.sleep(min(wait, 3600))
    raise RuntimeError("Comtrade quota did not refill")


def _batches(codes: list[int], size: int):
    for i in range(0, len(codes), size):
        yield codes[i:i + size]


@source("trade.areas", "UN Comtrade country codes, ISO3 and group flags", "trade_areas", ["code"])
def run_areas(ctx: Context) -> pd.DataFrame:
    df = _areas(ctx.fetcher())
    print(f"  {len(df)} areas, {int((~df.is_group).sum())} countries")
    return df


@source("trade.partners", f"exports of each country to every partner, {YEAR}", "trade_partners",
        ["reporter", "partner", "year"], note="slow: ~200 requests to UN Comtrade")
def run_partners(ctx: Context) -> pd.DataFrame:
    f = ctx.fetcher()
    reps = _reporters(ctx, f)
    iso = dict(zip(_areas(f).code, _areas(f).iso3))
    rows = []
    for i, batch in enumerate(_batches(list(reps.code), 2), 1):  # ~230 partners each -> 2 per answer (< 500 rows)
        try:
            rows += _get(f, f"reporterCode={','.join(map(str, batch))}&period={YEAR}&flowCode=X&cmdCode=TOTAL")
        except Exception as e:
            print(f"  ! {batch}: {e}")
        if i % 20 == 0:
            print(f"  {2 * i}/{len(reps)} countries ...", flush=True)
    out = pd.DataFrame([{"reporter": iso.get(x["reporterCode"]), "partner": iso.get(x["partnerCode"]) or str(x["partnerCode"]),
                         "partner_code": x["partnerCode"], "year": YEAR, "value_usd": x["primaryValue"]}
                        for x in rows if x.get("primaryValue") and x["partnerCode"] != 0])  # 0 = World total
    print(f"  {out.reporter.nunique() if len(out) else 0} exporters, {len(out)} links")
    return out


@source("trade.products", f"exports of each country by product chapter (HS2), {YEAR}",
        "trade_products", ["reporter", "hs2", "year"], note="slow: ~200 requests to UN Comtrade")
def run_products(ctx: Context) -> pd.DataFrame:
    f = ctx.fetcher()
    hs = json.loads(f.get(f"{REF}/HS.json", ttl_hours=24 * 30))["results"]
    names = {h["id"]: h["text"].split(" - ", 1)[-1] for h in hs if len(str(h["id"])) == 2 and str(h["id"]).isdigit()}
    reps = _reporters(ctx, f)
    iso = dict(zip(_areas(f).code, _areas(f).iso3))
    rows = []
    for i, batch in enumerate(_batches(list(reps.code), 5), 1):  # ~97 chapters each -> 5 per answer
        try:
            rows += _get(f, f"reporterCode={','.join(map(str, batch))}&period={YEAR}&flowCode=X&cmdCode=AG2&partnerCode=0")
        except Exception as e:
            print(f"  ! {batch}: {e}")
        if i % 10 == 0:
            print(f"  {5 * i}/{len(reps)} countries ...", flush=True)
    out = pd.DataFrame([{"reporter": iso.get(x["reporterCode"]), "hs2": str(x["cmdCode"]).zfill(2),
                         "product": names.get(str(x["cmdCode"]).zfill(2), ""), "year": YEAR,
                         "value_usd": x["primaryValue"]} for x in rows if x.get("primaryValue")])
    print(f"  {out.reporter.nunique() if len(out) else 0} exporters, {len(out)} product rows")
    return out
