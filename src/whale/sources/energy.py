"""Branch "energy": what every country burns, generates and produces, yearly since 1900 (where available).

Source: Our World in Data energy dataset (github.com/owid/energy-data), which combines the Energy Institute
Statistical Review of World Energy, Ember and EIA. Units: TWh; per-person values in kWh.
"""
from __future__ import annotations

import io

import pandas as pd

from ..core.registry import Context, branch, source

branch("energy", "Energy: consumption, electricity and production by source and country (OWID / Energy Institute / Ember)")

URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
SOURCES = ["coal", "oil", "gas", "nuclear", "hydro", "wind", "solar", "biofuel", "other_renewable"]
COLUMNS = (
    ["population", "gdp", "primary_energy_consumption", "energy_per_capita", "energy_per_gdp",
     "electricity_generation", "electricity_demand", "per_capita_electricity", "net_elec_imports",
     "coal_production", "oil_production", "gas_production", "greenhouse_gas_emissions",
     "low_carbon_share_energy", "renewables_share_energy", "fossil_share_energy",
     "low_carbon_share_elec", "renewables_share_elec", "fossil_share_elec"]
    + [f"{s}_consumption" for s in SOURCES] + [f"{s}_electricity" for s in SOURCES if s != "other_renewable"]
)


@source("energy.owid", "Energy by country and year: mix, electricity, production (TWh)", "energy_yearly",
        ["country", "year"], note="rows without iso_code are regions / groups (World, Europe, ...)")
def run_owid(ctx: Context) -> pd.DataFrame:
    raw = ctx.fetcher().get(URL, ttl_hours=24 * 7)
    df = pd.read_csv(io.BytesIO(raw))
    keep = [c for c in COLUMNS if c in df.columns]
    missing = sorted(set(COLUMNS) - set(keep))
    if missing:
        print(f"  ! columns not in the file any more: {', '.join(missing)}")
    df = df[["country", "iso_code", "year"] + keep].rename(columns={"iso_code": "iso3"})
    df = df.dropna(subset=keep, how="all")
    last = df[df.country == "World"].dropna(subset=["primary_energy_consumption"]).year.max()
    print(f"  {len(df)} rows, {df.iso3.nunique()} countries + {df[df.iso3.isna()].country.nunique()} groups, "
          f"{df.year.min()}..{df.year.max()}; world primary energy until {last}")
    return df
