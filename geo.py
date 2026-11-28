"""Neighbourhood geography + per-neighbourhood statistics for the Insights page.

IMPORTANT: the Ames dataset has NO coordinates.  ``COORDS`` below are APPROXIMATE
positions of each neighbourhood inside Ames, Iowa (placed by hand from the city layout).
They are good enough to show where places are relative to each other, but they are not
survey data - edit the numbers here if you have exact ones.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TARGET = "SalePrice"
AMES = (42.0308, -93.6319)  # (lat, lon) of Ames, Iowa

# neighbourhood code -> (lat, lon)   -- approximate!
COORDS: dict[str, tuple[float, float]] = {
    "Blmngtn": (42.0005, -93.6330), "Blueste": (42.0120, -93.6460), "BrDale": (42.0520, -93.6050),
    "BrkSide": (42.0300, -93.6060), "ClearCr": (42.0330, -93.6700), "CollgCr": (42.0180, -93.6500),
    "Crawfor": (42.0190, -93.6280), "Edwards": (42.0200, -93.6680), "Gilbert": (42.1070, -93.6500),
    "IDOTRR": (42.0200, -93.6150), "MeadowV": (42.0000, -93.6420), "Mitchel": (41.9950, -93.6100),
    "NAmes": (42.0500, -93.6150), "NoRidge": (42.0575, -93.6500), "NPkVill": (42.0490, -93.6240),
    "NridgHt": (42.0610, -93.6560), "NWAmes": (42.0470, -93.6700), "OldTown": (42.0260, -93.6120),
    "SWISU": (42.0190, -93.6560), "Sawyer": (42.0100, -93.6230), "SawyerW": (42.0050, -93.6300),
    "Somerst": (42.0500, -93.6600), "StoneBr": (42.0590, -93.6440), "Timber": (41.9950, -93.6550),
    "Veenker": (42.0410, -93.6510),
}

METRICS = {  # column in stats table -> (label, kind)
    "Median": ("Median price", "usd"),
    "PricePerSqFt": ("Price per sq ft", "usd2"),
    "AvgQual": ("Average quality (1-10)", "num"),
    "AvgAge": ("Average house age (yrs)", "num"),
    "AvgArea": ("Average living area (sq ft)", "num0"),
    "Count": ("Number of sales", "int"),
}


def fmt(value: float, kind: str) -> str:
    if pd.isna(value):
        return "-"
    return {"usd": f"${value:,.0f}", "usd2": f"${value:,.1f}", "num": f"{value:,.1f}",
            "num0": f"{value:,.0f}", "int": f"{value:,.0f}"}[kind]


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 6371.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dphi, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def neighborhood_stats(d: pd.DataFrame) -> pd.DataFrame:
    """One row per neighbourhood (index = code) with prices, size, quality, age and coordinates."""
    if "Neighborhood" not in d:
        return pd.DataFrame()
    g = d.groupby("Neighborhood")
    out = pd.DataFrame({
        "Count": g[TARGET].size(), "Median": g[TARGET].median(), "Mean": g[TARGET].mean(),
        "Std": g[TARGET].std(), "Min": g[TARGET].min(), "Max": g[TARGET].max(),
        "Q1": g[TARGET].quantile(0.25), "Q3": g[TARGET].quantile(0.75),
    })
    if "GrLivArea" in d:
        pp = (d[TARGET] / d["GrLivArea"].replace(0, np.nan)).groupby(d["Neighborhood"]).median()
        out["PricePerSqFt"] = pp
        out["AvgArea"] = g["GrLivArea"].mean()
    if "OverallQual" in d:
        out["AvgQual"] = g["OverallQual"].mean()
    if "YrSold" in d and "YearBuilt" in d:
        out["AvgAge"] = (d["YrSold"] - d["YearBuilt"]).clip(lower=0).groupby(d["Neighborhood"]).mean()
    out["lat"] = [COORDS.get(n, (np.nan, np.nan))[0] for n in out.index]
    out["lon"] = [COORDS.get(n, (np.nan, np.nan))[1] for n in out.index]
    out["Rank"] = out["Median"].rank(ascending=False, method="min").astype(int)
    return out


def city_summary(d: pd.DataFrame) -> dict:
    row = {"Count": len(d), "Median": d[TARGET].median(), "Mean": d[TARGET].mean()}
    if "GrLivArea" in d:
        row["PricePerSqFt"] = (d[TARGET] / d["GrLivArea"].replace(0, np.nan)).median()
        row["AvgArea"] = d["GrLivArea"].mean()
    if "OverallQual" in d:
        row["AvgQual"] = d["OverallQual"].mean()
    if "YrSold" in d and "YearBuilt" in d:
        row["AvgAge"] = (d["YrSold"] - d["YearBuilt"]).clip(lower=0).mean()
    return row


def nearest(stats: pd.DataFrame, name: str, n: int = 3) -> pd.DataFrame:
    """The n closest neighbourhoods to ``name`` with distance and price difference."""
    if name not in stats.index or pd.isna(stats.loc[name, "lat"]):
        return pd.DataFrame(columns=["Neighborhood", "Distance km", "Median", "Diff %"])
    here = (stats.loc[name, "lat"], stats.loc[name, "lon"])
    rows = []
    for other, r in stats.drop(index=name).dropna(subset=["lat"]).iterrows():
        rows.append({"Neighborhood": other, "Distance km": haversine_km(here, (r["lat"], r["lon"])),
                     "Median": r["Median"], "Diff %": 100 * (r["Median"] / stats.loc[name, "Median"] - 1)})
    t = pd.DataFrame(rows, columns=["Neighborhood", "Distance km", "Median", "Diff %"])
    return t.sort_values("Distance km").head(n).reset_index(drop=True)


def compare(stats: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    rows = []
    for col, (label, kind) in METRICS.items():
        if col not in stats:
            continue
        va, vb = stats.loc[a, col], stats.loc[b, col]
        diff = 100 * (vb / va - 1) if va else np.nan
        rows.append({"Metric": label, a: fmt(va, kind), b: fmt(vb, kind),
                     f"{b} vs {a}": "-" if pd.isna(diff) else f"{diff:+.0f}%"})
    return pd.DataFrame(rows)


def bubble_sizes(count: pd.Series, lo: float = 14, hi: float = 44) -> list[float]:
    c = np.sqrt(count.astype(float))
    span = c.max() - c.min()
    s = lo + (c - c.min()) / span * (hi - lo) if span else pd.Series(0.5 * (lo + hi), index=count.index)
    return s.tolist()
