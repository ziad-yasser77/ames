"""Data layer for the EDA page: loading, profiling, statistics and insights.

Everything here is plain pandas / numpy / scipy (no Streamlit or Plotly needed),
so it can be unit-tested on its own.  The page ``pages/2_EDA.py`` only draws it.

The column groups and the outlier rule mirror the project notebook.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # Streamlit is optional so the module can be tested without it
    import streamlit as st
    _cache_data = st.cache_data
except Exception:  # pragma: no cover
    def _cache_data(func=None, **_kw):
        return func if func is not None else (lambda f: f)

TARGET = "SalePrice"
ID_COL = "Id"
DATA_DIR = ROOT / "data"
LOCAL_CSV = DATA_DIR / "train.csv"
DEFAULT_DATA_URL = ("https://raw.githubusercontent.com/vbabashov/house-prices/"
                    "refs/heads/main/data/raw/train.csv")

# Same lists as notebook section 4
ORDINAL_FEATURES = [
    "LotShape", "Utilities", "LandSlope", "ExterQual", "ExterCond", "BsmtQual", "BsmtCond",
    "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "HeatingQC", "Electrical", "KitchenQual",
    "Functional", "FireplaceQu", "GarageFinish", "GarageQual", "GarageCond", "PavedDrive",
    "PoolQC", "Fence", "OverallQual", "OverallCond",
]
NOMINAL_EXTRA = ["MSSubClass"]

# In the Ames data a missing value in these columns means "the house has no such feature"
NA_MEANS_ABSENT = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond", "PoolQC",
    "Fence", "MiscFeature",
]

KEY_VARIABLES = {
    "SalePrice": "Target - sale price in USD.",
    "OverallQual": "Overall material and finish quality (1 = very poor, 10 = very excellent).",
    "GrLivArea": "Above-ground living area (sq ft).",
    "TotalBsmtSF": "Total basement area (sq ft).",
    "GarageCars": "Garage capacity in cars.",
    "GarageArea": "Garage area (sq ft).",
    "1stFlrSF": "First-floor area (sq ft).",
    "YearBuilt": "Original construction year.",
    "FullBath": "Full bathrooms above grade.",
    "Neighborhood": "Physical location inside Ames city limits.",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _validate(df: pd.DataFrame) -> pd.DataFrame:
    if TARGET not in df.columns:
        raise ValueError(f"The file has no '{TARGET}' column - it does not look like the Ames "
                         f"train.csv (columns found: {', '.join(map(str, df.columns[:8]))}...).")
    if len(df) < 20:
        raise ValueError("The file has fewer than 20 rows - not enough for an EDA.")
    return df


@_cache_data(show_spinner="Loading the dataset...")
def load_local(path: str = str(LOCAL_CSV), mtime: float = 0.0) -> pd.DataFrame:
    """``mtime`` is only part of the cache key, so editing the file refreshes the data."""
    return _validate(pd.read_csv(path))


@_cache_data(show_spinner="Downloading the Ames dataset...", ttl=3600)
def load_url(url: str = DEFAULT_DATA_URL) -> pd.DataFrame:
    return _validate(pd.read_csv(url))


@_cache_data(show_spinner="Reading the uploaded file...")
def load_bytes(raw: bytes) -> pd.DataFrame:
    return _validate(pd.read_csv(io.BytesIO(raw)))


# --------------------------------------------------------------------------- #
# Column typing / profiling
# --------------------------------------------------------------------------- #
def classify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Numerical / ordinal / nominal groups exactly as in notebook section 4."""
    feats = [c for c in df.columns if c not in (ID_COL, TARGET)]
    ordinal = [c for c in ORDINAL_FEATURES if c in feats]
    obj = df[feats].select_dtypes(include=["object", "string", "category"]).columns.tolist()
    nominal = sorted((set(obj) | {c for c in NOMINAL_EXTRA if c in feats}) - set(ordinal))
    num_all = df[feats].select_dtypes(include=[np.number]).columns.tolist()
    numerical = [c for c in num_all if c not in ordinal and c not in nominal]
    return {"numerical": numerical, "ordinal": ordinal, "nominal": nominal}


def kind_of(col: str, groups: dict[str, list[str]]) -> str:
    for k, cols in groups.items():
        if col in cols:
            return k
    return "target" if col == TARGET else "other"


def overview(df: pd.DataFrame, groups: dict[str, list[str]]) -> dict:
    cells = df.size
    miss = int(df.isna().sum().sum())
    feat_cols = [c for c in df.columns if c != ID_COL]
    dup = int(df.duplicated(subset=feat_cols).sum())
    miss_cols = int((df.isna().sum() > 0).sum())
    return {
        "rows": len(df), "cols": df.shape[1],
        "n_numerical": len(groups["numerical"]), "n_ordinal": len(groups["ordinal"]),
        "n_nominal": len(groups["nominal"]),
        "missing_cells": miss, "missing_pct": 100 * miss / cells if cells else 0.0,
        "cols_with_missing": miss_cols, "duplicates": dup,
        "memory_mb": df.memory_usage(deep=True).sum() / 1024 ** 2,
        "completeness": 100 - 100 * miss / cells if cells else 100.0,
    }


def column_profile(df: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        r = {
            "Column": c, "Type": kind_of(c, groups), "dtype": str(s.dtype),
            "Missing": int(s.isna().sum()), "Missing %": round(100 * s.isna().mean(), 2),
            "Unique": int(s.nunique(dropna=True)),
            "Mean": np.nan, "Std": np.nan, "Min": np.nan, "Median": np.nan, "Max": np.nan,
            "Skew": np.nan, "Top value": "",
        }
        if pd.api.types.is_numeric_dtype(s):
            r.update(Mean=s.mean(), Std=s.std(), Min=s.min(), Median=s.median(), Max=s.max(),
                     Skew=s.skew())
        if s.notna().any():
            r["Top value"] = str(s.mode(dropna=True).iloc[0])
        rows.append(r)
    out = pd.DataFrame(rows)
    num_cols = ["Mean", "Std", "Min", "Median", "Max", "Skew"]
    out[num_cols] = out[num_cols].astype(float).round(3)
    return out


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().sum()
    m = m[m > 0].sort_values(ascending=False)
    t = pd.DataFrame({"Column": m.index, "Missing": m.values,
                      "Missing %": (100 * m.values / len(df)).round(2)})
    t["Meaning"] = np.where(t["Column"].isin(NA_MEANS_ABSENT),
                            "Feature absent (NA = none)", "Truly missing - needs imputing")
    return t.reset_index(drop=True)


def dominant_columns(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Columns where a single value covers >= threshold of the rows (little information)."""
    rows = []
    for c in df.columns:
        if c == ID_COL or df[c].notna().sum() == 0:
            continue
        vc = df[c].value_counts(normalize=True, dropna=False)
        if vc.iloc[0] >= threshold:
            rows.append({"Column": c, "Dominant value": str(vc.index[0]),
                         "Share %": round(100 * float(vc.iloc[0]), 1)})
    t = pd.DataFrame(rows, columns=["Column", "Dominant value", "Share %"])
    return t.sort_values("Share %", ascending=False).reset_index(drop=True)


def data_quality_score(ov: dict) -> float:
    """Simple 0-100 score: completeness minus a duplicate penalty."""
    dup_pct = 100 * ov["duplicates"] / max(ov["rows"], 1)
    return float(max(0.0, min(100.0, ov["completeness"] - 2 * dup_pct)))


# --------------------------------------------------------------------------- #
# Target / distribution statistics
# --------------------------------------------------------------------------- #
def describe_series(s: pd.Series) -> dict:
    s = s.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    return {
        "count": int(s.size), "mean": s.mean(), "std": s.std(), "min": s.min(),
        "p1": s.quantile(0.01), "q1": q1, "median": s.median(), "q3": q3,
        "p99": s.quantile(0.99), "max": s.max(), "iqr": q3 - q1,
        "skew": s.skew(), "kurtosis": s.kurt(),
        "cv": s.std() / s.mean() if s.mean() else np.nan,
    }


def skew_label(skew: float) -> str:
    a = abs(skew)
    side = "right" if skew > 0 else "left"
    if a < 0.5:
        return "approximately symmetric"
    return f"{'moderately' if a < 1 else 'highly'} {side}-skewed"


def normality(s: pd.Series, max_n: int = 5000) -> dict:
    """Shapiro-Wilk and D'Agostino K^2 (scipy).  Sampled if very large."""
    from scipy import stats
    s = s.dropna()
    if len(s) > max_n:
        s = s.sample(max_n, random_state=0)
    out = {"n": len(s)}
    try:
        w, p = stats.shapiro(s)
        out["shapiro_W"], out["shapiro_p"] = float(w), float(p)
    except Exception:
        out["shapiro_W"] = out["shapiro_p"] = np.nan
    try:
        k, p = stats.normaltest(s)
        out["dagostino_K2"], out["dagostino_p"] = float(k), float(p)
    except Exception:
        out["dagostino_K2"] = out["dagostino_p"] = np.nan
    return out


def qq_points(s: pd.Series) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Theoretical vs ordered sample quantiles and the fitted reference line (slope, intercept)."""
    from scipy import stats
    (osm, osr), (slope, intercept, _r) = stats.probplot(s.dropna().to_numpy(), dist="norm")
    return np.asarray(osm), np.asarray(osr), float(slope), float(intercept)


def percentile_table(s: pd.Series, qs=(0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)) -> pd.DataFrame:
    s = s.dropna()
    return pd.DataFrame({"Percentile": [f"{int(q * 100)}%" for q in qs],
                         "Value": [s.quantile(q) for q in qs]})


# --------------------------------------------------------------------------- #
# Outliers
# --------------------------------------------------------------------------- #
def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def outlier_mask(s: pd.Series, method: str = "IQR", k: float = 1.5, z: float = 3.0) -> pd.Series:
    if method == "IQR":
        lo, hi = iqr_bounds(s, k)
        return (s < lo) | (s > hi)
    sd = s.std()
    if not sd or np.isnan(sd):
        return pd.Series(False, index=s.index)
    return ((s - s.mean()) / sd).abs() > z


def outlier_summary(df: pd.DataFrame, cols: list[str], method: str = "IQR",
                    k: float = 1.5, z: float = 3.0) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.nunique() < 2:
            continue
        m = outlier_mask(s, method, k, z)
        rows.append({"Feature": c, "Outliers": int(m.sum()), "Outliers %": round(100 * m.mean(), 2),
                     "Min": s.min(), "Max": s.max(), "Skew": round(s.skew(), 2)})
    t = pd.DataFrame(rows)
    return t.sort_values("Outliers %", ascending=False).reset_index(drop=True) if len(t) else t


def notebook_outliers(df: pd.DataFrame) -> pd.Series:
    """The rule used in the notebook: huge living area but low price."""
    if not {"GrLivArea", TARGET}.issubset(df.columns):
        return pd.Series(False, index=df.index)
    return (df["GrLivArea"] > 4000) & (df[TARGET] < 300_000)


# --------------------------------------------------------------------------- #
# Correlation / association
# --------------------------------------------------------------------------- #
def numeric_frame(df: pd.DataFrame, include_ordinal: bool = True) -> pd.DataFrame:
    """Numeric columns usable in a correlation matrix (drops Id, constants, all-NaN)."""
    num = df.select_dtypes(include=[np.number]).drop(columns=[ID_COL], errors="ignore")
    return num.loc[:, num.nunique(dropna=True) > 1]


def corr_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    return numeric_frame(df).corr(method=method)


def target_correlations(df: pd.DataFrame, method: str = "pearson") -> pd.Series:
    c = corr_matrix(df, method)
    if TARGET not in c:
        return pd.Series(dtype=float)
    return c[TARGET].drop(TARGET).dropna().sort_values(key=lambda x: x.abs(), ascending=False)


def collinear_pairs(corr: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    cols = list(corr.columns)
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = corr.loc[a, b]
            if pd.notna(v) and abs(v) >= threshold:
                rows.append({"Feature A": a, "Feature B": b, "r": round(float(v), 3)})
    t = pd.DataFrame(rows, columns=["Feature A", "Feature B", "r"])
    return t.reindex(t["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def eta_squared(df: pd.DataFrame, cat: str, target: str = TARGET, min_group: int = 1) -> float:
    """Share of target variance explained by a categorical feature (one-way ANOVA effect size)."""
    d = df[[cat, target]].dropna()
    if d[cat].nunique() < 2:
        return float("nan")
    grand = d[target].mean()
    g = d.groupby(cat)[target]
    ss_between = (g.count() * (g.mean() - grand) ** 2).sum()
    ss_total = ((d[target] - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total else float("nan")


def categorical_strength(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = [{"Feature": c, "Levels": int(df[c].nunique()), "Eta²": eta_squared(df, c)}
            for c in cols if c in df.columns]
    t = pd.DataFrame(rows, columns=["Feature", "Levels", "Eta²"])
    return t.sort_values("Eta²", ascending=False).reset_index(drop=True)


def anova_test(df: pd.DataFrame, cat: str, target: str = TARGET) -> tuple[float, float]:
    """One-way ANOVA F and p-value (needs >= 2 groups with >= 2 rows)."""
    from scipy import stats
    groups = [g[target].to_numpy() for _, g in df[[cat, target]].dropna().groupby(cat) if len(g) >= 2]
    if len(groups) < 2:
        return float("nan"), float("nan")
    f, p = stats.f_oneway(*groups)
    return float(f), float(p)


def trend_line(x: pd.Series, y: pd.Series, deg: int = 1) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares polynomial trend (no statsmodels needed). Returns xs, ys, R²."""
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < deg + 2 or d.iloc[:, 0].nunique() < 2:
        return np.array([]), np.array([]), float("nan")
    xv, yv = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
    coef = np.polyfit(xv, yv, deg)
    xs = np.linspace(xv.min(), xv.max(), 100)
    pred = np.polyval(coef, xv)
    ss_res, ss_tot = ((yv - pred) ** 2).sum(), ((yv - yv.mean()) ** 2).sum()
    return xs, np.polyval(coef, xs), float(1 - ss_res / ss_tot) if ss_tot else float("nan")


def group_stats(df: pd.DataFrame, by: str, target: str = TARGET, min_count: int = 1) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[target].agg(["count", "mean", "median", "std", "min", "max"])
    g = g[g["count"] >= min_count].reset_index()
    g.columns = [by, "Count", "Mean", "Median", "Std", "Min", "Max"]
    return g


# --------------------------------------------------------------------------- #
# Feature helpers & market insights (notebook sections 13-20)
# --------------------------------------------------------------------------- #
def with_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the descriptive helper columns used by the insight charts (only if inputs exist)."""
    d = df.copy()

    def has(*cols):
        return all(c in d.columns for c in cols)

    if has("FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"):
        d["TotalBaths"] = (d["FullBath"] + 0.5 * d["HalfBath"]
                           + d["BsmtFullBath"].fillna(0) + 0.5 * d["BsmtHalfBath"].fillna(0))
    if has("YearBuilt", "YrSold"):
        d["HouseAge"] = (d["YrSold"] - d["YearBuilt"]).clip(lower=0)
    if has("YearBuilt", "YearRemodAdd"):
        d["Remodeled"] = np.where(d["YearRemodAdd"] > d["YearBuilt"], "Remodeled", "Original")
    if "TotalBsmtSF" in d:
        d["HasBasement"] = np.where(d["TotalBsmtSF"].fillna(0) > 0, "Basement", "No basement")
    if has("TotalBsmtSF", "GrLivArea"):
        d["TotalSF"] = d["TotalBsmtSF"].fillna(0) + d["GrLivArea"]
    if has(TARGET, "GrLivArea"):
        d["PricePerSqFt"] = d[TARGET] / d["GrLivArea"].replace(0, np.nan)
    if "MoSold" in d:
        d["MonthName"] = d["MoSold"].map(lambda m: MONTHS[int(m) - 1] if pd.notna(m) and 1 <= int(m) <= 12 else None)
    return d


def price_summary(df: pd.DataFrame) -> dict:
    s = df[TARGET]
    top = df[s >= s.quantile(0.99)]
    rest = df[s < s.quantile(0.99)]
    out = {"mean": s.mean(), "median": s.median(), "min": s.min(), "max": s.max(),
           "cheapest": df.loc[s.idxmin()], "priciest": df.loc[s.idxmax()],
           "top1_n": len(top), "top1_threshold": s.quantile(0.99)}
    for c in ("OverallQual", "GrLivArea", "YearBuilt"):
        if c in df:
            out[f"top1_{c}"] = top[c].mean()
            out[f"rest_{c}"] = rest[c].mean()
    return out


def auto_insights(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Plain-language headline findings computed from the (filtered) data."""
    out: list[tuple[str, str]] = []
    s = df[TARGET].dropna()
    if len(s) < 10:
        return out
    sk = s.skew()
    out.append(("Price distribution",
                f"Median price is ${s.median():,.0f} vs mean ${s.mean():,.0f}; the distribution is "
                f"{skew_label(sk)} (skew {sk:.2f})"
                + (" - a log transform makes it much closer to normal." if sk > 0.75 else ".")))
    tc = target_correlations(df, "spearman")
    if len(tc):
        top = tc.index[0]
        out.append(("Strongest driver", f"<b>{top}</b> has the highest rank-correlation with price "
                                         f"(Spearman ρ = {tc.iloc[0]:.2f})."))
    if "Neighborhood" in df:
        g = group_stats(df, "Neighborhood", min_count=5).sort_values("Median", ascending=False)
        if len(g) >= 2:
            out.append(("Location matters",
                        f"Median price ranges from ${g['Median'].iloc[-1]:,.0f} in "
                        f"<b>{g['Neighborhood'].iloc[-1]}</b> to ${g['Median'].iloc[0]:,.0f} in "
                        f"<b>{g['Neighborhood'].iloc[0]}</b> "
                        f"({g['Median'].iloc[0] / g['Median'].iloc[-1]:.1f}x)."))
    if "OverallQual" in df:
        q = df.groupby("OverallQual")[TARGET].mean()
        if len(q) >= 2:
            out.append(("Quality premium",
                        f"Average price rises from ${q.iloc[0]:,.0f} at quality {q.index[0]} to "
                        f"${q.iloc[-1]:,.0f} at quality {q.index[-1]} ({q.iloc[-1] / q.iloc[0]:.1f}x)."))
    mt = missing_table(df)
    if len(mt):
        real = mt[mt["Meaning"].str.startswith("Truly")]
        out.append(("Missing data",
                    f"{len(mt)} columns have missing values; {len(mt) - len(real)} of them simply mean "
                    f"'feature absent'. Only {len(real)} need real imputation"
                    + (f" (mostly <b>{real['Column'].iloc[0]}</b>)." if len(real) else ".")))
    nb = int(notebook_outliers(df).sum())
    if nb:
        out.append(("Outliers", f"{nb} houses are very large (GrLivArea > 4000) yet cheap "
                                f"(< $300k) - the ones removed before modelling."))
    return out


def apply_filters(df: pd.DataFrame, hoods=None, years=None, price=None, quality=None) -> pd.DataFrame:
    d = df
    if hoods and "Neighborhood" in d:
        d = d[d["Neighborhood"].isin(hoods)]
    if years and "YrSold" in d:
        d = d[d["YrSold"].between(*years)]
    if price:
        d = d[d[TARGET].between(*price)]
    if quality and "OverallQual" in d:
        d = d[d["OverallQual"].between(*quality)]
    return d
