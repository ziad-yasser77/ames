"""User-facing input schema.

Only columns that the trained pipeline really uses are exposed.  Every other
raw column the pipeline needs is filled from the training-data profile (see
``utils.prediction.build_input_frame``).  Category lists for ordinal columns
come from the notebook (``ORDINAL_CATEGORIES``); lists for nominal columns come
from ``metadata.json`` (i.e. from the training data).
"""
from __future__ import annotations

from dataclasses import dataclass

from model.model_components import ORDINAL_CATEGORIES

NA_SENTINEL = "__NA__"        # UI value meaning "feature not present" (-> NaN)
NA_LABEL = "None / not present"


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    group: str
    kind: str                 # "select" | "int" | "float" | "slider"
    min: float | None = None
    max: float | None = None
    step: float = 1
    help: str = ""


GROUPS = [
    ("general", "General Property", "Type, zoning, location and overall rating."),
    ("size", "Area & Size", "Lot and living-area measurements in square feet."),
    ("construction", "Construction", "Build years, roof, exterior and condition."),
    ("basement", "Basement", "Basement quality and finished / unfinished areas."),
    ("garage", "Garage", "Garage type, capacity and quality."),
    ("interior", "Interior", "Rooms, bathrooms, kitchen and fireplaces."),
    ("additional", "Additional Features", "Heating, air conditioning, pool and extras."),
    ("sale", "Sale Year & Outdoor Areas",
     "Sale year (used to compute house age) and porch / deck areas."),
]

# NOTE: GarageYrBlt is intentionally NOT an input.  The notebook drops it
# (near-duplicate of YearBuilt), so the trained model never uses it.
FIELDS: list[Field] = [
    # A. General
    Field("MSSubClass", "Dwelling type (MSSubClass)", "general", "select",
          help="Building class code from the Ames data dictionary."),
    Field("MSZoning", "Zoning", "general", "select"),
    Field("Neighborhood", "Neighborhood", "general", "select"),
    Field("BldgType", "Building type", "general", "select"),
    Field("HouseStyle", "House style", "general", "select"),
    Field("OverallQual", "Overall quality", "general", "slider", 1, 10,
          help="1 = very poor, 10 = very excellent (material and finish)."),
    Field("OverallCond", "Overall condition", "general", "slider", 1, 10,
          help="1 = very poor, 10 = very excellent."),
    # B. Size
    Field("LotArea", "Lot area (sq ft)", "size", "int", 1000, 250000, 100),
    Field("LotShape", "Lot shape", "size", "select"),
    Field("LotConfig", "Lot configuration", "size", "select"),
    Field("GrLivArea", "Above-ground living area (sq ft)", "size", "int", 300, 6000, 10),
    Field("TotalBsmtSF", "Total basement area (sq ft)", "size", "int", 0, 6500, 10),
    Field("1stFlrSF", "1st floor area (sq ft)", "size", "int", 300, 5000, 10),
    Field("2ndFlrSF", "2nd floor area (sq ft)", "size", "int", 0, 3000, 10),
    # C. Construction
    Field("YearBuilt", "Year built", "construction", "int", 1850, 2010, 1),
    Field("YearRemodAdd", "Year remodeled (same as built if never)", "construction", "int", 1950, 2010, 1),
    Field("RoofStyle", "Roof style", "construction", "select"),
    Field("RoofMatl", "Roof material", "construction", "select"),
    Field("Exterior1st", "Exterior covering", "construction", "select"),
    Field("Exterior2nd", "Exterior covering (2nd material)", "construction", "select"),
    Field("ExterQual", "Exterior quality", "construction", "select"),
    Field("ExterCond", "Exterior condition", "construction", "select"),
    # D. Basement
    Field("BsmtQual", "Basement quality (height)", "basement", "select"),
    Field("BsmtCond", "Basement condition", "basement", "select"),
    Field("BsmtExposure", "Basement exposure", "basement", "select"),
    Field("BsmtFinType1", "Basement finish type 1", "basement", "select"),
    Field("BsmtFinSF1", "Finished area type 1 (sq ft)", "basement", "int", 0, 6000, 10),
    Field("BsmtFinSF2", "Finished area type 2 (sq ft)", "basement", "int", 0, 2000, 10),
    Field("BsmtUnfSF", "Unfinished area (sq ft)", "basement", "int", 0, 3000, 10),
    Field("BsmtFullBath", "Basement full baths", "basement", "int", 0, 4, 1),
    Field("BsmtHalfBath", "Basement half baths", "basement", "int", 0, 3, 1),
    # E. Garage
    Field("GarageType", "Garage type", "garage", "select"),
    Field("GarageFinish", "Garage interior finish", "garage", "select"),
    Field("GarageCars", "Garage capacity (cars)", "garage", "int", 0, 5, 1),
    Field("GarageArea", "Garage area (sq ft)", "garage", "int", 0, 1500, 10),
    Field("GarageQual", "Garage quality", "garage", "select"),
    Field("GarageCond", "Garage condition", "garage", "select"),
    # F. Interior
    Field("FullBath", "Full bathrooms (above grade)", "interior", "int", 0, 4, 1),
    Field("HalfBath", "Half bathrooms (above grade)", "interior", "int", 0, 3, 1),
    Field("BedroomAbvGr", "Bedrooms above grade", "interior", "int", 0, 8, 1),
    Field("KitchenAbvGr", "Kitchens above grade", "interior", "int", 0, 3, 1),
    Field("KitchenQual", "Kitchen quality", "interior", "select"),
    Field("TotRmsAbvGrd", "Total rooms above grade", "interior", "int", 1, 15, 1,
          help="Excludes bathrooms."),
    Field("Fireplaces", "Fireplaces", "interior", "int", 0, 4, 1),
    Field("FireplaceQu", "Fireplace quality", "interior", "select"),
    # G. Additional
    Field("Heating", "Heating type", "additional", "select"),
    Field("HeatingQC", "Heating quality", "additional", "select"),
    Field("CentralAir", "Central air conditioning", "additional", "select"),
    Field("Electrical", "Electrical system", "additional", "select"),
    Field("Functional", "Home functionality", "additional", "select"),
    Field("PoolArea", "Pool area (sq ft)", "additional", "int", 0, 800, 10),
    Field("Fence", "Fence quality", "additional", "select"),
    Field("MiscVal", "Miscellaneous feature value ($)", "additional", "int", 0, 20000, 50),
    # H. Sale & outdoor
    Field("YrSold", "Year of sale", "sale", "int", 2006, 2010, 1,
          help="The training data covers sales from 2006 to 2010."),
    Field("WoodDeckSF", "Wood deck area (sq ft)", "sale", "int", 0, 1000, 10),
    Field("OpenPorchSF", "Open porch area (sq ft)", "sale", "int", 0, 600, 10),
    Field("EnclosedPorch", "Enclosed porch area (sq ft)", "sale", "int", 0, 600, 10),
    Field("3SsnPorch", "Three-season porch area (sq ft)", "sale", "int", 0, 600, 10),
    Field("ScreenPorch", "Screen porch area (sq ft)", "sale", "int", 0, 600, 10),
]
FIELD_MAP = {f.name: f for f in FIELDS}

# --------------------------------------------------------------------------- #
# Human-readable labels for category codes (Ames data dictionary)
# --------------------------------------------------------------------------- #
_QUALITY = {"Ex": "Excellent", "Gd": "Good", "TA": "Typical/Average", "Fa": "Fair",
            "Po": "Poor", "None": NA_LABEL}
LABELS: dict[str, dict[str, str]] = {
    "ExterQual": _QUALITY, "ExterCond": _QUALITY, "BsmtQual": _QUALITY,
    "BsmtCond": _QUALITY, "HeatingQC": _QUALITY, "KitchenQual": _QUALITY,
    "FireplaceQu": _QUALITY, "GarageQual": _QUALITY, "GarageCond": _QUALITY,
    "PoolQC": _QUALITY,
    "CentralAir": {"Y": "Yes", "N": "No"},
    "LotShape": {"Reg": "Regular", "IR1": "Slightly irregular",
                 "IR2": "Moderately irregular", "IR3": "Irregular"},
    "BsmtExposure": {"Gd": "Good", "Av": "Average", "Mn": "Minimum", "No": "No exposure",
                     "None": "No basement"},
    "GarageFinish": {"Fin": "Finished", "RFn": "Rough finished", "Unf": "Unfinished",
                     "None": "No garage"},
    "Fence": {"GdPrv": "Good privacy", "MnPrv": "Minimum privacy", "GdWo": "Good wood",
              "MnWw": "Minimum wood/wire", "None": "No fence"},
    "Functional": {"Typ": "Typical", "Min1": "Minor deductions 1", "Min2": "Minor deductions 2",
                   "Mod": "Moderate deductions", "Maj1": "Major deductions 1",
                   "Maj2": "Major deductions 2", "Sev": "Severely damaged", "Sal": "Salvage only"},
    "BldgType": {"1Fam": "Single-family detached", "2fmCon": "Two-family conversion",
                 "Duplex": "Duplex", "TwnhsE": "Townhouse end unit", "Twnhs": "Townhouse inside unit"},
    "HouseStyle": {"1Story": "One story", "1.5Fin": "1.5 story, finished", "1.5Unf": "1.5 story, unfinished",
                   "2Story": "Two story", "2.5Fin": "2.5 story, finished", "2.5Unf": "2.5 story, unfinished",
                   "SFoyer": "Split foyer", "SLvl": "Split level"},
    "MSZoning": {"RL": "Residential low density", "RM": "Residential medium density",
                 "RH": "Residential high density", "FV": "Floating village residential",
                 "C (all)": "Commercial", "A": "Agriculture", "I": "Industrial"},
    "GarageType": {"Attchd": "Attached", "Detchd": "Detached", "BuiltIn": "Built-in",
                   "Basment": "Basement", "CarPort": "Car port", "2Types": "More than one type"},
    "Neighborhood": {
        "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
        "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
        "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
        "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
        "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa",
        "NridgHt": "Northridge Heights", "NWAmes": "Northwest Ames", "OldTown": "Old Town",
        "SWISU": "South & West of Iowa State Univ.", "Sawyer": "Sawyer", "SawyerW": "Sawyer West",
        "Somerst": "Somerset", "StoneBr": "Stone Brook", "Timber": "Timberland", "Veenker": "Veenker",
    },
    "MSSubClass": {
        "20": "1-story 1946+ all styles", "30": "1-story 1945 and older",
        "40": "1-story with finished attic", "45": "1.5-story unfinished",
        "50": "1.5-story finished", "60": "2-story 1946+", "70": "2-story 1945 and older",
        "75": "2.5-story all ages", "80": "Split or multi-level", "85": "Split foyer",
        "90": "Duplex all styles", "120": "1-story PUD 1946+", "150": "1.5-story PUD",
        "160": "2-story PUD 1946+", "180": "PUD multilevel", "190": "2-family conversion",
    },
}


def display_label(column: str, value: str) -> str:
    """'NridgHt' -> 'NridgHt - Northridge Heights' (code kept visible)."""
    if value == NA_SENTINEL:
        return NA_LABEL
    text = LABELS.get(column, {}).get(value)
    if text is None or text == value:
        return value
    return f"{value} - {text}"


def select_options(name: str, meta: dict) -> list[str]:
    """Valid raw values for a select field (ordered), including the 'not present' sentinel
    when missing values are meaningful in the training data."""
    if name in ORDINAL_CATEGORIES:
        return list(ORDINAL_CATEGORIES[name])
    prof = meta["input_profile"][name]
    opts = list(prof.get("options", []))
    if name == "MSSubClass":
        opts = sorted(opts, key=int)
    if prof.get("has_missing"):
        opts = [NA_SENTINEL] + opts
    return opts


def default_for(field: Field, meta: dict):
    """Default shown in the form: training median (numeric) or most frequent value."""
    prof = meta["input_profile"][field.name]
    d = prof.get("default")
    if field.kind == "select":
        opts = select_options(field.name, meta)
        if d is None:  # "missing" is the most frequent value in training
            return "None" if "None" in opts else (NA_SENTINEL if NA_SENTINEL in opts else opts[0])
        return str(d) if str(d) in opts else opts[0]
    d = prof["median"] if d is None else d
    d = min(max(d, field.min), field.max)
    return int(round(d)) if field.kind in ("int", "slider") else float(d)


def check_schema(meta: dict) -> list[str]:
    """Return a list of problems between the UI schema and the trained pipeline."""
    problems = []
    raw = set(meta["raw_columns"])
    for f in FIELDS:
        if f.name not in raw:
            problems.append(f"UI field '{f.name}' is not a raw column of the trained model")
            continue
        kind = meta["input_profile"][f.name]["kind"]
        if f.kind == "select" and f.name not in ORDINAL_CATEGORIES and "options" not in meta["input_profile"][f.name]:
            problems.append(f"'{f.name}' is a select field but has no category list")
        if f.kind != "select" and kind == "categorical":
            problems.append(f"'{f.name}' is categorical in the model but numeric in the UI")
    return problems
