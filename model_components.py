"""Reusable model components taken from npl44_final.ipynb (sections 2.3 - 2.5).

The saved pipeline references these objects by import path
(``model.model_components``), so this module must stay importable whenever the
pickle is loaded.  Nothing here changes the notebook's modelling workflow; the
notebook's global column lists were only turned into function arguments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

# --------------------------------------------------------------------------- #
# Notebook section 2.4 - column definitions
# --------------------------------------------------------------------------- #
ORDINAL_CATEGORIES = {
    "LotShape":     ["IR3", "IR2", "IR1", "Reg"],
    "Utilities":    ["ELO", "NoSeWa", "NoSewr", "AllPub"],
    "LandSlope":    ["Sev", "Mod", "Gtl"],
    "ExterQual":    ["Po", "Fa", "TA", "Gd", "Ex"],
    "ExterCond":    ["Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtQual":     ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond":     ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "HeatingQC":    ["Po", "Fa", "TA", "Gd", "Ex"],
    "KitchenQual":  ["Po", "Fa", "TA", "Gd", "Ex"],
    "Functional":   ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "FireplaceQu":  ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "GarageQual":   ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond":   ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "PavedDrive":   ["N", "P", "Y"],
    "PoolQC":       ["None", "Fa", "TA", "Gd", "Ex"],
    "Fence":        ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
}

# Numerical columns where NaN really means "zero" (no basement, no garage, ...)
ZERO_CANDIDATES = [
    "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "GarageCars", "GarageArea", "PoolArea", "MiscVal", "LowQualFinSF",
    "WoodDeckSF", "Fireplaces",
]

# Raw columns merged into engineered features and dropped by the notebook.
REDUNDANT_COLUMNS = [
    "FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath",
    "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",
    "YearBuilt", "YearRemodAdd",
    "GarageYrBlt",  # near-duplicate of YearBuilt, NaN when no garage
]


# --------------------------------------------------------------------------- #
# Notebook section 2.3 - feature engineering
# --------------------------------------------------------------------------- #
def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    data["TotalBaths"] = (
        data["FullBath"]
        + 0.5 * data["HalfBath"]
        + data["BsmtFullBath"].fillna(0)
        + 0.5 * data["BsmtHalfBath"].fillna(0)
    )
    data["TotalPorchSF"] = data[
        ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
    ].sum(axis=1)
    data["TotalSF"] = (
        data["TotalBsmtSF"].fillna(0) + data["1stFlrSF"] + data["2ndFlrSF"]
    )
    data["HouseAge"] = data["YrSold"] - data["YearBuilt"]
    data["YearsSinceRemodel"] = data["YrSold"] - data["YearRemodAdd"]

    data["HasGarage"] = (data["GarageArea"].fillna(0) > 0).astype(int)
    data["HasBasement"] = (data["TotalBsmtSF"].fillna(0) > 0).astype(int)
    data["HasPool"] = (data["PoolArea"].fillna(0) > 0).astype(int)
    data["HasFireplace"] = (data["Fireplaces"].fillna(0) > 0).astype(int)

    # MSSubClass is a category code, not a quantity
    data["MSSubClass"] = data["MSSubClass"].astype(str)

    return data.drop(columns=REDUNDANT_COLUMNS, errors="ignore")


# --------------------------------------------------------------------------- #
# Notebook sections 2.5 / 2.9 - custom transformer and blend
# --------------------------------------------------------------------------- #
class LogSkewed(BaseEstimator, TransformerMixin):
    """Apply log1p to the non-negative columns whose training skewness is above a threshold."""

    def __init__(self, threshold=0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        skewness = pd.DataFrame(X).skew().values
        self.log_idx_ = np.where(
            (skewness > self.threshold) & (np.nanmin(X, axis=0) >= 0)
        )[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        if len(self.log_idx_) > 0:
            X[:, self.log_idx_] = np.log1p(X[:, self.log_idx_])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class WeightedBlend(BaseEstimator, RegressorMixin):
    """Weighted average of already-fitted models."""

    def __init__(self, models=None, weights=None):
        self.models = models
        self.weights = weights

    def fit(self, X, y=None):
        return self  # the models are already fitted

    def predict(self, X):
        predictions = np.column_stack([m.predict(X) for m in self.models])
        return predictions @ np.asarray(self.weights)


# --------------------------------------------------------------------------- #
# Notebook sections 2.4 / 2.5 - column groups and pipeline builders
# --------------------------------------------------------------------------- #
def derive_column_groups(X_fe: pd.DataFrame) -> dict:
    """Split the engineered training columns exactly as the notebook does."""
    ordinal_cols = [c for c in ORDINAL_CATEGORIES if c in X_fe.columns]
    nominal_cols = [
        c for c in X_fe.columns
        if not pd.api.types.is_numeric_dtype(X_fe[c]) and c not in ordinal_cols
    ]
    numeric_cols = [
        c for c in X_fe.columns if c not in ordinal_cols and c not in nominal_cols
    ]
    zero_cols = [c for c in numeric_cols if c in ZERO_CANDIDATES]
    median_cols = [c for c in numeric_cols if c not in zero_cols]
    return {
        "ordinal": ordinal_cols,
        "nominal": nominal_cols,
        "zero": zero_cols,
        "median": median_cols,
    }


def build_preprocessor(scale_numeric: bool, groups: dict) -> ColumnTransformer:
    """scale_numeric=True for Ridge / SVR, False for tree models."""
    ordinal_cols = groups["ordinal"]

    def numeric_pipe(strategy, fill_value=None):
        steps = [("imputer", SimpleImputer(strategy=strategy, fill_value=fill_value))]
        if scale_numeric:
            steps += [("log", LogSkewed()), ("scaler", StandardScaler())]
        return Pipeline(steps)

    ordinal_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OrdinalEncoder(
            categories=[ORDINAL_CATEGORIES[c] for c in ordinal_cols],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ]
    if scale_numeric:
        ordinal_steps.append(("scaler", StandardScaler()))

    nominal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, min_frequency=10
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("num_zero", numeric_pipe("constant", 0), groups["zero"]),
            ("num_median", numeric_pipe("median"), groups["median"]),
            ("ordinal", Pipeline(ordinal_steps), ordinal_cols),
            ("nominal", nominal_pipe, groups["nominal"]),
        ],
        remainder="drop",
    )


def make_model(estimator, scale_numeric: bool, groups: dict) -> TransformedTargetRegressor:
    """Full pipeline: feature engineering -> preprocessing -> model (log target)."""
    pipeline = Pipeline([
        ("features", FunctionTransformer(add_engineered_features, validate=False)),
        ("prep", build_preprocessor(scale_numeric, groups)),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(
        regressor=pipeline, func=np.log1p, inverse_func=np.expm1
    )
