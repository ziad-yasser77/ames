"""Build the exact raw input frame the trained pipeline expects, and predict.

Preprocessing, feature engineering and the log-target inverse transform all live
INSIDE the saved pipeline, so nothing is applied manually here.  This module
only (a) assembles one raw row with the training column names/dtypes and
(b) calls ``model.predict``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.input_schema import NA_SENTINEL


def _is_missing(value) -> bool:
    return value is None or value == NA_SENTINEL or (isinstance(value, float) and math.isnan(value))


def _cast(value, prof: dict, col: str):
    kind = prof["kind"]
    if kind == "categorical":
        return np.nan if _is_missing(value) else str(value)
    if _is_missing(value):
        raise ValueError(f"'{col}' is numeric and cannot be empty")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"'{col}' must be a finite number")
    # int columns (e.g. MSSubClass, YrSold) must stay integers: MSSubClass is
    # converted with astype(str) inside the pipeline, so 20.0 would become "20.0"
    # and silently miss the learned category "20".
    return int(round(number)) if kind == "int" else number


def build_input_frame(values: dict, meta: dict) -> pd.DataFrame:
    """One-row DataFrame with exactly the training columns, order and dtype kinds.

    ``values`` holds the user-supplied columns.  Any raw column not supplied is
    filled with the documented default: the training-set median (numeric) or most
    frequent value (categorical; a missing value if "missing" was most frequent).
    """
    profile = meta["input_profile"]
    data = {}
    for col in meta["raw_columns"]:
        prof = profile[col]
        raw_value = values[col] if col in values else prof.get("default")
        cast = _cast(raw_value, prof, col)
        if prof["kind"] == "categorical":
            data[col] = pd.Series([cast], dtype=object)   # object keeps NaN imputable
        elif prof["kind"] == "int":
            data[col] = pd.Series([cast], dtype="int64")
        else:
            data[col] = pd.Series([cast], dtype="float64")
    frame = pd.DataFrame(data)
    assert list(frame.columns) == list(meta["raw_columns"])
    return frame


def frame_from_records(records: list[dict], meta: dict) -> pd.DataFrame:
    """Rebuild raw rows stored in metadata.json (None -> NaN, categoricals as object)."""
    frame = pd.DataFrame(records)[list(meta["raw_columns"])]
    for col, prof in meta["input_profile"].items():
        if prof["kind"] == "categorical":
            frame[col] = frame[col].astype(object).where(frame[col].notna(), np.nan)
        elif prof["kind"] == "int":
            frame[col] = frame[col].astype("int64")
        else:
            frame[col] = frame[col].astype("float64")
    return frame


def schema_problems(frame: pd.DataFrame, meta: dict) -> list[str]:
    """Compare a frame with the training schema; empty list means exact match."""
    problems = []
    if list(frame.columns) != list(meta["raw_columns"]):
        problems.append("column names/order differ from the training data")
    for col, prof in meta["input_profile"].items():
        if col not in frame.columns:
            continue
        dt = frame[col].dtype
        if prof["kind"] == "int" and not pd.api.types.is_integer_dtype(dt):
            problems.append(f"{col}: expected integer, got {dt}")
        if prof["kind"] == "float" and not pd.api.types.is_float_dtype(dt):
            problems.append(f"{col}: expected float, got {dt}")
        if prof["kind"] == "categorical" and not (dt == object or pd.api.types.is_string_dtype(dt)):
            problems.append(f"{col}: expected text, got {dt}")
    return problems


@dataclass
class PredictionResult:
    price: float
    frame: pd.DataFrame


def predict_price(model, frame: pd.DataFrame) -> float:
    """Predict a single price in USD (the pipeline already returns dollars)."""
    prediction = float(np.asarray(model.predict(frame)).ravel()[0])
    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError(f"Model returned an invalid price: {prediction!r}")
    return prediction


def run_prediction(model, meta: dict, values: dict) -> PredictionResult:
    frame = build_input_frame(values, meta)
    problems = schema_problems(frame, meta)
    if problems:
        raise ValueError("Input schema mismatch: " + "; ".join(problems))
    return PredictionResult(price=predict_price(model, frame), frame=frame)
