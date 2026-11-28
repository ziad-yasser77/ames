"""Verify the saved pipeline against its metadata.

    python tests/verify_saved_model.py            # checks model/house_price_model.pkl

Checks (each prints PASS/FAIL):
  1. model + metadata load without the notebook
  2. the stored parity rows give the same predictions as when the model was trained
  3. the UI schema matches the trained pipeline's raw columns
  4. a form-style input (defaults + user values) builds a frame with the exact
     training columns / dtype kinds and yields a finite positive price
  5. MSSubClass reaches the pipeline as a category seen in training
  6. missing / unusual categorical values do not crash the pipeline
  7. the validators accept the defaults and reject impossible inputs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.model_components import add_engineered_features  # noqa: E402
from utils.input_schema import FIELDS, NA_SENTINEL, check_schema, default_for  # noqa: E402
from utils.model_loader import (  # noqa: E402
    load_metadata_uncached,
    load_model_uncached,
)
from utils.prediction import (  # noqa: E402
    build_input_frame,
    frame_from_records,
    run_prediction,
    schema_problems,
)
from utils.validation import validate_inputs  # noqa: E402


def default_form_values(meta: dict) -> dict:
    return {f.name: default_for(f, meta) for f in FIELDS}


def verify(model_path: Path, meta_path: Path, verbose: bool = True) -> bool:
    results: list[tuple[str, bool, str]] = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    model = load_model_uncached(model_path)
    meta = load_metadata_uncached(meta_path)
    check("model and metadata load", model is not None and "raw_columns" in meta)

    # 2. parity with training-time predictions
    sample = meta["parity_sample"]
    frame = frame_from_records(sample["records"], meta)
    now = np.asarray(model.predict(frame))
    expected = np.asarray(sample["expected_predictions"])
    check("parity rows reproduce stored predictions", np.allclose(now, expected, rtol=1e-9),
          f"(max abs diff ${np.max(np.abs(now - expected)):.6f})")

    # 3. schema
    problems = check_schema(meta)
    check("UI schema matches trained columns", not problems, "; ".join(problems))

    # 4. form-style prediction
    values = default_form_values(meta)
    result = run_prediction(model, meta, values)
    check("input frame has exact training schema", not schema_problems(result.frame, meta))
    check("prediction is a finite positive number",
          np.isfinite(result.price) and result.price > 0, f"(${result.price:,.0f})")

    # 5. MSSubClass reaches the pipeline as a known category
    ms = add_engineered_features(result.frame)["MSSubClass"].iloc[0]
    known = set(meta["input_profile"]["MSSubClass"]["options"])
    check("MSSubClass is a category seen in training", ms in known, f"('{ms}')")

    # 6. missing / unusual values
    odd = dict(values)
    for f in FIELDS:
        if f.kind == "select":
            odd[f.name] = NA_SENTINEL if meta["input_profile"][f.name].get("has_missing") else odd[f.name]
    try:
        p_missing = run_prediction(model, meta, odd).price
        ok = np.isfinite(p_missing)
    except Exception as exc:  # noqa: BLE001
        ok, p_missing = False, str(exc)
    check("missing categorical values handled", ok, f"({p_missing})")

    unknown = build_input_frame(values, meta)
    unknown.loc[:, "Neighborhood"] = "NotARealPlace"
    unknown.loc[:, "BsmtQual"] = "ZZ"
    try:
        p_unknown = float(model.predict(unknown)[0])
        ok = np.isfinite(p_unknown)
    except Exception as exc:  # noqa: BLE001
        ok, p_unknown = False, str(exc)
    check("unknown categories follow pipeline behaviour (ignored / -1)", ok, f"({p_unknown})")

    # 7. validators
    check("validator accepts the default form", validate_inputs(values, meta).ok)
    bad = dict(values, YearBuilt=2000, YearRemodAdd=1990)
    check("validator rejects remodel before build", not validate_inputs(bad, meta).ok)
    bad = dict(values, LotArea=-5)
    check("validator rejects negative area", not validate_inputs(bad, meta).ok)
    bad = dict(values, Neighborhood="Atlantis")
    check("validator rejects unknown category", not validate_inputs(bad, meta).ok)
    bad = dict(values, GrLivArea=None)
    check("validator rejects missing numeric", not validate_inputs(bad, meta).ok)

    passed = all(ok for _, ok, _ in results)
    if verbose:
        print("ALL CHECKS PASSED" if passed else "SOME CHECKS FAILED")
    return passed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "model" / "house_price_model.pkl"))
    ap.add_argument("--meta", default=str(ROOT / "model" / "metadata.json"))
    a = ap.parse_args()
    sys.exit(0 if verify(Path(a.model), Path(a.meta)) else 1)
