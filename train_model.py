"""Reproduce the notebook's modelling workflow and export the app artifacts.

Usage
-----
    python train_model.py --data path/to/train.csv
    python train_model.py --data https://raw.githubusercontent.com/vbabashov/house-prices/refs/heads/main/data/raw/train.csv
    python train_model.py --data train.csv --final-model "Random Forest"

What it does (same steps and seeds as npl44_final.ipynb, section 2):
  1. remove the 2 EDA outliers, 70/15/15 train/validation/test split (seed 42)
  2. tune Ridge, SVR, Random Forest, Gradient Boosting (CV on train only)
  3. weighted blend, weights searched on the validation set
  4. pick the final model by lowest validation RMSE (``--final-model auto``)
  5. save the whole fitted pipeline with cloudpickle -> model/house_price_model.pkl
  6. save every metric, importance and input profile -> model/metadata.json

All numbers shown in the app come from metadata.json, i.e. from this run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import randint, uniform
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.model_components import (  # noqa: E402
    WeightedBlend,
    add_engineered_features,
    derive_column_groups,
    make_model,
)

RANDOM_STATE = 42
DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/vbabashov/house-prices/"
    "refs/heads/main/data/raw/train.csv"
)
# MSSubClass is a numeric *code*; the notebook converts it to text.
CODE_COLUMNS = ["MSSubClass"]


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def prepare_and_split(raw_df: pd.DataFrame):
    outlier_mask = (raw_df["GrLivArea"] > 4000) & (raw_df["SalePrice"] < 300000)
    n_outliers = int(outlier_mask.sum())
    df = raw_df[~outlier_mask].reset_index(drop=True)

    X = df.drop(columns=["Id", "SalePrice"], errors="ignore")
    y = df["SalePrice"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    info = {
        "n_rows_raw": int(len(raw_df)),
        "outliers_removed": n_outliers,
        "n_rows_modelling": int(len(df)),
        "n_raw_features": int(X.shape[1]),
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }
    return X_train, X_val, X_test, y_train, y_val, y_test, info


# --------------------------------------------------------------------------- #
# Tuning (notebook 2.7)
# --------------------------------------------------------------------------- #
def tune_models(X_train, y_train, groups, quick: bool, n_jobs: int):
    cv = KFold(n_splits=2 if quick else 5, shuffle=True, random_state=RANDOM_STATE)
    scoring = "neg_root_mean_squared_error"
    P = "regressor__model__"

    if quick:  # tiny grids: only used by the automated tests
        ridge_grid = {P + "alpha": [1, 10]}
        svr_grid = {P + "C": [1, 3], P + "epsilon": [0.05], P + "gamma": ["scale"]}
        rf_dist = {
            P + "n_estimators": randint(20, 40),
            P + "max_depth": [None, 15],
            P + "min_samples_split": randint(2, 6),
            P + "min_samples_leaf": randint(1, 3),
            P + "max_features": [0.5, "sqrt"],
        }
        gb_dist = {
            P + "n_estimators": randint(30, 60),
            P + "learning_rate": uniform(0.05, 0.05),
            P + "max_depth": [2, 3],
            P + "subsample": uniform(0.6, 0.4),
            P + "min_samples_leaf": randint(1, 4),
            P + "max_features": [0.5, "sqrt"],
        }
        n_iter = 3
    else:
        ridge_grid = {P + "alpha": [0.1, 0.3, 1, 3, 10, 30, 100]}
        svr_grid = {
            P + "C": [1, 3, 10],
            P + "epsilon": [0.02, 0.05, 0.1],
            P + "gamma": ["scale", 0.003, 0.01],
        }
        rf_dist = {
            P + "n_estimators": randint(200, 600),
            P + "max_depth": [None, 15, 25],
            P + "min_samples_split": randint(2, 12),
            P + "min_samples_leaf": randint(1, 6),
            P + "max_features": [0.3, 0.5, "sqrt", 1.0],
        }
        gb_dist = {
            P + "n_estimators": randint(300, 900),
            P + "learning_rate": uniform(0.02, 0.08),
            P + "max_depth": [2, 3, 4],
            P + "subsample": uniform(0.6, 0.4),
            P + "min_samples_leaf": randint(1, 10),
            P + "max_features": [0.3, 0.5, "sqrt"],
        }
        n_iter = 20

    searches = {
        "Ridge": GridSearchCV(
            make_model(Ridge(), True, groups), ridge_grid,
            scoring=scoring, cv=cv, n_jobs=n_jobs),
        "SVR": GridSearchCV(
            make_model(SVR(kernel="rbf"), True, groups), svr_grid,
            scoring=scoring, cv=cv, n_jobs=n_jobs),
        "Random Forest": RandomizedSearchCV(
            make_model(RandomForestRegressor(random_state=RANDOM_STATE), False, groups),
            rf_dist, n_iter=n_iter, scoring=scoring, cv=cv,
            n_jobs=n_jobs, random_state=RANDOM_STATE),
        "Gradient Boosting": RandomizedSearchCV(
            make_model(GradientBoostingRegressor(random_state=RANDOM_STATE), False, groups),
            gb_dist, n_iter=n_iter, scoring=scoring, cv=cv,
            n_jobs=n_jobs, random_state=RANDOM_STATE),
    }

    tuned, best_params, cv_rmse = {}, {}, {}
    for name, search in searches.items():
        t0 = time.time()
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        best_params[name] = {
            k.replace(P, ""): v for k, v in search.best_params_.items()
        }
        cv_rmse[name] = float(-search.best_score_)
        log(f"{name:<18} best CV RMSE = {cv_rmse[name]:,.0f}  ({time.time() - t0:.0f}s)")
    return tuned, best_params, cv_rmse


def evaluate_model(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# Input profile: what the app may expose / default (from TRAINING data only)
# --------------------------------------------------------------------------- #
def build_input_profile(X_train: pd.DataFrame) -> dict:
    profile = {}
    for col in X_train.columns:
        s = X_train[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        if is_num:
            kind = "int" if pd.api.types.is_integer_dtype(s) else "float"
            entry = {
                "kind": kind,
                "min": float(s.min()),
                "max": float(s.max()),
                "median": float(s.median()),
                "has_missing": bool(s.isna().any()),
                "default": None,
            }
            if col in CODE_COLUMNS:
                entry["options"] = [str(v) for v in sorted(s.dropna().unique())]
                entry["default"] = int(s.mode().iloc[0])
            else:
                med = float(s.median())
                entry["default"] = int(round(med)) if kind == "int" else med
        else:
            counts = s.astype("object").where(s.notna(), "__NA__").value_counts()
            top = counts.index[0]
            entry = {
                "kind": "categorical",
                "options": sorted(str(v) for v in s.dropna().unique()),
                "has_missing": bool(s.isna().any()),
                "default": None if top == "__NA__" else str(top),
            }
        profile[col] = entry
    return profile


def _py(obj):
    """Make nested objects JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if np.isnan(f) else f
    if isinstance(obj, np.ndarray):
        return _py(obj.tolist())
    if obj is pd.NA or obj is None:
        return None
    return obj


# --------------------------------------------------------------------------- #
# Main workflow
# --------------------------------------------------------------------------- #
def train_and_export(
    raw_df: pd.DataFrame,
    out_dir: Path,
    final_model_choice: str = "auto",
    quick: bool = False,
    n_jobs: int = -1,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, info = prepare_and_split(raw_df)
    log(f"split sizes: {info['split_sizes']}  (outliers removed: {info['outliers_removed']})")

    groups = derive_column_groups(add_engineered_features(X_train))
    tuned, best_params, cv_rmse = tune_models(X_train, y_train, groups, quick, n_jobs)

    # ---- weighted blend (notebook 2.9), weights searched on validation only
    names = list(tuned)
    val_preds = np.column_stack([tuned[n].predict(X_val) for n in names])
    best = (None, np.inf)
    for combo in itertools.product(range(11), repeat=len(names)):
        if sum(combo) != 10:
            continue
        w = np.array(combo) / 10
        rmse = float(np.sqrt(mean_squared_error(y_val, val_preds @ w)))
        if rmse < best[1]:
            best = (w, rmse)
    blend_weights = best[0]
    blend = WeightedBlend(models=[tuned[n] for n in names], weights=blend_weights)

    candidates = dict(tuned)
    candidates["Weighted Blend"] = blend

    # ---- metrics on every split (selection below uses validation only)
    splits = {"train": (X_train, y_train), "validation": (X_val, y_val), "test": (X_test, y_test)}
    metrics = {
        name: {s: evaluate_model(ys, m.predict(Xs)) for s, (Xs, ys) in splits.items()}
        for name, m in candidates.items()
    }
    validation_rmse = {n: metrics[n]["validation"]["RMSE"] for n in candidates}
    auto_name = min(validation_rmse, key=validation_rmse.get)

    if final_model_choice == "auto":
        final_name = auto_name
    elif final_model_choice in candidates:
        final_name = final_model_choice
    else:
        raise ValueError(f"--final-model must be 'auto' or one of {list(candidates)}")
    final_model = candidates[final_name]
    log(f"auto-selected (lowest validation RMSE): {auto_name}; final model: {final_name}")

    # ---- permutation importance (notebook 2.13) for final model and Random Forest
    def perm(model):
        res = permutation_importance(
            model, X_val, y_val, scoring="neg_root_mean_squared_error",
            n_repeats=5, random_state=RANDOM_STATE, n_jobs=n_jobs,
        )
        df = (
            pd.DataFrame({"feature": X_val.columns,
                          "rmse_increase": res.importances_mean,
                          "std": res.importances_std})
            .sort_values("rmse_increase", ascending=False)
            .head(25)
        )
        return df.to_dict(orient="records")

    importance = {final_name: perm(final_model)}
    if final_name != "Random Forest":
        importance["Random Forest"] = perm(tuned["Random Forest"])

    # ---- save the full fitted pipeline with cloudpickle
    model_path = out_dir / "house_price_model.pkl"
    with open(model_path, "wb") as fh:
        cloudpickle.dump(final_model, fh)
    with open(model_path, "rb") as fh:
        reloaded = pickle.load(fh)
    same = bool(np.allclose(reloaded.predict(X_test), final_model.predict(X_test)))
    log(f"saved {model_path.name}; reloaded model identical on test set: {same}")
    if not same:
        raise RuntimeError("Reloaded model does not reproduce the in-memory predictions")

    # ---- parity sample + chart data
    parity_X = X_test.head(5)
    test_pred = final_model.predict(X_test)
    hist_counts, hist_edges = np.histogram(y_train, bins=30)
    profile = build_input_profile(X_train)

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quick_mode": quick,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "data": info,
        "final_model": final_name,
        "selection": {
            "rule": "lowest validation RMSE among the tuned models and the weighted blend",
            "auto_selected": auto_name,
            "user_override": final_model_choice != "auto",
            "validation_rmse": validation_rmse,
        },
        "blend_weights": dict(zip(names, [float(w) for w in blend_weights])),
        "best_params": best_params,
        "cv_rmse_train_only": cv_rmse,
        "metrics": metrics,
        "permutation_importance": importance,
        "raw_columns": list(X_train.columns),
        "input_profile": profile,
        "price_summary": {
            "mean": float(y_train.mean()), "median": float(y_train.median()),
            "min": float(y_train.min()), "max": float(y_train.max()),
            "p10": float(y_train.quantile(0.10)), "p90": float(y_train.quantile(0.90)),
            "hist_counts": hist_counts.tolist(), "hist_edges": hist_edges.tolist(),
        },
        "test_predictions": {
            "actual": [float(v) for v in y_test.values],
            "predicted": [float(v) for v in test_pred],
        },
        "parity_sample": {
            "records": _py(parity_X.to_dict(orient="records")),
            "expected_predictions": [float(v) for v in final_model.predict(parity_X)],
        },
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(_py(metadata), indent=2))
    log(f"saved {meta_path.name}")
    t = metrics[final_name]["test"]
    log(f"FINAL ({final_name}) test: MAE ${t['MAE']:,.2f}  RMSE ${t['RMSE']:,.2f}  R2 {t['R2']:.6f}")
    return metadata


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA_URL, help="path or URL of the Ames train.csv")
    p.add_argument("--out", default=str(ROOT / "model"), help="output directory")
    p.add_argument("--final-model", default="auto",
                   help="'auto' (notebook rule: lowest validation RMSE) or a model name, "
                        "e.g. 'Random Forest'")
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args()

    log(f"reading data from {args.data}")
    raw_df = pd.read_csv(args.data)
    train_and_export(raw_df, Path(args.out), args.final_model, quick=False, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
