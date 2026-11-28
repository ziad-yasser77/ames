"""Load the saved pipeline and its metadata (cached; the notebook never runs)."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "house_price_model.pkl"
META_PATH = MODEL_DIR / "metadata.json"

if str(ROOT) not in sys.path:  # the pickle references `model.model_components`
    sys.path.insert(0, str(ROOT))

try:  # Streamlit is optional so the loader can also be used in plain tests
    import streamlit as st
    _cache_resource = st.cache_resource
except Exception:  # pragma: no cover
    def _cache_resource(func=None, **_kw):
        return func if func is not None else (lambda f: f)


def artifacts_available(model_path: Path = MODEL_PATH, meta_path: Path = META_PATH) -> bool:
    return Path(model_path).is_file() and Path(meta_path).is_file()


def load_model_uncached(model_path: Path = MODEL_PATH):
    with open(model_path, "rb") as fh:
        return pickle.load(fh)


def load_metadata_uncached(meta_path: Path = META_PATH) -> dict:
    return json.loads(Path(meta_path).read_text())


@_cache_resource(show_spinner="Loading the trained model...")
def get_model():
    return load_model_uncached()


@_cache_resource(show_spinner=False)
def get_metadata() -> dict:
    return load_metadata_uncached()


def get_metadata_or_none():
    """Metadata for display-only pages; None if training has not been run yet."""
    try:
        return get_metadata() if META_PATH.is_file() else None
    except Exception:
        return None
