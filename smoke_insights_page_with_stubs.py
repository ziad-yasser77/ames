"""Smoke test of pages/2_Insights.py with STUBBED streamlit / plotly modules.

Catches Python-level mistakes (bad columns, pandas errors, wrong shapes) including the
click-to-select flow.  It does NOT test real rendering - run `streamlit run app.py`.
Writes synthetic data to data/train.csv and removes it afterwards.
"""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.synthetic_data import make_synthetic_ames  # noqa: E402


class Rerun(Exception):
    pass


def install_stubs(state: dict, click: str | None, pick: int):
    st = types.ModuleType("streamlit")
    st.session_state = state
    seen = {"errors": [], "warnings": 0}

    class W:
        def radio(self, label, options, **_):
            return options[0] if label == "Dataset" else options[pick % len(options)]

        def selectbox(self, label, options, index=0, **_):
            return options[(index + (pick if label == "Compare with" else 0)) % len(options)]

        def slider(self, label, lo, hi, value=None, *a, **_):
            return value if value is not None else lo

        def file_uploader(self, *a, **_):
            return None

        def __getattr__(self, name):
            return MagicMock()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    w = W()
    st.radio, st.selectbox, st.slider, st.file_uploader = w.radio, w.selectbox, w.slider, w.file_uploader
    st.columns = lambda spec, **_: [W() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.expander = lambda *a, **k: W()

    def rerun():
        raise Rerun

    def stop():
        raise SystemExit

    def plotly_chart(fig, **kw):
        if "on_select" in kw and click:
            return SimpleNamespace(selection=SimpleNamespace(
                points=[{"customdata": [click], "point_index": 0, "curve_number": 1}]))
        return SimpleNamespace(selection=SimpleNamespace(points=[]))

    st.rerun, st.stop, st.plotly_chart = rerun, stop, plotly_chart
    st.error = lambda msg, *a, **k: seen["errors"].append(msg)
    for name in ("set_page_config", "markdown", "caption", "write", "dataframe", "info", "warning",
                 "success", "button", "code", "switch_page"):
        setattr(st, name, MagicMock())
    st.cache_data = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    st.cache_resource = st.cache_data
    sys.modules["streamlit"] = st
    px, go = MagicMock(), MagicMock()
    plotly = types.ModuleType("plotly")
    plotly.express, plotly.graph_objects = px, go
    sys.modules.update({"plotly": plotly, "plotly.express": px, "plotly.graph_objects": go})
    return seen


def run_page(state, click, pick):
    for m in [m for m in list(sys.modules) if m.startswith(("utils", "streamlit", "plotly"))]:
        del sys.modules[m]
    seen = install_stubs(state, click, pick)
    for _ in range(5):  # emulate Streamlit re-running the script after st.rerun()
        try:
            runpy.run_path(str(ROOT / "pages" / "2_Insights.py"), run_name="__main__")
            break
        except Rerun:
            continue
        except SystemExit:
            raise AssertionError(f"page stopped early: {seen['errors']}")
    else:
        raise AssertionError("page keeps rerunning (loop)")
    assert not seen["errors"], seen["errors"]


def main() -> None:
    from utils import eda

    if eda.LOCAL_CSV.exists():
        raise SystemExit("data/train.csv already exists - refusing to overwrite it.")
    eda.DATA_DIR.mkdir(exist_ok=True)
    make_synthetic_ames(700, seed=3).to_csv(eda.LOCAL_CSV, index=False)
    try:
        for click, pick in [(None, 0), (None, 3), ("NoRidge", 0), ("OldTown", 2), ("Sawyer", 5)]:
            state: dict = {}
            run_page(state, click, pick)
            if click:
                assert state["sel_hood"] == click, (state.get("sel_hood"), click)
            print(f"click={click} pick={pick}: OK (selected {state['sel_hood']})")
    finally:
        eda.LOCAL_CSV.unlink(missing_ok=True)
        try:
            eda.DATA_DIR.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
