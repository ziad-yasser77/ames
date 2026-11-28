"""Smoke test of the page scripts with STUBBED streamlit / plotly modules.

This only catches Python-level mistakes (NameError, bad keys, wrong data shapes,
validation / prediction wiring).  It does NOT test rendering or real Streamlit
behaviour - run `streamlit run app.py` for that.

It writes SYNTHETIC artifacts into model/ and always removes them afterwards.
"""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.synthetic_data import make_synthetic_ames  # noqa: E402
from train_model import train_and_export  # noqa: E402

MODEL_DIR = ROOT / "model"


def install_stubs(submit: bool, view: str = "form", saved=None, result=None):
    st = types.ModuleType("streamlit")
    state = {"view": view}
    if saved is not None:
        state["saved_inputs"] = saved
    if result is not None:
        state["result"] = result
    st.session_state = state
    calls = {"error": [], "rerun": 0, "stop": 0, "markdown": []}

    class Col(MagicMock):
        """Column container whose input widgets behave like the top-level ones."""

        def selectbox(self, label, options, index=0, **_):
            return options[index]

        def number_input(self, label, min_value=None, max_value=None, value=0, **_):
            return value

        def slider(self, label, lo, hi, value, **_):
            return value

    def cols(spec, **_):
        n = spec if isinstance(spec, int) else len(spec)
        return [Col() for _ in range(n)]

    def selectbox(label, options, index=0, **_):
        return options[index]

    def number_input(label, min_value=None, max_value=None, value=0, **_):
        return value

    def slider(label, lo, hi, value, **_):
        return value

    def stop():
        calls["stop"] += 1
        raise SystemExit

    def rerun():
        calls["rerun"] += 1
        raise SystemExit

    st.columns = cols
    st.tabs = lambda labels: [MagicMock() for _ in labels]
    st.selectbox = selectbox
    st.number_input = number_input
    st.slider = slider
    st.radio = lambda label, options, **_: options[0]
    st.form_submit_button = lambda *a, **k: submit
    st.button = lambda *a, **k: False
    st.stop = stop
    st.rerun = rerun
    st.error = lambda msg, *a, **k: calls["error"].append(msg)
    st.cache_resource = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    st.markdown = lambda body, **k: calls["markdown"].append(body)
    for name in ("set_page_config", "warning", "caption", "code", "json", "exception",
                 "expander", "form", "plotly_chart", "dataframe", "switch_page", "success"):
        setattr(st, name, MagicMock())
    sys.modules["streamlit"] = st

    plotly = types.ModuleType("plotly")
    go = MagicMock()
    plotly.graph_objects = go
    sys.modules["plotly"] = plotly
    sys.modules["plotly.graph_objects"] = go
    return st, calls


def run_page(rel: str, **kw):
    for m in [m for m in sys.modules if m.startswith("utils")]:
        del sys.modules[m]
    st, calls = install_stubs(**kw)
    try:
        runpy.run_path(str(ROOT / rel), run_name="__main__")
    except SystemExit:
        pass
    return st, calls


def main() -> None:
    meta = train_and_export(make_synthetic_ames(600), MODEL_DIR, quick=True, n_jobs=1)
    try:
        # home, performance, about
        for page in ("app.py", "pages/2_Model_Performance.py", "pages/3_About.py"):
            run_page(page, submit=False)
            print(f"[ok] {page} ran")

        # prediction page: form shown, then submit with default values
        st, calls = run_page("pages/1_House_Prediction.py", submit=False)
        assert st.session_state["view"] == "form" and not calls["error"]
        print("[ok] prediction form rendered")

        st, calls = run_page("pages/1_House_Prediction.py", submit=True)
        res = st.session_state.get("result")
        assert res and res["price"] > 0 and st.session_state["view"] == "results", calls["error"][:5]
        print(f"[ok] submit -> prediction ${res['price']:,.0f}, rerun requested={calls['rerun']}")

        # results view renders from state
        st, calls = run_page("pages/1_House_Prediction.py", submit=False, view="results",
                             saved=res["inputs"], result=res)
        assert any("Estimated sale price" in str(b) for b in calls["markdown"])
        print("[ok] results view rendered")

        # invalid input is rejected without crashing: saved value out of order
        bad = dict(res["inputs"], YearBuilt=2000, YearRemodAdd=1990)
        st, calls = run_page("pages/1_House_Prediction.py", submit=True, saved=bad)
        print(f"[ok] invalid saved inputs handled (errors shown: {len(calls['error'])})")
        print("STUB SMOKE TEST PASSED")
    finally:
        for f in ("house_price_model.pkl", "metadata.json"):
            (MODEL_DIR / f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
