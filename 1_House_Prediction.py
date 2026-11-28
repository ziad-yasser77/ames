"""Pages 2 + 3: input form and prediction results (switched with session state)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from utils.input_schema import (FIELDS, GROUPS, default_for, display_label,  # noqa: E402
                                select_options)
from utils.model_loader import artifacts_available, get_metadata, get_model  # noqa: E402
from utils.prediction import run_prediction  # noqa: E402
from utils.styling import (LIGHT, TEAL, hero, metric_card, note,  # noqa: E402
                           section, setup_page, setup_required, show_chart,
                           show_table, style_figure, usd)
from utils.validation import validate_inputs  # noqa: E402

setup_page("House Prediction", "🏡")
hero("Prediction", "Estimate a house price",
     "Describe the property below. Everything is validated first, then passed unchanged "
     "to the saved model pipeline.")

if not artifacts_available():
    setup_required()
    st.stop()

try:
    meta = get_metadata()
    model = get_model()
except Exception as exc:  # noqa: BLE001
    st.error("The saved model could not be loaded. Re-export it with `python train_model.py` "
             "using the same Python / scikit-learn versions as this app.")
    st.exception(exc)
    st.stop()

ss = st.session_state
ss.setdefault("view", "form")
ss.setdefault("saved_inputs", {})
ss.setdefault("result", None)


# --------------------------------------------------------------------------- #
# callbacks
# --------------------------------------------------------------------------- #
def reset_all() -> None:
    for key in [k for k in ss if k.startswith("in_")]:
        del ss[key]
    ss["saved_inputs"] = {}
    ss["result"] = None
    ss["view"] = "form"


def back_to_form() -> None:
    ss["view"] = "form"


# --------------------------------------------------------------------------- #
# results view
# --------------------------------------------------------------------------- #
def render_results() -> None:
    res = ss["result"]
    final = meta["final_model"]
    test = meta["metrics"][final]["test"]
    price = res["price"]
    summary = meta["price_summary"]

    st.markdown(
        f'<div class="hp-result"><div class="label">Estimated sale price</div>'
        f'<div class="price">{usd(price)}</div>'
        f'<div class="sub">Model: {final} · values in USD</div></div>',
        unsafe_allow_html=True,
    )
    for w in res["warnings"]:
        st.warning(w)

    diff = price - summary["median"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(metric_card("Typical error (test MAE)", usd(test["MAE"]),
                            "average miss on unseen houses"), unsafe_allow_html=True)
    c2.markdown(metric_card("Training median price", usd(summary["median"]),
                            f"this estimate is {usd(abs(diff))} {'above' if diff >= 0 else 'below'}"),
                unsafe_allow_html=True)
    c3.markdown(metric_card("Test R²", f"{test['R2'] * 100:.1f}%", "notebook test evaluation"),
                unsafe_allow_html=True)

    # where the estimate sits in the training price distribution
    edges, counts = summary["hist_edges"], summary["hist_counts"]
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    fig = go.Figure(go.Bar(x=centers, y=counts, marker_color=LIGHT, name="Training houses"))
    fig.add_vline(x=price, line_color=TEAL, line_width=3,
                  annotation_text="Your estimate", annotation_position="top")
    fig.update_layout(title="Where this estimate sits among training-set sale prices",
                      xaxis_title="Sale price (USD)", yaxis_title="Houses", showlegend=False,
                      bargap=0.05)
    show_chart(style_figure(fig, 340))

    section("About this estimate")
    top = [r["feature"] for r in meta["permutation_importance"].get(final, [])[:5]]
    drivers = ", ".join(top) if top else "see the Model Performance page"
    note(
        f"The estimate comes from the <b>{final}</b> pipeline. It is a statistical estimate for "
        f"Ames, Iowa in 2006-2010, not an appraisal. On unseen houses the typical miss was about "
        f"<b>{usd(test['MAE'])}</b> (MAE); individual errors can be larger. "
        f"Across the validation set the model relied most on: <b>{drivers}</b> "
        f"(a global ranking, not specific to this house)."
    )

    with st.expander("Inputs used for this estimate"):
        rows = []
        for f in FIELDS:
            v = res["inputs"][f.name]
            rows.append({"Feature": f.label,
                         "Value": display_label(f.name, v) if f.kind == "select" else f"{v:,}"})
        show_table(pd.DataFrame(rows))
        st.caption(f"{len(meta['raw_columns']) - len(FIELDS)} other model columns were not asked "
                   "and used training-data defaults (median / most frequent value).")

    b1, b2, _ = st.columns([1, 1, 2])
    b1.button("Make another prediction", type="primary", on_click=back_to_form)
    b2.button("Reset form", on_click=reset_all)


# --------------------------------------------------------------------------- #
# form view
# --------------------------------------------------------------------------- #
def render_field(field, container, saved: dict):
    key = f"in_{field.name}"
    default = saved.get(field.name, default_for(field, meta))
    help_text = field.help or None
    if field.kind == "select":
        opts = select_options(field.name, meta)
        if default not in opts:
            default = default_for(field, meta)
        return container.selectbox(
            field.label, opts, index=opts.index(default), key=key, help=help_text,
            format_func=lambda v, n=field.name: display_label(n, v))
    if field.kind == "slider":
        return container.slider(field.label, int(field.min), int(field.max), int(default),
                                key=key, help=help_text)
    return container.number_input(
        field.label, min_value=int(field.min), max_value=int(field.max),
        value=int(default), step=int(field.step), key=key, help=help_text)


def render_form() -> None:
    saved = ss["saved_inputs"]
    values: dict = {}
    with st.form("prediction_form", border=False):
        for i, (gkey, title, desc) in enumerate(GROUPS):
            with st.expander(title, expanded=i < 2):
                st.caption(desc)
                cols = st.columns(3)
                group_fields = [f for f in FIELDS if f.group == gkey]
                for j, field in enumerate(group_fields):
                    values[field.name] = render_field(field, cols[j % 3], saved)
        submitted = st.form_submit_button("Estimate price", type="primary")

    st.button("Reset to defaults", on_click=reset_all)
    with st.expander("How features that are not on this form are handled"):
        st.markdown(
            f"The model uses **{len(meta['raw_columns'])} raw columns**. This form asks for "
            f"**{len(FIELDS)}** of them. Every other column (for example lot frontage, condition "
            "codes, sale type) is filled with a fixed, documented default computed from the "
            "**training split**: the median for numbers and the most frequent value for "
            "categories (or 'missing' if that is most frequent). No random values are used, and "
            "the results are fully reproducible. `GarageYrBlt` is not asked because the notebook "
            "drops it before modelling."
        )

    if not submitted:
        return

    check = validate_inputs(values, meta)
    if not check.ok:
        st.error("Please fix the following before estimating:")
        for msg in check.errors:
            st.markdown(f"- {msg}")
        return
    try:
        result = run_prediction(model, meta, values)
    except Exception as exc:  # noqa: BLE001
        st.error(f"The prediction could not be computed: {exc}")
        return

    ss["saved_inputs"] = values
    ss["result"] = {"price": result.price, "warnings": check.warnings, "inputs": values}
    ss["view"] = "results"
    st.rerun()


if ss["view"] == "results" and ss["result"] is not None:
    render_results()
else:
    render_form()
