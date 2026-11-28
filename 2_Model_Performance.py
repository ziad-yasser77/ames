"""Page 4: model evaluation dashboard - every number is read from metadata.json."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from utils.model_loader import get_metadata_or_none  # noqa: E402
from utils.styling import (GRAY, NAVY, SPLIT_COLORS, TEAL, hero, note,  # noqa: E402
                           section, setup_page, setup_required, show_chart,
                           show_table, style_figure, usd)

setup_page("Model Performance", "📊")
hero("Evaluation", "Model performance",
     "Train, validation and test results for every model in the notebook, plus the features "
     "the final model depends on most.")

meta = get_metadata_or_none()
if meta is None:
    setup_required()
    st.stop()
if meta.get("quick_mode"):
    st.error("These artifacts come from a quick test run, not a full training run. "
             "Re-run `python train_model.py --data train.csv`.")

metrics = meta["metrics"]
final = meta["final_model"]
models = list(metrics)
SPLITS = [("train", "Train"), ("validation", "Validation"), ("test", "Test")]
METRIC_LABEL = {"MAE": "MAE ($, lower is better)", "RMSE": "RMSE ($, lower is better)",
                "R2": "R² (higher is better)"}

sel = meta["selection"]
note(
    f"<b>Selection rule:</b> {sel['rule']}. Auto-selected: <b>{sel['auto_selected']}</b>. "
    f"Model used by the app: <b>{final}</b>"
    + (" (chosen manually when exporting)." if sel["user_override"] else ".")
    + " The test set is only used to report final performance, never to choose a model."
)

tab_overview, tab_split, tab_gap, tab_imp, tab_fit = st.tabs(
    ["Overview", "Metrics by split", "Overfitting check", "Feature importance", "Actual vs predicted"])

# ------------------------------------------------------------------ overview
with tab_overview:
    section("All models", "The notebook's linear model is Ridge regression (regularised linear "
                          "regression); it also compares SVR, Random Forest, Gradient Boosting "
                          "and a weighted blend.")
    rows = []
    for m in models:
        rows.append({
            "Model": m + ("  ★ used by app" if m == final else ""),
            "Val RMSE": usd(metrics[m]["validation"]["RMSE"]),
            "Test MAE": usd(metrics[m]["test"]["MAE"], 2),
            "Test RMSE": usd(metrics[m]["test"]["RMSE"], 2),
            "Test R²": f"{metrics[m]['test']['R2']:.4f}",
        })
    show_table(pd.DataFrame(rows))
    st.caption("Cross-validated RMSE on the training split (used for tuning): "
               + ", ".join(f"{k} {usd(v)}" for k, v in meta["cv_rmse_train_only"].items()))
    if meta.get("blend_weights"):
        st.caption("Weighted-blend weights (searched on validation): "
                   + ", ".join(f"{k} {v:.1f}" for k, v in meta["blend_weights"].items()))
    with st.expander("Tuned hyperparameters"):
        for name, params in meta["best_params"].items():
            st.markdown(f"**{name}**")
            st.json(params, expanded=False)

# ------------------------------------------------------------------ by split
with tab_split:
    metric = st.radio("Metric", ["MAE", "RMSE", "R2"], horizontal=True,
                      format_func=lambda k: {"R2": "R²"}.get(k, k))
    fig = go.Figure()
    for key, label in SPLITS:
        fig.add_bar(name=label, x=models, y=[metrics[m][key][metric] for m in models],
                    marker_color=SPLIT_COLORS[label])
    fig.update_layout(barmode="group", title=METRIC_LABEL[metric], yaxis_title=None)
    if metric == "R2":
        lo = min(metrics[m][k]["R2"] for m in models for k, _ in SPLITS)
        fig.update_yaxes(range=[max(0, lo - 0.05), 1])
    show_chart(style_figure(fig, 400))
    long_rows = [{"Model": m, "Split": lbl, "MAE": usd(metrics[m][k]["MAE"], 2),
                  "RMSE": usd(metrics[m][k]["RMSE"], 2), "R²": f"{metrics[m][k]['R2']:.4f}"}
                 for m in models for k, lbl in SPLITS]
    with st.expander("Full table"):
        show_table(pd.DataFrame(long_rows))

# ------------------------------------------------------------------ overfitting
with tab_gap:
    section("Train vs test R²", "A large gap means the model memorised the training data.")
    gaps = [metrics[m]["train"]["R2"] - metrics[m]["test"]["R2"] for m in models]
    fig = go.Figure(go.Bar(x=models, y=gaps, marker_color=[TEAL if m == final else GRAY for m in models]))
    fig.update_layout(title="R² gap (train − test)", yaxis_title="R² difference", showlegend=False)
    show_chart(style_figure(fig, 340))
    st.caption(f"{final} (highlighted): train R² {metrics[final]['train']['R2']:.3f}, "
               f"validation {metrics[final]['validation']['R2']:.3f}, "
               f"test {metrics[final]['test']['R2']:.3f}.")

# ------------------------------------------------------------------ importance
with tab_imp:
    section("Permutation importance",
            "How much the validation RMSE worsens when one original column is shuffled. "
            "Larger = the model depends on it more. Computed on raw input columns.")
    imp = meta["permutation_importance"]
    choice = st.selectbox("Model", list(imp), index=list(imp).index("Random Forest")
                          if "Random Forest" in imp else 0)
    top = pd.DataFrame(imp[choice]).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["rmse_increase"], y=top["feature"], orientation="h",
                           marker_color=NAVY, error_x=dict(type="data", array=top["std"], color=GRAY)))
    fig.update_layout(title=f"Top 15 features · {choice}", xaxis_title="Increase in validation RMSE ($)",
                      showlegend=False)
    show_chart(style_figure(fig, 520))

# ------------------------------------------------------------------ fit
with tab_fit:
    tp = meta["test_predictions"]
    actual, pred = pd.Series(tp["actual"]), pd.Series(tp["predicted"])
    lim = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=actual, y=pred, mode="markers", marker=dict(color=TEAL, opacity=0.7), name="Houses")
    fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=NAVY, dash="dash"), name="Perfect prediction")
    fig.update_layout(title=f"Test set: actual vs predicted ({final})",
                      xaxis_title="Actual ($)", yaxis_title="Predicted ($)")
    with c1:
        show_chart(style_figure(fig, 400))
    fig2 = go.Figure(go.Histogram(x=actual - pred, marker_color=NAVY, nbinsx=30))
    fig2.update_layout(title="Test residuals (actual − predicted)", xaxis_title="Residual ($)",
                       yaxis_title="Houses", showlegend=False)
    with c2:
        show_chart(style_figure(fig2, 400))
