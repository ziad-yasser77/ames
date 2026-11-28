"""Home dashboard.  Run with:  streamlit run app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from utils.model_loader import get_metadata_or_none  # noqa: E402
from utils.styling import (card, grid, hero, metric_card, note, section,  # noqa: E402
                           setup_page, usd)

setup_page("Home", "🏠")
meta = get_metadata_or_none()

hero(
    "Ames, Iowa · Machine Learning",
    "House Price Prediction",
    "Estimate a home's sale price from its physical features. The app wraps the full trained "
    "scikit-learn pipeline from the project notebook - feature engineering, preprocessing and "
    "model - so predictions match the notebook exactly.",
)

if st.button("Predict a house price →", type="primary"):
    st.switch_page("pages/1_House_Prediction.py")

section("How it works")
grid([
    card("1 · Describe the house",
         "Fill in the property details - quality, size, age, basement, garage and more. "
         "Anything you leave out is filled from training-data medians."),
    card("2 · One pipeline, no shortcuts",
         "Inputs go straight into the saved pipeline: engineered features, imputation, encoding "
         "and a log-price target that is converted back to dollars automatically."),
    card("3 · Review the estimate",
         "See the predicted price, where it sits in the training price distribution, "
         "and which features matter most to the model."),
])

if meta is None:
    section("Model performance")
    from utils.styling import setup_required
    setup_required()
else:
    final = meta["final_model"]
    test = meta["metrics"][final]["test"]
    section("Model performance",
            f"Final model: <b>{final}</b> · held-out <b>test set</b> "
            f"({meta['data']['split_sizes']['test']} houses)")
    if meta.get("quick_mode"):
        st.error("These artifacts come from a quick test run (tiny models / synthetic data). "
                 "Re-run `python train_model.py --data train.csv` before using the app for real.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(metric_card("R² score", f"{test['R2'] * 100:.2f}%",
                            "share of price variation explained"), unsafe_allow_html=True)
    c2.markdown(metric_card("MAE", usd(test["MAE"], 2), "typical absolute error per house"),
                unsafe_allow_html=True)
    c3.markdown(metric_card("RMSE", usd(test["RMSE"], 2), "penalises large errors more"),
                unsafe_allow_html=True)
    note("These are <b>test-set results from the notebook workflow</b>, an estimate of accuracy on "
         "unseen houses from the same market. They are <b>not a guarantee</b> for any individual "
         "house - single predictions can be off by more.")

section("Good to know")
grid([
    card("Scope", "Trained on Ames, Iowa sales from 2006-2010. Do not use it for other cities "
                  "or for today's prices."),
    card("Unseen inputs", "Rare neighborhoods and unusual houses have little training data, "
                          "so their estimates are less reliable."),
    card("Transparency", "Every metric and chart in this app is read from files produced by the "
                         "training run - nothing is hard-coded."),
])
