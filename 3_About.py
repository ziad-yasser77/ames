"""Page 5: project documentation, consistent with the notebook."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from utils.model_loader import get_metadata_or_none  # noqa: E402
from utils.styling import card, grid, hero, note, section, setup_page  # noqa: E402

setup_page("About", "ℹ️")
hero("Documentation", "About the project",
     "What the model does, how it was built and what its limits are.")

meta = get_metadata_or_none()
d = meta["data"] if meta else None

section("Objective")
st.markdown("Predict the sale price (`SalePrice`, USD) of a house from its physical features, and "
            "package the final trained pipeline in an easy-to-use web app.")

section("Dataset")
size = (f"The notebook's raw data has **{d['n_rows_raw']:,} houses** and **{d['n_raw_features']} "
        f"input features**; {d['outliers_removed']} extreme outliers were removed, leaving "
        f"{d['n_rows_modelling']:,} for modelling." if d else
        "The raw data is the Ames, Iowa housing dataset (`train.csv`).")
st.markdown(f"Ames, Iowa residential sales from **2006-2010** (the Ames Housing dataset). {size} "
            "Two houses with `GrLivArea > 4000` and `SalePrice < 300,000` were removed after the "
            "exploratory analysis because they distort the model.")
if d:
    s = d["split_sizes"]
    st.markdown(f"Split (seed 42): **train {s['train']}** (70%) for fitting and cross-validation, "
                f"**validation {s['validation']}** (15%) for choosing the model, "
                f"**test {s['test']}** (15%) for the final, one-time evaluation.")

section("Data preprocessing")
grid([
    card("Missing values", "In this dataset a missing value in columns such as PoolQC or "
         "GarageType means the feature does not exist, so categories are filled with 'None' "
         "(ordinal) or 'Missing' (nominal). Numeric 'zero' columns (areas, counts) are filled "
         "with 0; other numeric columns with the training median."),
    card("Ordinal features", "Quality / condition scales (e.g. ExterQual, KitchenQual, "
         "BsmtExposure, Functional) become ordered integer codes using fixed category orders."),
    card("Nominal features", "One-hot encoding that ignores unseen categories and groups "
         "categories with fewer than 10 training examples."),
    card("Scaling & skew", "For Ridge and SVR, numeric features are log-transformed when skewed "
         "(training skewness > 0.75) and standardised. Tree models use raw values."),
    card("Log target", "SalePrice is modelled as log(1 + price) and converted back to dollars "
         "inside the pipeline, because the price distribution is strongly right-skewed."),
])

section("Feature engineering")
st.markdown(
    "- `TotalBaths` = full + 0.5 × half baths (above ground and basement)\n"
    "- `TotalPorchSF` = sum of all porch areas\n"
    "- `TotalSF` = basement + 1st floor + 2nd floor area\n"
    "- `HouseAge` = year sold − year built; `YearsSinceRemodel` = year sold − year remodeled\n"
    "- `HasGarage`, `HasBasement`, `HasPool`, `HasFireplace` yes/no flags\n"
    "- `MSSubClass` is treated as a category code, not a number\n"
    "- The merged source columns (and `GarageYrBlt`) are dropped"
)

section("Algorithms")
st.markdown(
    "Five candidates are compared: **Ridge** (regularised linear regression), "
    "**Support Vector Regression** (RBF kernel), **Random Forest**, **Gradient Boosting**, and a "
    "**weighted blend** of those four whose weights are searched on the validation set. "
    "All preprocessing sits inside one scikit-learn pipeline wrapped in "
    "`TransformedTargetRegressor`."
)

section("Hyperparameter tuning")
st.markdown(
    "Ridge and SVR use `GridSearchCV`; Random Forest and Gradient Boosting use "
    "`RandomizedSearchCV` (20 iterations). All searches use 5-fold cross-validation on the "
    "**training split only**, scored by RMSE. The selected values are listed on the "
    "Model Performance page."
)

section("Model evaluation")
st.markdown(
    "Models are compared on the validation set; the final model is the one with the lowest "
    "validation RMSE, then scored once on the test set (MAE, RMSE, R²). Residual diagnostics and "
    "permutation feature importance are reported on the Model Performance page."
)
if meta:
    st.markdown(f"Model currently used by this app: **{meta['final_model']}**.")

section("Limitations")
note("The model only knows Ames, Iowa in 2006-2010. It should not be used for other places or for "
     "current prices, errors are larger for the cheapest and most expensive homes, and rare "
     "neighborhoods or unusual houses have little training data. It is an estimate, not an appraisal.")
