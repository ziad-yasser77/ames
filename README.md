# House Price Prediction - Streamlit app

A multi-page Streamlit dashboard around the trained scikit-learn pipeline from
`npl44_final.ipynb` (Ames, Iowa housing data). The app never runs the notebook: it loads a
saved pipeline (feature engineering + preprocessing + model + log-target inverse) and passes it
raw house data.

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Train and export the model (once)

The notebook's workflow (same cleaning, split, seeds, tuning grids, blend and selection rule)
is reproduced in `train_model.py`. It needs the Ames `train.csv` (the notebook downloads it from
GitHub; use a local copy or the URL).

```bash
python train_model.py --data path/to/train.csv
# or, with internet access:
python train_model.py            # reads the notebook's GitHub URL
```

It writes:

| File | Content |
|---|---|
| `model/house_price_model.pkl` | the whole fitted pipeline, saved with cloudpickle |
| `model/metadata.json` | metrics for every model on train / validation / test, tuned parameters, permutation importances, input categories and defaults, 5 parity rows |

**Which model is the default?** By default the script follows the notebook's rule: the lowest
*validation* RMSE among the tuned models and the weighted blend. To force a specific model
(e.g. Random Forest) use:

```bash
python train_model.py --data train.csv --final-model "Random Forest"
```

Metrics shown in the app are read from `metadata.json`, so they are exactly what *your* run
produced. Re-training with the same data, seed and library versions should reproduce the notebook's
numbers; different scikit-learn versions can change them slightly.

> Use the same Python / scikit-learn versions to train and to run the app (pickles are
> version-sensitive).

## 3. Verify

```bash
python tests/verify_saved_model.py            # checks the exported model (parity, schema, edge cases)
python tests/test_synthetic_end_to_end.py     # full code-path test on synthetic data
```

## 4. Run the app

```bash
streamlit run app.py
```

## Project structure

```
app.py                      Home dashboard
pages/1_House_Prediction.py Input form + prediction results (session-state driven)
pages/2_Model_Performance.py Metrics, charts, feature importance
pages/3_About.py            Project documentation
model/model_components.py   Notebook's custom classes/functions (importable for the pickle)
utils/                      model_loader, prediction, validation, input_schema, styling
assets/styles.css           Theme (navy / teal)
train_model.py              Reproduces the notebook workflow and exports the artifacts
tests/                      Verification scripts
```

## Design decisions

- **Exact schema.** The model uses 79 raw columns. The form exposes 59; the rest get a fixed
  default from the *training split* (median / most frequent value) - never random values.
- **`GarageYrBlt` is not an input:** the notebook drops it before modelling.
- **`MSSubClass` stays an integer** in the input frame (the pipeline converts it to text), so it
  matches the categories learned in training.
- **Unknown categories** follow the pipeline: ordinal columns -> `-1`, one-hot columns -> all
  zeros. The UI only offers valid categories, and validation rejects anything else.
- **Validation** blocks impossible inputs (negatives, out-of-range, remodel before build,
  fewer rooms than bedrooms + kitchens) and only *warns* about suspicious combinations or values
  outside the training range. Inputs are never silently altered.

## Insights page

`pages/2_Insights.py` shows a rotating globe centred on Ames, Iowa and a zoomed neighbourhood map next to it.
Click a neighbourhood bubble (or pick it from the list) to see its prices, size, quality and age, how it ranks,
how it differs from the city and from its neighbours, and compare it with any other neighbourhood.
Put `train.csv` in `data/` (or upload it from the page). The dataset has no coordinates, so the positions in
`utils/geo.py` are **approximate** - edit them there if you have exact ones.
