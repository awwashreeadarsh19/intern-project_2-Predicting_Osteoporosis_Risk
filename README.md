# Osteoporosis Status Classification

Research and educational project for classifying recorded osteoporosis
status from demographic, nutritional, lifestyle, and medical features.
The project includes a full analysis notebook, saved model bundles, a
reusable prediction module, and a Streamlit application.

> **Research use only.** This project is not a clinical diagnostic or
> screening tool and does not predict future osteoporosis onset.

## Dataset

[`osteoporosis.csv`](./osteoporosis.csv) contains 1,958 records, an
identifier column, 14 candidate predictors, and the `Osteoporosis` target.
The identifier is not intended to be used as a model feature.

## Project files

- [`osteoporosis_risk_prediction.ipynb`](./osteoporosis_risk_prediction.ipynb)
  — data quality checks, exploratory and statistical analysis, feature
  engineering, model training and tuning, held-out evaluation,
  explainability, and model-artifact generation.
- [`prediction_engine.ipynb`](./prediction_engine.ipynb) — examples for
  individual, multivariable, and batch predictions, input validation, and
  probability visualizations. Its first cell generates
  [`prediction_engine.py`](./prediction_engine.py).
- [`app.py`](./app.py) — Streamlit interface for individual and batch
  predictions, model performance, and research limitations.
- [`requirements.txt`](./requirements.txt) — pinned Python dependencies.
- [`saved_models/`](./saved_models/) — model bundles and metadata, including
  the [model card](./saved_models/MODEL_CARD.md) and
  [input schema](./saved_models/input_schema.json).
- [`prediction_results/`](./prediction_results/) — generated predictions,
  validation reports, and visualizations.

## Setup

Run commands from the project directory so the application can find
`saved_models/` and write to `prediction_results/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the analysis and prediction notebooks

Open `osteoporosis_risk_prediction.ipynb` and execute cells in order. The
analysis covers data preparation, exploratory analysis, baseline and tuned
models, final evaluation, explainability, and saved-model verification.
Some training and analysis cells may take time to complete.

Open `prediction_engine.ipynb` and run its cells from the project directory.
The first cell writes `prediction_engine.py`; the remaining cells demonstrate
the prediction interface and save example outputs under `prediction_results/`.

## Run the Streamlit application

```powershell
python -m streamlit run app.py
```

The app lets you choose among five saved model roles, enter an individual
record, or upload a CSV for batch predictions. It also provides model
performance and research-limitations sections. Inputs are validated against
the selected model's required features and the saved input schema.

## Use the prediction module

`predict_osteoporosis` accepts a dictionary or a pandas DataFrame and returns
a DataFrame containing the predicted class, status, model probability,
classification threshold, and research-use warning.

```python
from prediction_engine import predict_osteoporosis

result = predict_osteoporosis(
    {"Age": 55},
    role="Primary_Model"
)

print(result[[
    "Predicted Status",
    "Estimated Positive Probability",
    "Classification Threshold"
]])
```

Available model roles:

- `Primary_Model`
- `Age_Only_Comparison`
- `Multivariable_Alternative`
- `Full_Feature_Reference`
- `Recall_Oriented_Alternative`

The primary model accepts age values from 18 through 90. Other models require
the features and allowed values defined in `saved_models/input_schema.json`.

## Primary model results

The selected primary model is an age-only Decision Tree with a 0.50
classification threshold. The saved model card reports held-out test
accuracy of 91.60%, precision of 100.00%, recall of 83.16%, F1-score of
0.9081, and ROC-AUC of 0.9268.

Performance is dataset-specific and age-driven. In the overlapping age range
of 18–38 years, the primary model's test recall was 37.74%. Unseen-age
validation produced an F1-score of 0.7729. See the model card for additional
metrics and limitations.

## Limitations

- The model classifies recorded labels in this dataset; it does not estimate
  an individual's future disease risk.
- Age-related class separation and weaker performance for younger
  observations limit generalizability.
- The analysis does not provide independent external clinical validation.
- Do not use the model for diagnosis, screening, or treatment decisions.
- Joblib model files use Python serialization; load only artifacts from
  sources you trust.
