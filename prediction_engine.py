
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_DIR = Path.cwd() / "saved_models"
PREDICTION_DIR = Path.cwd() / "prediction_results"
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

AVAILABLE_MODELS = {

    "Primary_Model",

    "Age_Only_Comparison",

    "Multivariable_Alternative",

    "Full_Feature_Reference",

    "Recall_Oriented_Alternative"
}


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(role="Primary_Model"):

    if role not in AVAILABLE_MODELS:

        raise ValueError(f"Unknown model role: {role}")

    file_path = MODEL_DIR / f"{role.lower()}.joblib"

    if not file_path.exists():

        raise FileNotFoundError(
            f"Model file not found: {file_path}"
        )

    return joblib.load(file_path)


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

def validate_input(data, model_bundle):

    if isinstance(data, dict):

        data = pd.DataFrame([data])

    elif isinstance(data, pd.DataFrame):

        data = data.copy()

    else:

        raise TypeError(
            "Input must be a dictionary or pandas DataFrame."
        )

    if data.empty:

        raise ValueError("Input data cannot be empty.")

    if data.columns.duplicated().any():

        raise ValueError("Duplicate input columns detected.")

    required_features = model_bundle["features"]

    missing_features = [

        feature

        for feature in required_features

        if feature not in data.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Preserve expected feature order
    data = data[required_features].copy()

    schema = model_bundle["input_schema"]

    for feature in required_features:

        rules = schema[feature]

        if data[feature].isna().any():

            raise ValueError(
                f"Missing values detected in {feature}."
            )

        if rules["type"] == "integer":

            if data[feature].map(
                lambda x: isinstance(x, (bool, np.bool_))
            ).any():

                raise ValueError(
                    f"{feature} must be a numeric integer."
                )

            values = pd.to_numeric(
                data[feature],
                errors="coerce"
            )

            if values.isna().any():

                raise ValueError(
                    f"{feature} must be numeric."
                )

            if not np.isfinite(values).all():

                raise ValueError(
                    f"{feature} contains non-finite values."
                )

            if not (values % 1 == 0).all():

                raise ValueError(
                    f"{feature} must contain integer values."
                )

            if not values.between(
                rules["minimum"],
                rules["maximum"]
            ).all():

                raise ValueError(
                    f"{feature} must be between "
                    f"{rules['minimum']} and "
                    f"{rules['maximum']}."
                )

            data[feature] = values.astype(int)

        else:

            data[feature] = (
                data[feature]
                .astype(str)
                .str.strip()
            )

            allowed_values = rules["allowed_values"]

            invalid_values = data.loc[
                ~data[feature].isin(allowed_values),
                feature
            ].unique().tolist()

            if invalid_values:

                raise ValueError(
                    f"Invalid values for {feature}: "
                    f"{invalid_values}. "
                    f"Allowed values: {allowed_values}"
                )

    return data


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_osteoporosis(
    data,
    role="Primary_Model",
    model_bundle=None
):

    if model_bundle is None:

        model_bundle = load_model(role)

    validated_data = validate_input(
        data,
        model_bundle
    )

    pipeline = model_bundle["pipeline"]

    threshold = model_bundle["threshold"]

    positive_index = list(
        pipeline.classes_
    ).index(1)

    probabilities = pipeline.predict_proba(
        validated_data
    )[:, positive_index]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = validated_data.copy()

    results["Predicted Class"] = predictions

    results["Predicted Status"] = np.where(
        predictions == 1,
        "Predicted Osteoporosis",
        "Predicted No Osteoporosis"
    )

    results["Estimated Positive Probability"] = probabilities

    results["Estimated Negative Probability"] = (
        1 - probabilities
    )

    results["Classification Threshold"] = threshold

    results["Model"] = model_bundle["model"]

    results["Model Role"] = model_bundle["role"]

    results["Number of Predictors"] = (
        model_bundle["number_of_features"]
    )

    results["Research Warning"] = (
        "Dataset-specific research prediction. "
        "Not a clinical diagnosis or future disease risk estimate."
    )

    return results
