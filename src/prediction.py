"""Prediction helpers that reuse the saved trained pipeline."""

from pathlib import Path
from typing import Dict, Union

import joblib
import numpy as np
import pandas as pd

from .data_preprocessing import (
    ANALYSIS_REFERENCE_DATE,
    add_tenure_features,
)


DEFAULT_MODEL_PATH = Path("models/best_burnout_model.joblib")


def load_saved_model(model_path: Union[str, Path] = DEFAULT_MODEL_PATH):
    """Load the trained pipeline without retraining."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")
    return joblib.load(path)


def prepare_prediction_input(
    input_values: Dict[str, object],
    reference_date: pd.Timestamp = ANALYSIS_REFERENCE_DATE,
) -> pd.DataFrame:
    """Convert dashboard-style values to the saved model feature format."""
    required_columns = [
        "Date of Joining",
        "Gender",
        "Company Type",
        "WFH Setup Available",
        "Designation",
        "Resource Allocation",
        "Mental Fatigue Score",
    ]
    row = {
        column: input_values.get(column, np.nan)
        for column in required_columns
    }
    resource = row["Resource Allocation"]
    fatigue = row["Mental Fatigue Score"]
    designation = row["Designation"]

    for name, value in [
        ("Resource Allocation", resource),
        ("Mental Fatigue Score", fatigue),
        ("Designation", designation),
    ]:
        if pd.isna(value):
            continue
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be numeric.")

    if not pd.isna(resource) and not 1 <= float(resource) <= 10:
        raise ValueError("Resource Allocation must be between 1 and 10.")
    if not pd.isna(fatigue) and not 0 <= float(fatigue) <= 10:
        raise ValueError("Mental Fatigue Score must be between 0 and 10.")
    if not pd.isna(designation) and not 0 <= int(designation) <= 5:
        raise ValueError("Designation must be between 0 and 5.")

    input_df = pd.DataFrame([row])
    input_df = add_tenure_features(input_df, reference_date=reference_date)
    input_df = input_df.drop(columns=["Date of Joining"])
    return input_df


def predict_burn_rate(
    input_values: Dict[str, object],
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> float:
    """Predict and clip an employee Burn Rate to the valid [0, 1] range."""
    model = load_saved_model(model_path)
    features = prepare_prediction_input(input_values)
    raw_prediction = float(model.predict(features)[0])
    return float(np.clip(raw_prediction, 0.0, 1.0))
