"""Reusable regression evaluation helpers."""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate


def evaluate_models_cross_validation(
    models,
    X,
    y,
    preprocessor,
    cv: int = 5,
) -> pd.DataFrame:
    """Compare pipeline models using 5-fold cross-validation."""
    from sklearn.pipeline import Pipeline

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }
    rows = []

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        rows.append(
            {
                "Model": name,
                "CV MAE": -results["test_MAE"].mean(),
                "CV RMSE": -results["test_RMSE"].mean(),
                "CV R2": results["test_R2"].mean(),
            }
        )

    return pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)


def save_model_comparison(
    comparison: pd.DataFrame,
    output_path: Union[str, Path],
) -> None:
    """Save model metrics as a CSV report."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)
