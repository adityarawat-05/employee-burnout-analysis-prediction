"""Data loading and preprocessing helpers for employee burnout analysis."""

from pathlib import Path
from typing import Iterable, Union

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "Burn Rate"
ID_COLUMN = "Employee ID"
DATE_COLUMN = "Date of Joining"
ANALYSIS_REFERENCE_DATE = pd.Timestamp("2009-01-01")


def load_raw_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """Load the supplied workbook from the required worksheet."""
    return pd.read_excel(path, sheet_name="in")


def add_tenure_features(
    df: pd.DataFrame,
    reference_date: pd.Timestamp = ANALYSIS_REFERENCE_DATE,
) -> pd.DataFrame:
    """Add tenure features using a fixed analysis snapshot date."""
    result = df.copy()
    joining_dates = pd.to_datetime(result[DATE_COLUMN], errors="coerce")
    tenure_days = (reference_date - joining_dates).dt.days
    result["Tenure Days"] = tenure_days
    result["Tenure Years"] = tenure_days / 365.25
    result["Joining Year"] = joining_dates.dt.year
    result["Joining Month"] = joining_dates.dt.month
    return result


def clean_for_modeling(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Remove rows without a target and separate features from the target."""
    cleaned = df.drop(columns=[ID_COLUMN]).copy()
    cleaned = add_tenure_features(cleaned)

    cleaned = cleaned.loc[cleaned[TARGET_COLUMN].notna()].copy()
    y = cleaned[TARGET_COLUMN].clip(lower=0.0, upper=1.0)
    X = cleaned.drop(columns=[TARGET_COLUMN, DATE_COLUMN])
    return X, y


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify categorical and numerical feature columns."""
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numerical = X.select_dtypes(include=["number"]).columns.tolist()
    return categorical, numerical


def build_preprocessor(
    categorical_columns: Iterable[str],
    numerical_columns: Iterable[str],
) -> ColumnTransformer:
    """Build a training-only-fitted preprocessing pipeline."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, list(categorical_columns)),
            ("numerical", numerical_pipeline, list(numerical_columns)),
        ]
    )
