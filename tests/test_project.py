import unittest
from pathlib import Path

import pandas as pd

from src.data_preprocessing import clean_for_modeling, load_raw_dataset
from src.prediction import predict_burn_rate


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ProjectSmokeTests(unittest.TestCase):
    def test_raw_dataset_structure(self):
        df = load_raw_dataset(
            PROJECT_ROOT / "data/raw/workforce_wellness_analytics.xlsx"
        )
        self.assertEqual(df.shape[0], 22750)
        self.assertEqual(len(df.columns), 9)
        self.assertIn("Burn Rate", df.columns)
        with pd.ExcelFile(
            PROJECT_ROOT / "data/raw/workforce_wellness_analytics.xlsx"
        ) as workbook:
            self.assertEqual(workbook.sheet_names, ["in"])

    def test_modeling_features_exclude_identifier_and_target(self):
        df = load_raw_dataset(
            PROJECT_ROOT / "data/raw/workforce_wellness_analytics.xlsx"
        )
        X, y = clean_for_modeling(df)
        self.assertNotIn("Employee ID", X.columns)
        self.assertNotIn("Burn Rate", X.columns)
        self.assertNotIn("Date of Joining", X.columns)
        self.assertEqual(len(X), len(y))

    def test_saved_model_prediction_is_bounded(self):
        prediction = predict_burn_rate(
            {
                "Date of Joining": pd.Timestamp("2008-06-01"),
                "Gender": "Female",
                "Company Type": "Service",
                "WFH Setup Available": "No",
                "Designation": 3,
                "Resource Allocation": 7.0,
                "Mental Fatigue Score": 8.0,
            },
            model_path=PROJECT_ROOT / "models/best_burnout_model.joblib",
        )
        self.assertGreaterEqual(prediction, 0.0)
        self.assertLessEqual(prediction, 1.0)

    def test_required_artifacts_exist(self):
        required = [
            PROJECT_ROOT / "notebooks/employee_burnout_analysis.ipynb",
            PROJECT_ROOT / "models/best_burnout_model.joblib",
            PROJECT_ROOT / "reports/model_comparison.csv",
            PROJECT_ROOT / "dashboard/app.py",
        ]
        for path in required:
            self.assertTrue(path.exists(), str(path))
