# Employee Burnout Analysis and Prediction

## Project Overview

Employee Wellness Intelligence is an interactive machine-learning project that analyzes and predicts employee Burn Rate using the supplied workforce wellness workbook. The project follows a supervised regression approach and uses predictions only to support employee wellbeing and organizational planning.

## Repository

- Repository name: `employee-burnout-analysis-prediction`
- GitHub URL: `https://github.com/adityarawat-05/employee-burnout-analysis-prediction`
- Student name: `Aditya Rawat`

## Problem Statement

Employee burnout can affect wellbeing, productivity, and retention. The objective is to predict a continuous Burn Rate from 0 to 1 and identify patterns associated with burnout.

The output must not be used to punish, rank, discriminate against, or make employment decisions about employees.

## Objectives

- Inspect and validate the supplied dataset.
- Perform cleaning and exploratory data analysis.
- Train and compare regression models.
- Tune and evaluate the best model on a held-out test set.
- Explain important features and observed relationships.
- Provide ethical, employee-support recommendations.
- Deliver an interactive Streamlit dashboard.

## Dataset

- Workbook: `data/raw/workforce_wellness_analytics.xlsx`
- Worksheet: `in`
- Rows: 22,750
- Original columns: 9
- Target: `Burn Rate`
- Identifier excluded from modeling: `Employee ID`

Original missing-value counts:

- Resource Allocation: 1,381
- Mental Fatigue Score: 2,117
- Burn Rate: 1,124

No duplicate complete rows or out-of-range numeric values were found in the supplied workbook.

Target-missing rows are excluded from supervised training because they do not contain a valid target label. Predictor missing values remain available and are median- or most-frequent-imputed inside the scikit-learn pipeline fitted only on training folds.

## Technologies

- Python 3
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Joblib
- Git and GitHub

## Project Architecture

```text
employee-burnout-analysis-prediction/
├── data/
│   ├── raw/
│   │   └── workforce_wellness_analytics.xlsx
│   └── processed/
├── notebooks/
│   └── employee_burnout_analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── prediction.py
├── models/
│   └── best_burnout_model.joblib
├── dashboard/
│   └── app.py
├── reports/
│   ├── figures/
│   └── model_comparison.csv
├── tests/
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation

```bash
git clone [ADD GITHUB CLONE URL]
cd employee-burnout-analysis-prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the supplied workbook at:

```text
data/raw/workforce_wellness_analytics.xlsx
```

## Run the Notebook

```bash
jupyter notebook
```

Open `notebooks/employee_burnout_analysis.ipynb` and run all cells from the beginning.

Command-line execution:

```bash
python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/employee_burnout_analysis.ipynb \
  --inplace \
  --ExecutePreprocessor.timeout=1200
```

## Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`.

## Machine-Learning Methodology

1. Separate features from the target.
2. Exclude `Employee ID`.
3. Derive tenure features from `Date of Joining` using a fixed 2009-01-01 analysis snapshot.
4. Use an 80:20 train-test split with random seed 42.
5. Use one-hot encoding for categorical features.
6. Use median imputation and standard scaling for numeric features.
7. Fit preprocessing only inside training pipelines.
8. Compare five regressors with five-fold cross-validation.
9. Tune the best cross-validation model using training data only.
10. Evaluate the final model once on the held-out test set.

## Cross-Validated Model Comparison

| Model | CV MAE | CV RMSE | CV R² |
|---|---:|---:|---:|
| Gradient Boosting | 0.048651 | 0.062284 | 0.901955 |
| Random Forest | 0.050447 | 0.065686 | 0.890942 |
| Linear Regression | 0.053820 | 0.071459 | 0.870963 |
| Decision Tree | 0.064612 | 0.086442 | 0.811094 |
| Dummy Regressor | 0.160067 | 0.198979 | -0.000064 |

## Final Tuned Model

The tuned Gradient Boosting model used 150 estimators, learning rate 0.1, maximum depth 4, subsample 0.9, and minimum leaf samples 5.

Held-out test performance:

- MAE: `0.047386`
- RMSE: `0.060441`
- R²: `0.904089`

The test set was not used during tuning or cross-validation selection.

## Key Findings

Actual observed relationships from the supplied data include:

- Mental Fatigue Score correlation with Burn Rate: `0.9444`
- Resource Allocation correlation with Burn Rate: `0.8550`
- Female mean Burn Rate: `0.4228`
- Male mean Burn Rate: `0.4843`
- WFH available mean Burn Rate: `0.3960`
- WFH unavailable mean Burn Rate: `0.5178`
- Burn Rate generally increased across higher designation levels.

These are associations in observational data, not evidence of causation.

## Organizational Recommendations

1. Use predictions only as confidential wellness-support signals.
2. Review workload allocation and workload peaks.
3. Provide voluntary mental-health and fatigue-support resources.
4. Offer role-appropriate flexible-working arrangements.
5. Monitor aggregate Burn Rate trends and assess interventions over time.

Do not use model output for discipline, termination, ranking, or discrimination.

## Screenshots

Dashboard screenshots are not supplied by the project automatically. After running the dashboard, place approved screenshots here:

```text
reports/figures/dashboard_executive_overview.png
reports/figures/dashboard_eda.png
reports/figures/dashboard_prediction.png
```

Generated model and EDA charts are already available in `reports/figures/`.

## Testing

```bash
python -m unittest discover -s tests -v
python -m compileall -q src dashboard tests
```

## Limitations

- The results are based on observational data.
- Correlation and feature importance do not establish causation.
- Missing target rows cannot be used for supervised regression.
- The dataset represents a limited date and organizational context.
- Predictions do not provide medical or employment determinations.

## Ethical Considerations

The model should support voluntary wellness conversations and aggregate planning. It must remain human-supervised and cannot replace professional judgment. Individual predictions must not affect compensation, performance reviews, scheduling, discipline, termination, or promotion decisions.

## Future Improvements

- Add calibrated uncertainty intervals.
- Compare additional algorithms and temporal validation.
- Perform fairness checks across relevant employee groups.
- Add protected-data governance and access controls.
- Collect more recent and longitudinal workplace data.

## Presentation

TIRTC presentation content and slide placeholders are prepared after the project phases are complete. Replace `[ADD STUDENT NAME]`, `[ADD GITHUB URL]`, certificate details, demo link, and approved screenshots before submission.
