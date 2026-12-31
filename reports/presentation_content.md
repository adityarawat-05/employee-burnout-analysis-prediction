# TIRTC Presentation Content

## Slide 1 - Student Name and Project Title

- Student Name: `[ADD STUDENT NAME]`
- Project Title: Employee Burnout Analysis and Prediction

## Slide 2 - Problem Statement

- Employee burnout affects wellbeing, productivity, and retention.
- Objective: predict employee Burn Rate between 0 and 1.
- Identify workplace and wellness patterns associated with burnout.
- Predictions support wellbeing and must not enable punishment or employment discrimination.

## Slide 3 - Detailed Project Description

- Dataset: 22,750 records from the supplied workbook.
- Target: Burn Rate.
- Identifier excluded: Employee ID.
- Missing predictor values handled with median or most-frequent imputation inside the pipeline.
- Date of Joining converted to fixed-reference tenure features.
- Exploratory analysis includes distributions, correlations, category comparisons, and tenure.
- Regression models: Dummy, Linear, Decision Tree, Random Forest, and Gradient Boosting.

## Slide 4 - Who Are the End Users?

- HR and People Analytics teams.
- Employee wellbeing and occupational-health teams.
- Managers using aggregate workload insights.
- Project evaluators and TIRTC mentors.
- Employees receiving confidential, voluntary support.

## Slide 5 - Technology Used

- Python, Pandas, and NumPy.
- Matplotlib, Seaborn, and Plotly.
- Scikit-learn.
- Jupyter Notebook.
- Streamlit.
- Joblib.
- Git and GitHub.

## Slide 6 - Results, Demo Link, and Code Screenshots

Held-out test results:

- MAE: 0.047386
- RMSE: 0.060441
- R²: 0.904089

- Demo Link: `[ADD DEMO LINK]`
- GitHub: `[ADD GITHUB URL]`
- Code Screenshot: employee-burnout-analysis notebook and saved pipeline.

## Slide 7 - Project Workflow and Methodology

1. Inspect and validate the workbook.
2. Clean target-missing rows and identify missing predictors.
3. Engineer tenure features.
4. Build a leakage-safe preprocessing pipeline.
5. Split 80% training and 20% test data.
6. Compare models with five-fold cross-validation.
7. Tune Gradient Boosting on training data.
8. Evaluate once on held-out test data.
9. Analyze residuals and feature importance.
10. Deploy the Streamlit dashboard.

## Slide 8 - Model Performance and Key Findings

- Lowest cross-validation RMSE: Gradient Boosting at 0.061135 after tuning.
- Final held-out test MAE: 0.047386.
- Final held-out test RMSE: 0.060441.
- Final held-out test R²: 0.904089.
- Mental fatigue correlation: 0.9444.
- Resource allocation correlation: 0.8550.
- WFH unavailable mean Burn Rate: 0.5178.
- WFH available mean Burn Rate: 0.3960.
- Correlation and importance do not establish causation.

## Slide 9 - Completion Certificate and Demo Link

- Completion Certificate: `[ADD COMPLETED VOIS PORTAL CERTIFICATE]`
- Demo Link: `[ADD DEMO LINK]`
- GitHub Repository: `[ADD GITHUB URL]`
- Student Name: `[ADD STUDENT NAME]`

## Slide 10 - Thank You

- Thank you.
- Student Name: `[ADD STUDENT NAME]`
- GitHub: `[ADD GITHUB URL]`
- Demo: `[ADD DEMO LINK]`
