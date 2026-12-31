"""Employee Wellness Intelligence Streamlit dashboard."""

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_burn_rate


RAW_DATA = PROJECT_ROOT / "data/raw/workforce_wellness_analytics.xlsx"
MODEL_COMPARISON = PROJECT_ROOT / "reports/model_comparison.csv"
FIGURES = PROJECT_ROOT / "reports/figures"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_excel(RAW_DATA, sheet_name="in")


def set_page_style() -> None:
    st.set_page_config(
        page_title="Employee Wellness Intelligence",
        page_icon="E",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .main { background-color: #f7f9fc; }
        [data-testid="stSidebar"] { background-color: #102a43; }
        [data-testid="stSidebar"] * { color: #f7fafc; }
        .kpi-card {
            background: white;
            border: 1px solid #e5eaf1;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 3px 12px rgba(16,42,67,0.06);
        }
        .kpi-card h3 { margin: 0; color: #486581; font-size: 0.95rem; }
        .kpi-card p { margin: 5px 0 0; color: #102a43; font-size: 1.8rem; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="kpi-card"><h3>{label}</h3><p>{value}</p></div>',
        unsafe_allow_html=True,
    )


def executive_overview(df: pd.DataFrame) -> None:
    st.title("Executive Overview")
    st.caption("Employee wellness and burnout indicators")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Employee records", f"{len(df):,}")
    with c2:
        kpi_card("Average Burn Rate", f"{df['Burn Rate'].mean():.3f}")
    with c3:
        kpi_card("Average fatigue score", f"{df['Mental Fatigue Score'].mean():.2f}")
    with c4:
        kpi_card("Average resource allocation", f"{df['Resource Allocation'].mean():.2f}")

    st.divider()
    left, right = st.columns([2, 1])
    with left:
        fig = px.histogram(
            df.dropna(subset=["Burn Rate"]),
            x="Burn Rate",
            nbins=30,
            title="Burn Rate Distribution",
            labels={"Burn Rate": "Burn Rate", "count": "Employee count"},
        )
        fig.update_layout(bargap=0.08)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Key insights")
        valid = df[["Mental Fatigue Score", "Resource Allocation", "Burn Rate"]].dropna()
        fatigue_corr = valid["Mental Fatigue Score"].corr(valid["Burn Rate"])
        resource_corr = valid["Resource Allocation"].corr(valid["Burn Rate"])
        st.write(f"- Mental fatigue correlation: **{fatigue_corr:.3f}**")
        st.write(f"- Resource allocation correlation: **{resource_corr:.3f}**")
        wfh = df.groupby("WFH Setup Available")["Burn Rate"].mean().round(3)
        st.write("- Average Burn Rate by WFH setup:")
        st.dataframe(wfh, use_container_width=True)

        st.info(
            "These results describe observed patterns in the supplied dataset. "
            "They do not establish individual performance or medical diagnoses."
        )


def eda_page(df: pd.DataFrame) -> None:
    st.title("Exploratory Data Analysis")
    st.caption("Filter employee records and explore observed wellness patterns")

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        genders = st.multiselect("Gender", sorted(df["Gender"].dropna().unique()), default=[])
    with f2:
        company_types = st.multiselect("Company Type", sorted(df["Company Type"].dropna().unique()), default=[])
    with f3:
        wfh_options = st.multiselect("WFH Setup", sorted(df["WFH Setup Available"].dropna().unique()), default=[])
    with f4:
        designations = st.multiselect("Designation", sorted(df["Designation"].dropna().unique()), default=[])

    filtered = df.copy()
    if genders:
        filtered = filtered[filtered["Gender"].isin(genders)]
    if company_types:
        filtered = filtered[filtered["Company Type"].isin(company_types)]
    if wfh_options:
        filtered = filtered[filtered["WFH Setup Available"].isin(wfh_options)]
    if designations:
        filtered = filtered[filtered["Designation"].isin(designations)]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} records")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(
            filtered,
            x="Mental Fatigue Score",
            y="Burn Rate",
            color="WFH Setup Available",
            opacity=0.45,
            title="Burn Rate against Mental Fatigue",
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(
            filtered,
            x="Resource Allocation",
            y="Burn Rate",
            color="Designation",
            opacity=0.45,
            title="Burn Rate against Resource Allocation",
        )
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(
            filtered,
            x="Designation",
            y="Burn Rate",
            title="Burn Rate by Designation",
        )
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        category = st.selectbox(
            "Compare category",
            ["Gender", "Company Type", "WFH Setup Available"],
        )
        fig = px.box(
            filtered,
            x=category,
            y="Burn Rate",
            title=f"Burn Rate by {category}",
        )
        st.plotly_chart(fig, use_container_width=True)


def prediction_page() -> None:
    st.title("Burnout Prediction")
    st.caption("Use a model-supported wellness signal, not an employment decision")

    c1, c2 = st.columns(2)
    with c1:
        date_joined = st.date_input("Date of Joining", value=pd.Timestamp("2008-06-01"))
        gender = st.selectbox("Gender", ["Female", "Male"])
        company_type = st.selectbox("Company Type", ["Service", "Product"])
    with c2:
        wfh = st.selectbox("WFH Setup Available", ["Yes", "No"])
        designation = st.slider("Designation", 0, 5, 2)
        resource = st.slider("Resource Allocation", 1.0, 10.0, 4.0, 0.1)
        fatigue = st.slider("Mental Fatigue Score", 0.0, 10.0, 5.0, 0.1)

    if st.button("Predict Burn Rate", type="primary"):
        try:
            prediction = predict_burn_rate(
                {
                    "Date of Joining": pd.Timestamp(date_joined),
                    "Gender": gender,
                    "Company Type": company_type,
                    "WFH Setup Available": wfh,
                    "Designation": designation,
                    "Resource Allocation": resource,
                    "Mental Fatigue Score": fatigue,
                }
            )
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")
            return

        st.subheader("Predicted Burn Rate")
        st.metric("Wellness support score", f"{prediction:.3f}")
        st.progress(min(max(prediction, 0.0), 1.0))

        if prediction < 0.35:
            interpretation = "Lower predicted support need, while regular check-ins remain appropriate."
            suggestions = "Maintain healthy workloads and continue voluntary wellness support."
        elif prediction < 0.65:
            interpretation = "Moderate predicted support need."
            suggestions = "Review workload, encourage flexible support options, and offer confidential feedback."
        else:
            interpretation = "Higher predicted support need."
            suggestions = "Prioritize a confidential wellbeing conversation and review workload and support resources."

        st.info(interpretation)
        st.write(f"**Suggested support:** {suggestions}")
        st.caption(
            "This is a statistical estimate, not a medical diagnosis or a measure of employee performance."
        )


def performance_page() -> None:
    st.title("Model Performance")
    comparison = pd.read_csv(MODEL_COMPARISON)

    st.subheader("Cross-validated model comparison")
    st.dataframe(comparison.round(6), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            comparison,
            x="Model",
            y=["CV MAE", "CV RMSE"],
            barmode="group",
            title="Cross-Validated Error",
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(
            comparison,
            x="Model",
            y="CV R2",
            title="Cross-Validated R-squared",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Held-out test and residual analysis")
    c3, c4 = st.columns(2)
    with c3:
        image = FIGURES / "actual_vs_predicted.png"
        if image.exists():
            st.image(str(image), caption="Actual versus Predicted")
    with c4:
        image = FIGURES / "residual_distribution.png"
        if image.exists():
            st.image(str(image), caption="Residual Distribution")

    st.success(
        "Selected model: Tuned Gradient Boosting "
        "(held-out test MAE 0.047386, RMSE 0.060441, R² 0.904089)."
    )


def feature_insights_page() -> None:
    st.title("Feature Insights")

    c1, c2 = st.columns(2)
    with c1:
        image = FIGURES / "native_feature_importance.png"
        if image.exists():
            st.image(str(image), caption="Native feature importance")
    with c2:
        image = FIGURES / "permutation_feature_importance.png"
        if image.exists():
            st.image(str(image), caption="Permutation importance")

    st.subheader("Business insights")
    st.write("- Mental fatigue showed a strong positive observed correlation with Burn Rate.")
    st.write("- Resource allocation showed a strong positive observed correlation.")
    st.write("- Employees with WFH setup available had a lower observed mean Burn Rate in the supplied data.")
    st.write("- Burn Rate generally increased across higher designation levels.")
    st.warning("Correlation and feature importance do not establish causation.")

    st.subheader("Organizational recommendations")
    recommendations = [
        "Use predictions only as supportive, confidential wellness signals.",
        "Review workload allocation and workload peaks.",
        "Provide voluntary mental-health and fatigue-support resources.",
        "Offer role-appropriate flexible-working options.",
        "Track aggregate trends and assess wellness interventions over time.",
    ]
    for item in recommendations:
        st.write(f"- {item}")


def about_page() -> None:
    st.title("About Employee Wellness Intelligence")

    st.subheader("Project objective")
    st.write(
        "This project predicts employee Burn Rate between 0 and 1 using the supplied "
        "workforce wellness dataset, while identifying patterns that may guide supportive "
        "organizational action."
    )

    st.subheader("Problem statement")
    st.write(
        "Prolonged workplace stress can affect employee wellbeing and retention. "
        "The project evaluates supervised regression methods and presents explainable insights."
    )

    st.subheader("Dataset")
    st.write("- Source: `data/raw/workforce_wellness_analytics.xlsx`")
    st.write("- Worksheet: `in`")
    st.write("- 22,750 employee records and 9 original columns")
    st.write("- Employee ID is excluded from all predictive features")

    st.subheader("Technology stack")
    st.write("Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Scikit-learn, Streamlit")

    st.subheader("Methodology")
    st.write(
        "The pipeline performs median or most-frequent imputation, one-hot encoding, "
        "numerical scaling, an 80:20 split, five-fold cross-validation, tuning, "
        "held-out test evaluation, and feature explainability."
    )

    st.subheader("Limitations")
    st.write("- The data are observational and cannot establish causality.")
    st.write("- Missing target values were excluded from supervised training.")
    st.write("- The supplied data cover a limited date range and workplace context.")
    st.write("- Predictions should not replace professional, medical, or human judgement.")

    st.subheader("Ethical considerations")
    st.write(
        "Use aggregated insights and individual predictions only to support employees. "
        "Do not rank employees, automate disciplinary decisions, or enable discrimination."
    )


def main() -> None:
    set_page_style()
    df = load_data()

    st.sidebar.title("Employee Wellness")
    st.sidebar.caption("Intelligence Dashboard")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Executive Overview",
            "Exploratory Data Analysis",
            "Burnout Prediction",
            "Model Performance",
            "Feature Insights",
            "About Project",
        ],
    )

    if page == "Executive Overview":
        executive_overview(df)
    elif page == "Exploratory Data Analysis":
        eda_page(df)
    elif page == "Burnout Prediction":
        prediction_page()
    elif page == "Model Performance":
        performance_page()
    elif page == "Feature Insights":
        feature_insights_page()
    else:
        about_page()


if __name__ == "__main__":
    main()
