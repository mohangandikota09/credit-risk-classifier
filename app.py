import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.preprocess import add_features

st.set_page_config(
    page_title="CreditGuard AI | Loan Default Risk Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS Styling ---
st.markdown(
    """
    <style>
    /* Page background */
    .stApp {
        background-color: #F4F6F9;
    }
    /* Main header banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.15);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        color: #CBD5E1;
    }
    /* Section card titles */
    .card-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.75rem;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #E2E8F0;
    }
    /* KPI Metric cards */
    .kpi-card {
        background: #FFFFFF;
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        text-align: left;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }
    /* Decision Banner */
    .decision-box {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border-left: 6px solid;
    }
    .decision-low {
        background-color: #ECFDF5;
        border-color: #10B981;
        color: #065F46;
    }
    .decision-med {
        background-color: #FFFBEB;
        border-color: #F59E0B;
        color: #92400E;
    }
    .decision-high {
        background-color: #FEF2F2;
        border-color: #EF4444;
        color: #991B1B;
    }
    /* Primary Button */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 100%);
        color: white;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.7rem 2rem;
        border-radius: 10px;
        border: none;
        width: 100%;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #1E40AF 0%, #1D4ED8 100%);
        box-shadow: 0 6px 14px rgba(37, 99, 235, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("models/credit_risk_model.joblib")


def calculate_monthly_payment(principal, annual_rate, months):
    r = (annual_rate / 100.0) / 12.0
    if r == 0:
        return principal / months
    return principal * (r * (1 + r) ** months) / ((1 + r) ** months - 1)


def plot_risk_drivers(top_drivers: pd.DataFrame):
    df_plot = top_drivers.sort_values("SHAP Impact", ascending=True)
    colors = ["#EF4444" if v > 0 else "#10B981" for v in df_plot["SHAP Impact"]]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(df_plot["Feature"], df_plot["SHAP Impact"], color=colors, height=0.55)
    ax.axvline(0, color="#64748B", linewidth=1, linestyle="--")

    for bar in bars:
        width = bar.get_width()
        offset = 0.02 if width >= 0 else -0.02
        ha = "left" if width >= 0 else "right"
        ax.text(
            width + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{width:+.3f}",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )

    ax.set_xlabel("Impact on Default Risk (Red = Higher Risk, Green = Lower Risk)", fontsize=9, color="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#1E293B", labelsize=9)
    plt.tight_layout()
    return fig


# --- Hero Header ---
st.markdown(
    """
    <div class="hero-banner">
        <h1>🏦 CreditGuard AI — Loan Default & Credit Risk Engine</h1>
        <p>Automated credit underwriting dashboard powered by Machine Learning & explainable risk drivers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

pipeline = load_model()

# --- Input Form Organized in 3 Cards ---
col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    with st.container(border=True):
        st.markdown('<div class="card-title">👤 Borrower Profile</div>', unsafe_allow_html=True)
        age = st.number_input("Age", min_value=18, max_value=80, value=32)
        education = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed", "Unemployed"])
        months_employed = st.number_input("Months Employed", min_value=0, max_value=600, value=36)
        has_dependents = st.selectbox("Has Dependents", ["Yes", "No"])

with col2:
    with st.container(border=True):
        st.markdown('<div class="card-title">💳 Financial & Credit Health</div>', unsafe_allow_html=True)
        income = st.number_input("Annual Income ($)", min_value=5000, max_value=500000, value=60000, step=1000)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=650)
        dti_ratio = st.slider("Debt-to-Income (DTI) Ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
        num_credit_lines = st.number_input("Number of Credit Lines", min_value=1, max_value=20, value=3)
        has_mortgage = st.selectbox("Has Existing Mortgage", ["Yes", "No"])

with col3:
    with st.container(border=True):
        st.markdown('<div class="card-title">📄 Loan Specifications</div>', unsafe_allow_html=True)
        loan_amount = st.number_input("Loan Amount ($)", min_value=1000, max_value=300000, value=25000, step=500)
        interest_rate = st.slider("Interest Rate (%)", min_value=1.0, max_value=30.0, value=12.5, step=0.1)
        loan_term = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60], index=2)
        loan_purpose = st.selectbox("Loan Purpose", ["Auto", "Business", "Education", "Home", "Other"])
        has_cosigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

# Centered Action Button
_, btn_col, _ = st.columns([1, 1.2, 1])
with btn_col:
    assess_clicked = st.button("Assess Credit Risk", use_container_width=True)

# --- Assessment Output ---
if assess_clicked:
    input_df = pd.DataFrame([{
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti_ratio,
        "Education": education,
        "EmploymentType": employment_type,
        "MaritalStatus": marital_status,
        "HasMortgage": has_mortgage,
        "HasDependents": has_dependents,
        "LoanPurpose": loan_purpose,
        "HasCoSigner": has_cosigner,
    }])

    processed_df = add_features(input_df)
    prob = float(pipeline.predict_proba(processed_df)[0][1])
    lti_ratio = loan_amount / income
    est_monthly = calculate_monthly_payment(loan_amount, interest_rate, loan_term)

    if prob < 0.25:
        tier = "Low Risk"
        recommendation = "Recommended for Standard Approval"
        box_class = "decision-low"
        tier_color = "#10B981"
    elif prob < 0.55:
        tier = "Medium Risk"
        recommendation = "Manual Underwriting Review Recommended"
        box_class = "decision-med"
        tier_color = "#F59E0B"
    else:
        tier = "High Risk"
        recommendation = "High Default Risk — Decline or Require Co-Signer / Collateral"
        box_class = "decision-high"
        tier_color = "#EF4444"

    st.markdown("---")
    st.subheader("📊 Underwriting Risk Report")

    # Decision Banner
    st.markdown(
        f"""
        <div class="decision-box {box_class}">
            <strong style="font-size:1.15rem;">{tier} ({prob * 100:.2f}% Default Probability)</strong><br>
            <span>Underwriting Guidance: {recommendation}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Default Probability</div>'
            f'<div class="kpi-value" style="color:{tier_color};">{prob * 100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Risk Classification</div>'
            f'<div class="kpi-value" style="color:{tier_color};">{tier}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Loan-to-Income Ratio</div>'
            f'<div class="kpi-value">{lti_ratio:.2f}x</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Est. Monthly Payment</div>'
            f'<div class="kpi-value">${est_monthly:,.0f}/mo</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")

    # Feature Impact Calculation (supports both LogisticRegression and Tree models)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(processed_df)
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "coef_"):
        shap_vals = X_trans[0] * model.coef_[0]
    else:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_trans)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1][0]
        elif shap_vals.ndim == 3:
            shap_vals = shap_vals[0, :, 1]
        else:
            shap_vals = shap_vals[0]

    impact_df = pd.DataFrame({
        "Feature": [f.replace("num__", "").replace("cat__", "").replace("_", " ") for f in feature_names],
        "SHAP Impact": shap_vals,
    })
    impact_df["AbsImpact"] = impact_df["SHAP Impact"].abs()
    top_drivers = impact_df.sort_values("AbsImpact", ascending=False).head(6)

    # Chart + Table Side by Side
    chart_col, table_col = st.columns([1.4, 1], gap="medium")

    with chart_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">🔍 Top Risk Drivers (Visual Impact)</div>', unsafe_allow_html=True)
            fig = plot_risk_drivers(top_drivers)
            st.pyplot(fig)
            plt.close(fig)

    with table_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">📋 Factor Breakdown</div>', unsafe_allow_html=True)
            display_df = top_drivers[["Feature", "SHAP Impact"]].copy()
            display_df["Direction"] = display_df["SHAP Impact"].apply(
                lambda x: "⬆️ Increases Risk" if x > 0 else "⬇️ Lowers Risk"
            )
            display_df["SHAP Impact"] = display_df["SHAP Impact"].map(lambda x: f"{x:+.4f}")
            st.dataframe(display_df, use_container_width=True, hide_index=True)