import joblib
import pandas as pd
import streamlit as st

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📡",
    layout="wide",
)

# ── Theme ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.stApp { background: #080e1a; color: #e2e8f0; }

section[data-testid="stSidebar"] {
    background: #0d1526;
    border-right: 1px solid #1e3a5f;
}

h1 { font-size: 2rem; font-weight: 700;
     background: linear-gradient(135deg, #38bdf8, #818cf8);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }

.metric-box {
    background: linear-gradient(135deg, #0f2744, #0f1f3d);
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.metric-label { font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .08em; }
.metric-value { font-size: 2.4rem; font-weight: 700; color: #38bdf8; }

.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    color: white; border: none; border-radius: 10px;
    height: 3em; width: 100%; font-size: 1rem; font-weight: 600;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: .85; }

div[data-testid="stProgress"] > div { background: #1e3a5f; border-radius: 99px; }
div[data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #38bdf8, #818cf8); border-radius: 99px; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("logistic.pkl")

model = load_model()

# ── Sidebar inputs ────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Customer Profile")

    gender     = st.selectbox("Gender",           ["Male", "Female"])
    senior     = st.selectbox("Senior Citizen",   [0, 1])
    partner    = st.selectbox("Partner",           ["Yes", "No"])
    dependents = st.selectbox("Dependents",        ["Yes", "No"])
    internet   = st.selectbox("Internet Service",  ["DSL", "Fiber optic", "No"])
    contract   = st.selectbox("Contract Type",     ["Month-to-month", "One year", "Two year"])
    payment    = st.selectbox("Payment Method",    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    tenure     = st.slider("Tenure (months)",      0, 72, 12)
    monthly    = st.slider("Monthly Charges ($)",  10.0, 150.0, 50.0, step=0.5)
    total      = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0, step=10.0)

# ── Build input frame ─────────────────────────────────────────
input_df = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": senior, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "InternetService": internet,
    "Contract": contract, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": total,
}])

# ── Main panel ────────────────────────────────────────────────
st.title("📡 Customer Churn Predictor")
st.caption("Logistic Regression · Telecom Dataset")

st.divider()

col_pred, col_data = st.columns([1, 1.6], gap="large")

with col_pred:
    st.subheader("Prediction")
    if st.button("Run Prediction →"):
        try:
            pred  = model.predict(input_df)[0]
            proba = model.predict_proba(input_df)[0][1]
            pct   = int(proba * 100)

            churn = pred == 1 or str(pred).lower() == "yes"

            if churn:
                st.error("⚠️ High churn risk")
            else:
                st.success("✅ Customer likely to stay")

            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Churn probability</div>
                <div class="metric-value">{pct}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.progress(pct)

        except Exception as e:
            st.warning("Model input mismatch — check preprocessing.")
            st.code(str(e))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Current inputs**")
    st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)

with col_data:
    st.subheader("Dataset Insights")
    try:
        data = pd.read_csv("customer_churn_prediction_dataset.csv")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Churn distribution**")
            st.bar_chart(data["Churn"].value_counts())
        with c2:
            st.markdown("**Monthly charges**")
            st.line_chart(data["MonthlyCharges"].reset_index(drop=True))

        with st.expander("Raw data preview"):
            st.dataframe(data.head(10), use_container_width=True)

    except FileNotFoundError:
        st.info("Place `customer_churn_prediction_dataset.csv` in the project folder to see insights.")

st.divider()
st.caption("Made with Streamlit · Model: Logistic Regression")