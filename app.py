import os
import sqlite3
import uuid
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="SecurePay | Fraud Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fraud_model.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "creditcard.csv")
DB_PATH = os.path.join(BASE_DIR, "database", "transactions.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# -------------------- STYLING --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f7fc; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#101d35 0%,#172b4d 100%); }
[data-testid="stSidebar"] * { color: #edf3ff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 4px; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }
.hero { background: linear-gradient(110deg,#132440,#2457a7); padding: 26px 30px; border-radius: 18px; color: white; margin-bottom: 22px; }
.hero h1 { color: white; font-size: 30px; margin: 0 0 7px 0; }
.hero p { color: #d7e5ff; margin: 0; }
.metric-card { background: white; border: 1px solid #e6ebf3; border-radius: 15px; padding: 19px 20px; min-height: 112px; box-shadow: 0 3px 14px rgba(20,40,80,.04); }
.metric-label { color: #72809a; font-size: 13px; font-weight: 600; }
.metric-value { color: #152844; font-size: 27px; font-weight: 800; margin-top: 7px; }
.small-note { color: #718096; font-size: 12px; }
div.stButton > button, div.stFormSubmitButton > button { border-radius: 9px; font-weight: 700; min-height: 43px; }
section[data-testid="stMain"] div[data-testid="stMetric"] { background: white; border: 1px solid #e6ebf3; padding: 15px; border-radius: 13px; }
.result-normal { background: #e8f7ef; border: 1px solid #b9e7cc; color: #12633b; padding: 17px; border-radius: 12px; font-weight: 700; }
.result-fraud { background: #fff0f0; border: 1px solid #f3c2c2; color: #a32121; padding: 17px; border-radius: 12px; font-weight: 700; }

/* Main content text visibility */
[data-testid="stAppViewContainer"] .main,
[data-testid="stMain"] { color: #17243a !important; }

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 { color: #17243a !important; font-weight: 700 !important; }

[data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] .stMarkdown p,
[data-testid="stMain"] .stMarkdown li,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] { color: #34445c !important; }

[data-testid="stMain"] [data-testid="stMetric"] {
    background: #ffffff !important; border: 1px solid #e3eaf4 !important;
    border-radius: 13px !important;
}
[data-testid="stMain"] [data-testid="stMetricLabel"],
[data-testid="stMain"] [data-testid="stMetricLabel"] * { color: #64748b !important; }
[data-testid="stMain"] [data-testid="stMetricValue"],
[data-testid="stMain"] [data-testid="stMetricValue"] * { color: #14243d !important; }

[data-testid="stMain"] [data-testid="stAlert"],
[data-testid="stMain"] [data-testid="stAlert"] p { color: #24364f !important; }
[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] > div { color: #17243a !important; }
[data-testid="stMain"] div.stButton > button,
[data-testid="stMain"] div.stFormSubmitButton > button { color: #ffffff !important; }

.hero, .hero h1, .hero p { color: #ffffff !important; }
.result-normal { color: #12633b !important; }
.result-fraud { color: #a32121 !important; }
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL --------------------
@st.cache_resource
def load_bundle(path):
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not all(k in bundle for k in ("model", "scaler", "features")):
        raise ValueError("The model file must contain model, scaler and features.")
    return bundle["model"], bundle["scaler"], bundle["features"]

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Expected: model/fraud_model.pkl")
    st.stop()

try:
    model, scaler, features = load_bundle(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

required_features = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
if set(required_features) - set(features):
    st.error("The saved model does not contain the expected Time, Amount and V1–V28 features. Check the model bundle.")
    st.stop()

# -------------------- DATABASE --------------------
def db_connect():
    return sqlite3.connect(DB_PATH)

def init_db():
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reference TEXT UNIQUE,
                source TEXT,
                amount REAL,
                transaction_time REAL,
                fraud_probability REAL,
                prediction INTEGER,
                status TEXT,
                created_at TEXT
            )
        """)

def get_history():
    with db_connect() as conn:
        return pd.read_sql_query("SELECT * FROM transactions ORDER BY id DESC", conn)

def save_result(source, amount, tx_time, probability, prediction):
    status = "Fraud" if int(prediction) == 1 else "Normal"
    reference = "SP-" + uuid.uuid4().hex[:10].upper()
    with db_connect() as conn:
        conn.execute("""
            INSERT INTO transactions
            (reference, source, amount, transaction_time, fraud_probability, prediction, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            reference, source, float(amount), float(tx_time),
            float(probability) * 100, int(prediction), status,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
    return reference

init_db()

# -------------------- PREDICTION --------------------
def predict_transaction(row):
    frame = pd.DataFrame([row], columns=features)
    frame = frame.copy()
    frame[["Time", "Amount"]] = scaler.transform(frame[["Time", "Amount"]])
    prediction = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0][1])
    return prediction, probability

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("# 💳 SecurePay")
    st.caption("FRAUD INTELLIGENCE PLATFORM")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview", "New Analysis", "Transaction History", "Fraud Alerts"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**MODEL STATUS**")
    st.success("Random Forest loaded")
    st.caption("30 input features · Local demo")
    st.divider()
    st.caption("AIML MINI PROJECT")

history = get_history()
total = len(history)
fraud_total = int((history["status"] == "Fraud").sum()) if total else 0
normal_total = total - fraud_total
amount_total = float(history["amount"].sum()) if total else 0.0

# -------------------- OVERVIEW --------------------
if page == "Overview":
    st.markdown("<div class='hero'><h1>Fraud Intelligence Overview</h1><p>Monitor transaction analyses and identify potentially suspicious activity.</p></div>", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    cards = [
        (a, "ANALYSED TRANSACTIONS", f"{total:,}"),
        (b, "NORMAL PREDICTIONS", f"{normal_total:,}"),
        (c, "FRAUD ALERTS", f"{fraud_total:,}"),
        (d, "ANALYSED VALUE", f"₹{amount_total:,.2f}"),
    ]
    for col, label, value in cards:
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div></div>", unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Prediction distribution")
        if total:
            st.bar_chart(pd.DataFrame({"Transactions": [normal_total, fraud_total]}, index=["Normal", "Potential fraud"]))
        else:
            st.info("No analyses yet. Open New Analysis to get started.")
    with right:
        st.subheader("Analysed transaction value")
        if total:
            st.bar_chart(history.groupby("status")["amount"].sum())
        else:
            st.info("Your analytics will appear here after the first analysis.")
    st.subheader("Recent analyses")
    if total:
        st.dataframe(history[["reference", "source", "amount", "fraud_probability", "status", "created_at"]].head(8), use_container_width=True, hide_index=True)
    else:
        st.info("No transaction records have been created.")

# -------------------- NEW ANALYSIS --------------------
elif page == "New Analysis":
    st.markdown("<div class='hero'><h1>New Transaction Analysis</h1><p>Analyse a transaction with your existing trained Random Forest model.</p></div>", unsafe_allow_html=True)
    st.warning("Your model requires all 30 original inputs: Time, Amount and V1–V28. Merchant, card number and customer name are not features in this model. This is a model demonstration, not a real payment gateway.")
    method = st.radio("Choose input method", ["Use a transaction from the Kaggle dataset", "Enter all 30 model features manually"], horizontal=False)

    if method == "Use a transaction from the Kaggle dataset":
        if not os.path.exists(DATASET_PATH):
            st.error("Dataset not found. Put creditcard.csv inside the dataset folder.")
        else:
            @st.cache_data
            def load_demo_data(path):
                return pd.read_csv(path)
            try:
                demo_df = load_demo_data(DATASET_PATH)
                max_index = len(demo_df) - 1
                chosen = st.number_input("Dataset row number", min_value=0, max_value=max_index, value=0, step=1)
                sample = demo_df.iloc[int(chosen)]
                st.caption("This selects an existing historical dataset row for demonstration; it is not a newly submitted bank transaction.")
                info1, info2, info3 = st.columns(3)
                info1.metric("Transaction amount", f"€{float(sample['Amount']):,.2f}")
                info2.metric("Dataset time", f"{float(sample['Time']):,.0f} sec")
                if "Class" in sample.index:
                    info3.metric("Historical dataset label", "Fraud" if int(sample["Class"]) == 1 else "Normal")
                if st.button("Analyse selected transaction", type="primary", use_container_width=True):
                    row = {feature: float(sample[feature]) for feature in features}
                    pred, prob = predict_transaction(row)
                    ref = save_result(f"Dataset row {int(chosen)}", sample["Amount"], sample["Time"], prob, pred)
                    st.session_state["last_result"] = {"prediction": pred, "probability": prob, "reference": ref, "actual": int(sample["Class"]) if "Class" in sample.index else None}
            except Exception as exc:
                st.error(f"Could not read the dataset: {exc}")

    else:
        st.caption("Enter the original anonymized feature values from a valid transaction record. Do not invent V1–V28 values; arbitrary values produce meaningless predictions.")
        with st.form("manual_transaction_form"):
            top1, top2 = st.columns(2)
            with top1:
                tx_time = st.number_input("Time (seconds)", min_value=0.0, value=0.0, step=1.0)
            with top2:
                amount = st.number_input("Amount", min_value=0.0, value=1.0, step=1.0)
            st.markdown("**Anonymized model features**")
            st.caption("Paste values from a valid source transaction. The model needs all 28 values.")
            feature_values = {}
            for start in range(1, 29, 4):
                cols = st.columns(4)
                for offset, col in enumerate(cols):
                    index = start + offset
                    if index <= 28:
                        with col:
                            feature_values[f"V{index}"] = st.number_input(f"V{index}", value=0.0, format="%.6f", key=f"manual_v{index}")
            manual_submit = st.form_submit_button("Analyse transaction", type="primary", use_container_width=True)
        if manual_submit:
            row = {"Time": tx_time, "Amount": amount, **feature_values}
            pred, prob = predict_transaction(row)
            ref = save_result("Manual feature entry", amount, tx_time, prob, pred)
            st.session_state["last_result"] = {"prediction": pred, "probability": prob, "reference": ref, "actual": None}

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.subheader("Model analysis result")
        if result["prediction"] == 1:
            st.markdown("<div class='result-fraud'>⚠ Potentially fraudulent transaction predicted</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='result-normal'>✓ Transaction predicted as normal</div>", unsafe_allow_html=True)
        x, y = st.columns(2)
        x.metric("Fraud probability", f"{result['probability'] * 100:.2f}%")
        y.metric("Reference", result["reference"])
        if result.get("actual") is not None:
            st.caption(f"Dataset ground-truth label: {'Fraud' if result['actual'] == 1 else 'Normal'}. Model prediction and dataset label can differ.")
        st.caption("A predicted probability is a model score, not proof that a transaction is fraudulent.")

# -------------------- HISTORY --------------------
elif page == "Transaction History":
    st.markdown("<div class='hero'><h1>Transaction History</h1><p>Review and export previously analysed transactions.</p></div>", unsafe_allow_html=True)
    if total:
        q = st.text_input("Search reference or source")
        status_filter = st.selectbox("Prediction status", ["All", "Normal", "Fraud"])
        view = history.copy()
        if q:
            view = view[view["reference"].str.contains(q, case=False, na=False) | view["source"].str.contains(q, case=False, na=False)]
        if status_filter != "All":
            view = view[view["status"] == status_filter]
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("Download history CSV", view.to_csv(index=False).encode("utf-8"), "securepay_transaction_history.csv", "text/csv")
    else:
        st.info("No transaction history yet.")

# -------------------- ALERTS --------------------
elif page == "Fraud Alerts":
    st.markdown("<div class='hero'><h1>Fraud Alerts</h1><p>Review transactions classified as potentially fraudulent by the model.</p></div>", unsafe_allow_html=True)
    alerts = history[history["status"] == "Fraud"] if total else pd.DataFrame()
    if len(alerts):
        st.error(f"{len(alerts)} potentially fraudulent prediction(s) recorded.")
        st.dataframe(alerts, use_container_width=True, hide_index=True)
        st.download_button("Download fraud alerts", alerts.to_csv(index=False).encode("utf-8"), "securepay_fraud_alerts.csv", "text/csv")
    else:
        st.success("No potentially fraudulent predictions recorded.")

st.divider()
st.caption("SecurePay is an educational AIML demonstration. It does not process payments, authenticate cardholders, or make definitive fraud determinations.")
