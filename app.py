import streamlit as st
import numpy as np
import joblib

# ---------------- LOAD MODELS ---------------- #
lr = joblib.load("lr_model.pkl")
rf = joblib.load("rf_model.pkl")
xgb = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Diabetes Prediction", layout="centered")

st.title("🩺 Diabetes Prediction System")
st.write("Enter patient details")

# ---------------- INPUTS ---------------- #
age = st.number_input("Age (years)", 1, 120)

height = st.number_input("Height (cm)", 50.0, 250.0)
weight = st.number_input("Weight (kg)", 10.0, 200.0)

glucose = st.number_input("Glucose Level (mg/dL)", 50, 300)

# ---------------- BP IN ONE LINE ---------------- #
col1, col2 = st.columns(2)

with col1:
    systolic = st.number_input("Systolic BP (mmHg)", 80, 200)

with col2:
    diastolic = st.number_input("Diastolic BP (mmHg)", 50, 130)

# ---------------- BMI ---------------- #
height_m = height / 100
bmi = weight / (height_m ** 2)
st.info(f"Calculated BMI: {round(bmi,2)}")

# ---------------- BP ---------------- #
bp = (systolic + diastolic) / 2
st.info(f"Average BP: {round(bp,2)} mmHg")

# ---------------- MODEL SELECTION ---------------- #
model_type = st.selectbox(
    "Select Model",
    ["Classical Model", "Hybrid Model"]
)

# ---------------- PREPROCESS ---------------- #
def preprocess(data):
    data = np.array(data).reshape(1, -1)
    return scaler.transform(data)

# ---------------- HYBRID ---------------- #
def hybrid_predict(X):
    p_rf = rf.predict_proba(X)[0][1]
    p_xgb = xgb.predict_proba(X)[0][1]
    return 0.5 * p_rf + 0.5 * p_xgb

# ---------------- PREDICT ---------------- #
if st.button("Predict"):

    data = [age, bmi, glucose, bp]
    X = preprocess(data)

    lr_prob = lr.predict_proba(X)[0][1]
    hyb_prob = hybrid_predict(X)

    # ---------------- SELECTED MODEL OUTPUT ---------------- #
    if model_type == "Classical Model":
        prob = lr_prob
        model_name = "Logistic Regression (Classical)"
    else:
        prob = hyb_prob
        model_name = "Hybrid Model (RF + XGBoost)"

    result = "Diabetic" if prob > 0.5 else "Non-Diabetic"

    # ---------------- OUTPUT ---------------- #
    st.subheader("Result")
    st.success(result)

    st.write(f"Model Used: {model_name}")
    st.write(f"Risk Score: {round(prob*100,2)}%")
    st.progress(int(prob*100))

    # ---------------- COMPARISON ---------------- #
    st.write("### Model Comparison")
    st.write(f"Classical: {round(lr_prob*100,2)}%")
    st.write(f"Hybrid: {round(hyb_prob*100,2)}%")

    # ---------------- EXPLANATION ---------------- #
    st.subheader("Explanation")

    reasons = []

    if glucose > 140:
        reasons.append("High glucose level")

    if bmi > 25:
        reasons.append("Overweight (high BMI)")

    if systolic > 130 or diastolic > 85:
        reasons.append("High blood pressure")

    if age > 45:
        reasons.append("Age-related risk")

    if len(reasons) == 0:
        reasons.append("All parameters are within normal range")

    st.write("### Key Factors:")
    for r in reasons:
        st.write(f"- {r}")