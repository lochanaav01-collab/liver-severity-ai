import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("liver_minimal_model.pkl")
scaler = joblib.load("scaler_minimal.pkl")

st.set_page_config(page_title="AI Liver Severity Screener", layout="centered")

st.title("AI-Assisted Early Screening Tool for Fatty Liver Disease")
st.markdown("Minimal Biomarker Model Using AST and ALT")

st.markdown("---")

st.subheader("Enter Liver Enzyme Values")

ast = st.number_input("AST (SGOT)", min_value=0.0, max_value=500.0, value=30.0)
alt = st.number_input("ALT (SGPT)", min_value=0.0, max_value=500.0, value=35.0)

if st.button("Predict Severity"):

    input_data = np.array([[ast, alt]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    confidence = np.max(probabilities) * 100

    st.markdown("---")
    st.subheader("Prediction Result")

    stages = {
        0: "Stage 0 – No Steatosis",
        1: "Stage 1 – Mild Steatosis",
        2: "Stage 2 – Moderate Steatosis",
        3: "Stage 3 – Severe Steatosis"
    }

    recommendations = {
        0: "Low risk. Maintain healthy diet and regular exercise.",
        1: "Early fatty changes detected. Lifestyle modification advised.",
        2: "Moderate risk. Clinical evaluation recommended.",
        3: "High risk of advanced liver disease. Specialist consultation required."
    }

    st.success(f"Predicted Severity: {stages[prediction]}")
    st.write(f"Model Confidence: {confidence:.2f}%")

    st.markdown("### Clinical Interpretation")
    st.info(recommendations[prediction])

    st.markdown("---")
    st.caption("⚠️ This AI tool is intended for screening purposes only and is not a substitute for medical diagnosis.")
