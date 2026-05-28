import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# -----------------------------
# Load model and preprocessing files
# -----------------------------
@st.cache_resource
def load_files():
    model = tf.keras.models.load_model("teen_mental_health_model.keras")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, feature_columns

model, scaler, feature_columns = load_files()

# -----------------------------
# Page settings
# -----------------------------
st.set_page_config(
    page_title="Teen Mental Health Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Teen Mental Health Prediction System")
st.write(
    "This app uses a trained Keras Neural Network model to predict depression risk "
    "based on social media usage, sleep, lifestyle, and mental health indicators."
)

st.warning(
    "Disclaimer: This tool is for educational purposes only and is not a medical diagnosis."
)

# -----------------------------
# User inputs
# -----------------------------
st.subheader("Enter Teen Information")

age = st.number_input("Age", min_value=10, max_value=25, value=16)

gender = st.selectbox(
    "Gender",
    ["male", "female", "both"]
)

daily_social_media_hours = st.number_input(
    "Daily Social Media Hours",
    min_value=0.0,
    max_value=24.0,
    value=4.0,
    step=0.5
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=24.0,
    value=7.0,
    step=0.5
)

screen_time_before_sleep = st.number_input(
    "Screen Time Before Sleep",
    min_value=0.0,
    max_value=12.0,
    value=2.0,
    step=0.5
)

academic_performance = st.slider(
    "Academic Performance",
    min_value=0,
    max_value=100,
    value=75
)

physical_activity = st.number_input(
    "Physical Activity Hours",
    min_value=0.0,
    max_value=12.0,
    value=1.0,
    step=0.5
)

stress_level = st.slider(
    "Stress Level",
    min_value=1,
    max_value=10,
    value=5
)

anxiety_level = st.slider(
    "Anxiety Level",
    min_value=1,
    max_value=10,
    value=5
)

addiction_level = st.slider(
    "Addiction Level",
    min_value=1,
    max_value=10,
    value=5
)

platform_usage = st.selectbox(
    "Platform Usage",
    ["instagram", "tiktok", "both"]
)

social_interaction_level = st.selectbox(
    "Social Interaction Level",
    ["low", "medium", "high"]
)

# -----------------------------
# Prediction function
# -----------------------------
def preprocess_input():
    input_data = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "daily_social_media_hours": daily_social_media_hours,
        "sleep_hours": sleep_hours,
        "screen_time_before_sleep": screen_time_before_sleep,
        "academic_performance": academic_performance,
        "physical_activity": physical_activity,
        "stress_level": stress_level,
        "anxiety_level": anxiety_level,
        "addiction_level": addiction_level,
        "platform_usage": platform_usage,
        "social_interaction_level": social_interaction_level
    }])

    # Clean text values
    for col in input_data.select_dtypes(include="object").columns:
        input_data[col] = input_data[col].astype(str).str.strip().str.lower()

    # Encode gender same as training
    input_data["gender"] = input_data["gender"].map({
        "male": 0,
        "female": 1,
        "both": 2,
        "other": 2,
        "prefer not to say": 2
    }).fillna(2)

    # One-hot encoding
    input_encoded = pd.get_dummies(input_data, drop_first=True)

    # Match training columns exactly
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Scale input
    input_scaled = scaler.transform(input_encoded).astype(np.float32)

    return input_scaled

# -----------------------------
# Prediction button
# -----------------------------
if st.button("Predict Depression Risk"):
    input_scaled = preprocess_input()

    probability = model.predict(input_scaled)[0][0]
    prediction = int(probability >= 0.5)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("High Depression Risk")
    else:
        st.success("Low Depression Risk")

    st.write(f"Predicted Probability: **{probability:.4f}**")

    st.progress(float(probability))

    st.info(
        "Class 0 = Low Depression Risk\n\n"
        "Class 1 = High Depression Risk"
    )