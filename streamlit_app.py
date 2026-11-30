import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely "
    "to leave the company using Machine Learning."
)

model_path = Path(__file__).parent / "customer_churn_classifier.pkl"

try:
    model = joblib.load(model_path)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.success("Machine Learning model loaded successfully!")

st.sidebar.title("Project Information")
st.sidebar.write("Customer Churn Prediction")
st.sidebar.write("Machine Learning Project")

features = getattr(model, "feature_names_in_", None)

st.subheader("Model Information")
st.write("Algorithm:", type(model).__name__)

if features is not None:
    st.subheader("Required Input Features")
    st.write(list(features))
else:
    st.info(
        "Number of input features: "
        + str(getattr(model, "n_features_in_", "Unknown"))
    )

st.divider()
st.caption("Customer Churn Prediction | AI/ML Project")
