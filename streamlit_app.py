
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "customer_churn_classifier.pkl"
    return joblib.load(path)

model = load_model()
features = list(model.feature_names_in_)

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely to leave "
    "the company using Machine Learning."
)

st.sidebar.header("About Project")
st.sidebar.write("Algorithm: XGBoost Classifier")
st.sidebar.write("Category: Machine Learning")
st.sidebar.write("Type: Binary Classification")

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age", min_value=18, max_value=100, value=30
    )

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    cities = [
        f.replace("Location_", "", 1)
        for f in features
        if f.startswith("Location_")
    ]

    location = st.selectbox(
        "Location", sorted(set(["Chicago"] + cities))
    )

with col2:
    subscription = st.number_input(
        "Subscription Length (Months)",
        min_value=1, value=12
    )

    monthly_bill = st.number_input(
        "Monthly Bill ($)",
        min_value=0.0, value=50.0
    )

    usage = st.number_input(
        "Total Usage (GB)",
        min_value=0.0, value=100.0
    )

if st.button("Predict Customer Churn", type="primary",
             use_container_width=True):

    data = {feature: 0 for feature in features}

    data["Age"] = age
    data["Subscription_Length_Months"] = subscription
    data["Monthly_Bill"] = monthly_bill
    data["Total_Usage_GB"] = usage
    data["Gender_Male"] = int(gender == "Male")

    location_feature = "Location_" + location

    if location_feature in data:
        data[location_feature] = 1

    input_data = pd.DataFrame([data], columns=features)

    try:
        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0]
        churn_probability = probability[
            list(model.classes_).index(1)
        ]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Customer is likely to churn.")
        else:
            st.success("✅ Customer is likely to stay.")

        st.metric(
            "Estimated Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        st.progress(float(churn_probability))

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("Customer Churn Prediction | AI/ML Project")
