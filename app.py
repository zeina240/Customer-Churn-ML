from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


# Project structure:
# Customer-Churn-ML/
# ├── app/app.py
# └── models/
#     ├── final_model.pkl
#     ├── preprocessor.pkl
#     └── best_threshold.json  (optional)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.pkl"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "best_threshold.json"

FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Age",
]

# Values/ranges are based on the dataset's describe() output.
NUMERIC_INPUTS = {
    "Call  Failure": {"label": "Call Failure", "min": 0, "max": 36, "default": 6, "step": 1},
    "Subscription  Length": {"label": "Subscription Length", "min": 3, "max": 47, "default": 35, "step": 1},
    "Charge  Amount": {"label": "Charge Amount", "min": 0, "max": 10, "default": 1, "step": 1},
    "Seconds of Use": {"label": "Seconds of Use", "min": 0, "max": 17090, "default": 2990, "step": 10},
    "Frequency of use": {"label": "Frequency of Use", "min": 0, "max": 255, "default": 54, "step": 1},
    "Frequency of SMS": {"label": "Frequency of SMS", "min": 0, "max": 522, "default": 21, "step": 1},
    "Distinct Called Numbers": {"label": "Distinct Called Numbers", "min": 0, "max": 97, "default": 21, "step": 1},
    "Age": {"label": "Age", "min": 15, "max": 55, "default": 30, "step": 1},
}


def load_artifact(path: Path) -> Any:
    """Load a joblib/pickle artifact and show a useful error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required file was not found: {path}")
    try:
        return joblib.load(path)
    except Exception:
        with path.open("rb") as file:
            return pickle.load(file)


def read_threshold(default: float = 0.3938) -> float:
    """Read the tuned threshold when the JSON file is available."""
    if not THRESHOLD_PATH.exists():
        return default

    try:
        with THRESHOLD_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, (int, float)):
            value = float(data)
        elif isinstance(data, dict):
            value = None
            for key in ("best_threshold", "threshold", "optimal_threshold", "selected_threshold"):
                if key in data:
                    value = float(data[key])
                    break
            if value is None:
                return default
        else:
            return default

        return value if 0 < value < 1 else default
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return default


@st.cache_resource
def load_model_and_preprocessor():
    model = load_artifact(MODEL_PATH)
    preprocessor = load_artifact(PREPROCESSOR_PATH)
    return model, preprocessor


def make_prediction(input_data: pd.DataFrame, model: Any, preprocessor: Any, threshold: float):
    transformed_data = preprocessor.transform(input_data)

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "The saved model does not support predict_proba(). "
            "Please check that final_model.pkl is the trained RandomForestClassifier."
        )

    probabilities = model.predict_proba(transformed_data)[0]
    classes = list(getattr(model, "classes_", [0, 1]))

    try:
        churn_index = classes.index(1)
    except ValueError:
        # The training target is expected to be encoded as 0 = No Churn, 1 = Churn.
        raise ValueError(f"Could not find churn class '1' in model classes: {classes}")

    churn_probability = float(probabilities[churn_index])
    prediction = int(churn_probability >= threshold)
    return prediction, churn_probability


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

st.title("Customer Churn Prediction")
st.subheader("Intelligent Customer Retention System")
st.write(
    "Enter the customer's usage and account details to estimate the probability "
    "that the customer will leave the telecom service."
)

try:
    model, preprocessor = load_model_and_preprocessor()
except Exception as error:
    st.error("The model files could not be loaded.")
    st.code(str(error))
    st.info(
        "Make sure final_model.pkl and preprocessor.pkl are inside the project's "
        "'models' folder, then run this app from the project."
    )
    st.stop()

threshold = read_threshold()

with st.sidebar:
    st.header("Model Information")
    st.metric("Decision threshold", f"{threshold:.4f}")
    st.caption("The app uses the saved tuned threshold when available.")
    st.caption("Target encoding: 0 = No Churn, 1 = Churn.")

st.header("Customer Details")

with st.form("customer_details"):
    left, middle, right = st.columns(3)

    with left:
        st.subheader("Account")
        subscription_length = st.slider(
            "Subscription Length (months)", 3, 47, 35, 1
        )
        tariff_plan = st.selectbox("Tariff Plan", [1, 2], format_func=lambda x: f"Plan {x}")
        age = st.slider("Age", 15, 55, 30, 1)
        complains = st.selectbox(
            "Has the customer complained?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with middle:
        st.subheader("Calls and Usage")
        call_failure = st.slider("Call Failure", 0, 36, 6, 1)
        seconds_of_use = st.slider("Seconds of Use", 0, 17090, 2990, 10)
        frequency_of_use = st.slider("Frequency of Use", 0, 255, 54, 1)
        distinct_called_numbers = st.slider(
            "Distinct Called Numbers", 0, 97, 21, 1
        )

    with right:
        st.subheader("Charges and SMS")
        charge_amount = st.slider("Charge Amount", 0, 10, 1, 1)
        frequency_of_sms = st.slider("Frequency of SMS", 0, 522, 21, 1)
        age_group = st.selectbox("Age Group", [1, 2, 3, 4, 5])

    submitted = st.form_submit_button(
        "Predict Churn",
        type="primary",
        use_container_width=True,
    )

if submitted:
    customer = pd.DataFrame(
        [[
            call_failure,
            complains,
            subscription_length,
            charge_amount,
            seconds_of_use,
            frequency_of_use,
            frequency_of_sms,
            distinct_called_numbers,
            age_group,
            tariff_plan,
            age,
        ]],
        columns=FEATURES,
    )

    try:
        prediction, churn_probability = make_prediction(
            customer, model, preprocessor, threshold
        )
        retention_probability = 1.0 - churn_probability

        st.divider()
        st.header("Prediction Result")

        result_col, probability_col = st.columns([1, 2])

        with result_col:
            if prediction == 1:
                st.error("High Churn Risk")
                st.write("The model predicts that this customer is likely to churn.")
            else:
                st.success("Low Churn Risk")
                st.write("The model predicts that this customer is likely to stay.")

        with probability_col:
            st.metric("Churn Probability", f"{churn_probability:.1%}")
            st.progress(min(max(churn_probability, 0.0), 1.0))
            st.caption(f"Estimated retention probability: {retention_probability:.1%}")

        st.subheader("Customer Retention Insight")
        if prediction == 1:
            st.warning(
                "Consider contacting this customer, reviewing recent complaints, "
                "and offering a suitable retention plan."
            )
        else:
            st.info(
                "The customer is currently classified as lower risk. Continue "
                "monitoring usage and maintaining service quality."
            )

    except Exception as error:
        st.error("Prediction could not be completed.")
        st.exception(error)
else:
    st.info("Fill in the customer details, then click **Predict Churn**.")
