from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent

# Prefer the leak-free, matched pipeline + metadata produced by src/run_experiments.py.
# Fall back cleanly to legacy flat artifacts if the new pipeline has not been generated yet.
PIPELINE_PATH = PROJECT_ROOT / "models" / "final_model_pipeline.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "final_model_metadata.json"

LEGACY_MODEL_CANDIDATES = [
    PROJECT_ROOT / "models" / "final_model.pkl",
    PROJECT_ROOT / "final_model.pkl",
]
LEGACY_PREPROCESSOR_CANDIDATES = [
    PROJECT_ROOT / "models" / "preprocessor.pkl",
    PROJECT_ROOT / "preprocessor.pkl",
]
LEGACY_THRESHOLD_CANDIDATES = [
    PROJECT_ROOT / "models" / "best_threshold.json",
    PROJECT_ROOT / "best_threshold.json",
]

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

# Exact 1-to-1 mapping observed in the Iranian Churn dataset (UCI ID 563)
AGE_GROUP_TO_AGE = {
    1: 15,
    2: 25,
    3: 30,
    4: 45,
    5: 55,
}


def _first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def load_artifact(path: Path) -> Any:
    """Load a joblib/pickle artifact and raise a clear error if missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required file was not found: {path}")
    try:
        return joblib.load(path)
    except Exception:
        with path.open("rb") as file:
            return pickle.load(file)


@st.cache_resource
def load_inference_bundle() -> dict[str, Any]:
    """Load the matched model/pipeline and threshold metadata."""
    if PIPELINE_PATH.exists():
        pipeline = load_artifact(PIPELINE_PATH)
        metadata: dict[str, Any] = {}
        if METADATA_PATH.exists():
            with METADATA_PATH.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
        return {
            "mode": "pipeline",
            "model": pipeline,
            "preprocessor": None,
            "metadata": metadata,
            "source_path": str(PIPELINE_PATH.relative_to(PROJECT_ROOT)),
        }

    model_path = _first_existing(LEGACY_MODEL_CANDIDATES)
    prep_path = _first_existing(LEGACY_PREPROCESSOR_CANDIDATES)
    thr_path = _first_existing(LEGACY_THRESHOLD_CANDIDATES)
    if model_path is None or prep_path is None:
        raise FileNotFoundError(
            "Could not locate models/final_model_pipeline.pkl or legacy final_model.pkl + preprocessor.pkl."
        )

    metadata = {}
    if thr_path is not None:
        with thr_path.open("r", encoding="utf-8") as f:
            raw_thr = json.load(f)
        if isinstance(raw_thr, dict) and "threshold" in raw_thr:
            metadata = {
                "model_name": "Legacy Random Forest (baseline)",
                "recommended_threshold": float(raw_thr["threshold"]),
                "warning": (
                    "Legacy fallback active: best_threshold.json was originally tuned on "
                    "best_random_forest.pkl while final_model.pkl matches baseline_random_forest.pkl. "
                    "Run src/run_experiments.py to generate a matched pipeline."
                ),
            }

    return {
        "mode": "legacy",
        "model": load_artifact(model_path),
        "preprocessor": load_artifact(prep_path),
        "metadata": metadata,
        "source_path": str(model_path.relative_to(PROJECT_ROOT)),
    }


def make_prediction(
    input_data: pd.DataFrame,
    bundle: dict[str, Any],
    threshold: float,
) -> tuple[int, float]:
    """Compute binary churn decision and positive-class score."""
    model = bundle["model"]
    if bundle["mode"] == "pipeline":
        X_in = input_data[FEATURES]
    else:
        X_in = bundle["preprocessor"].transform(input_data[FEATURES])

    if not hasattr(model, "predict_proba"):
        raise AttributeError("The loaded model does not support predict_proba().")

    probabilities = model.predict_proba(X_in)[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    try:
        churn_index = classes.index(1)
    except ValueError as exc:
        raise ValueError(f"Could not find churn class '1' in model classes: {classes}") from exc

    churn_score = float(probabilities[churn_index])
    prediction = int(churn_score >= threshold)
    return prediction, churn_score


st.set_page_config(
    page_title="Customer Churn Decision Support System",
    page_icon="📊",
    layout="wide",
)

st.title("Customer Churn Decision Support System")
st.subheader("Telecom Customer Retention Risk Assessment")
st.write(
    "Enter an unseen customer's account and usage profile to flag potential churn risk "
    "under a chosen cost-sensitive decision threshold."
)

try:
    bundle = load_inference_bundle()
except Exception as error:
    st.error("The model artifacts could not be loaded.")
    st.code(str(error))
    st.info("Run `python src/run_experiments.py` from the project root to build the verified model pipeline.")
    st.stop()

meta = bundle["metadata"]
model_name = meta.get("model_name", type(bundle["model"]).__name__)

if "warning" in meta:
    st.warning(meta["warning"])

with st.sidebar:
    st.header("Decision Support Settings")
    st.caption(f"**Active Model:** {model_name}")
    st.caption(f"**Artifact:** `{bundle['source_path']}`")
    if "brier_score_oof" in meta:
        st.caption(f"**Brier Score (OOF / Test):** {meta['brier_score_oof']} / {meta['brier_score_test']}")

    # Policy selector grounded in validation cost analysis
    policy_options: dict[str, float] = {
        "Cost-Optimal 5:1 (Recommended)": float(meta.get("cost_5to1_threshold", meta.get("recommended_threshold", 0.35))),
        "Cost-Optimal 3:1": float(meta.get("cost_3to1_threshold", 0.40)),
        "Cost-Optimal 10:1 (High-value)": float(meta.get("cost_10to1_threshold", 0.25)),
        "F1-Optimal (OOF)": float(meta.get("f1_optimal_threshold", 0.45)),
        "Default (0.50)": 0.50,
    }
    selected_policy = st.selectbox("Threshold Policy", list(policy_options.keys()), index=0)
    threshold = st.slider(
        "Decision Threshold (adjust to explore trade-off)",
        min_value=0.05,
        max_value=0.95,
        value=round(policy_options[selected_policy], 2),
        step=0.01,
    )
    st.metric("Active Threshold", f"{threshold:.2f}")
    st.caption(
        "Lowering the threshold increases Recall (fewer missed churners / FN) "
        "at the cost of more retention offers to non-churners (FP)."
    )
    st.caption("Target encoding: `0 = Stayed`, `1 = Churned`.")

st.info(
    "**Important Interpretation Notice:** The score shown below is a **model risk score** "
    "(SVM with internal Platt scaling — *not* guaranteed to be a reliably calibrated real-world probability "
    "without ongoing domain recalibration). Use it to prioritize outreach alongside human judgment."
)

st.header("Customer Details (Unseen Input)")

with st.form("customer_details"):
    left, middle, right = st.columns(3)

    with left:
        st.subheader("Account")
        subscription_length = st.slider("Subscription Length (months)", 3, 47, 35, 1)
        tariff_plan = st.selectbox(
            "Tariff Plan",
            [1, 2],
            format_func=lambda x: "Plan 1 (Pay as you go)" if x == 1 else "Plan 2 (Contractual)",
        )
        age_group = st.selectbox(
            "Age Group (auto-sets coupled Age)",
            [1, 2, 3, 4, 5],
            index=2,
            format_func=lambda g: f"Group {g} (Age {AGE_GROUP_TO_AGE[g]})",
        )
        age = AGE_GROUP_TO_AGE[age_group]
        st.caption(f"Mapped dataset Age: **{age} years**")
        complains = st.selectbox(
            "Has the customer complained?",
            [0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        )

    with middle:
        st.subheader("Calls and Usage")
        call_failure = st.slider("Call Failure", 0, 36, 6, 1)
        seconds_of_use = st.slider("Seconds of Use", 0, 17090, 2990, 1)
        frequency_of_use = st.slider("Frequency of Use (calls)", 0, 255, 54, 1)
        distinct_called_numbers = st.slider("Distinct Called Numbers", 0, 97, 21, 1)

    with right:
        st.subheader("Charges and SMS")
        charge_amount = st.slider("Charge Amount Tier (0=lowest, 10=highest)", 0, 10, 1, 1)
        frequency_of_sms = st.slider("Frequency of SMS", 0, 522, 21, 1)

    submitted = st.form_submit_button(
        "Assess Churn Risk",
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
        prediction, churn_score = make_prediction(customer, bundle, threshold)

        st.divider()
        st.header("Decision Support Output")

        result_col, score_col = st.columns([1, 2])
        with result_col:
            if prediction == 1:
                st.error("Flagged: High Churn Risk")
                st.write(f"Score ({churn_score:.3f}) ≥ active threshold ({threshold:.2f}).")
            else:
                st.success("Flagged: Lower Churn Risk")
                st.write(f"Score ({churn_score:.3f}) < active threshold ({threshold:.2f}).")

        with score_col:
            st.metric("Model Churn Risk Score", f"{churn_score:.1%}")
            st.progress(min(max(churn_score, 0.0), 1.0))
            st.caption(
                "Internal Platt-scaled ranking score — do not interpret as an exact "
                "real-world churn frequency without ongoing domain calibration."
            )

        st.subheader("Recommended Operational Action")
        if prediction == 1:
            st.warning(
                "Prioritize for retention review: verify recent complaints or call failures, "
                "and evaluate whether a targeted retention offer is justified by customer value."
            )
        else:
            st.info(
                "No immediate retention offer triggered under the current threshold. "
                "Continue routine monitoring (note: false negatives remain possible)."
            )

        with st.expander("View exact input record passed to the model"):
            st.dataframe(customer, use_container_width=True)

    except Exception as error:
        st.error("Prediction could not be completed.")
        st.exception(error)
else:
    st.info("Fill in the customer details above, then click **Assess Churn Risk**.")

with st.expander("Limitations, Intended User, and Error Cost Context"):
    st.markdown(
        """
- **Intended User:** Telecom customer retention analysts deciding which subscribers to prioritize for proactive outreach.
- **Cost Asymmetry:**
  - **False Negative (FN):** Missing a true churner → lost future subscriber revenue (much higher cost).
  - **False Positive (FP):** Flagging a loyal customer → unnecessary retention offer / contact cost (lower cost).
- **Model Limitations:**
  - Scores are **not guaranteed to be calibrated true probabilities** (SVM uses internal Platt scaling, and mid-range bins show variance on the holdout set).
  - Trained on a single historical dataset (Iranian Churn Dataset, UCI ID 563, 2,850 unique records after deduplication); behavior may differ under market or tariff changes (**distribution shift**).
  - Excludes `Status` and `Customer Value` to avoid leakage/derived proxy reliance; some customers share identical input features with conflicting labels, imposing an irreducible error floor.
  - Not suitable for fully automated account actions without human review.
"""
    )
