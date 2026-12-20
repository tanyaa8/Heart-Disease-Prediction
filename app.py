import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Risk Screener", page_icon="❤️", layout="centered")


@st.cache_resource
def load_artifacts():
    import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE_DIR, "models", "heart_model.joblib")
)

config = joblib.load(
    os.path.join(BASE_DIR, "models", "model_config.joblib")
)
    return model, config["columns"], config["threshold"]


model, COLUMNS, THRESHOLD = load_artifacts()

st.title("❤️ Heart Disease Risk Screener")
st.caption(
    "Machine learning demo trained on the UCI Heart Disease dataset "
    "(920 patients, 4 hospitals). **Educational project, not medical advice.**"
)

st.subheader("Patient details")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=20, max_value=90, value=54)
    sex = st.selectbox("Sex", ["Male", "Female"])
    cp = st.selectbox(
        "Chest pain type",
        ["asymptomatic", "non-anginal", "atypical angina", "typical angina"],
    )
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = st.number_input("Serum cholesterol (mg/dl)", 100, 600, 220)
    fbs = st.checkbox("Fasting blood sugar above 120 mg/dl")

with col2:
    restecg = st.selectbox("Resting ECG result", ["normal", "st-t abnormality", "lv hypertrophy"])
    thalch = st.number_input("Maximum heart rate achieved (bpm)", 60, 220, 140)
    exang = st.checkbox("Exercise-induced angina")
    oldpeak = st.number_input("ST depression (oldpeak)", -3.0, 7.0, 0.5, step=0.1)
    slope = st.selectbox("ST slope", ["upsloping", "flat", "downsloping", "unknown"])
    thal = st.selectbox("Thalassemia test", ["normal", "fixed defect", "reversable defect", "unknown"])

if st.button("Calculate risk", type="primary"):
    row = pd.DataFrame(
        [{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": int(fbs), "restecg": restecg, "thalch": thalch, "exang": int(exang),
            "oldpeak": oldpeak, "slope": slope, "thal": thal,
        }]
    )[COLUMNS]

    prob = float(model.predict_proba(row)[0, 1])
    st.subheader("Result")
    st.metric("Model-estimated probability of heart disease", f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= THRESHOLD:
        st.warning(
            f"**Flagged for follow-up.** The estimated probability is above the screening "
            f"threshold ({THRESHOLD:.0%}). A real patient with this profile should be "
            f"reviewed by a clinician."
        )
    else:
        st.success(
            f"**Not flagged.** The estimated probability is below the screening threshold "
            f"({THRESHOLD:.0%}). This does not rule out heart disease."
        )

with st.expander("How the model works and its limits"):
    st.markdown(
        f"""
- **Model:** Random Forest inside a scikit-learn Pipeline (imputation, scaling and encoding learned from training data only).
- **Held-out test performance:** ROC-AUC about 0.92. At the default 0.5 threshold recall is 88%.
- **Screening threshold ({THRESHOLD:.2f}):** chosen from cross-validation on the training set so that recall stays at or above 95%. On the test set this caught 98% of patients with disease, at the cost of more false alarms (precision about 74%).
- **Limits:** trained on 920 patients, mostly men (79%). On two hospitals the model had never seen, ROC-AUC dropped to about 0.74, so it does not generalize reliably to new populations.
- **Not a medical device.** Do not use it to make health decisions.
"""
    )
