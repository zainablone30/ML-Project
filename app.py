"""Streamlit GUI — connects to the saved CatBoost model for real predictions."""
import json
import math
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (BEST_MODEL_PATH, METADATA_PATH, CLASS_ORDER, BIOMARKERS,
                        RAW_FEATURES, TARGET)
from src.predict import (load_model, load_metadata, prepare_longitudinal_features,
                         CATBOOST_FEATURES, validate_input, input_warnings, _check_record)

CLASS_LABELS = {
    "0-35": "Severely reduced (0–35 ETDRS letters)",
    "36-52": "Moderately reduced (36–52 ETDRS letters)",
    "53-69": "Mildly reduced (53–69 ETDRS letters)",
    "ge70": "Good vision (≥70 ETDRS letters)",
}
SNELLEN = {"0-35": "≈ 6/60 or worse", "36-52": "≈ 6/60 – 6/30",
           "53-69": "≈ 6/24 – 6/15", "ge70": "≈ 6/12 or better"}

st.set_page_config(page_title="Retinal VA Prediction", page_icon="👁", layout="wide")

@st.cache_resource
def get_model():
    return load_model()

@st.cache_resource
def get_metadata():
    return load_metadata()

meta = get_metadata()
model = get_model()
schema = meta["input_schema"]

st.markdown("## 👁 Retinal Visual Acuity Prediction System")
st.caption(f"Model: **{meta['model_name']}** · Classes: {', '.join(CLASS_ORDER)}")

tab_predict, tab_batch, tab_perf, tab_about = st.tabs(
    ["Single Prediction", "Batch Prediction", "Model Performance", "About"])

# ── Single prediction ──────────────────────────────────────────────────────
with tab_predict:
    col_form, col_result = st.columns([1.4, 1], gap="large")

    with col_form:
        st.subheader("Patient & Visit Information")
        c1, c2, c3 = st.columns(3)
        days = c1.number_input("Days since first injection", value=305,
                               min_value=-3290, max_value=7100, step=1)
        eye = c2.selectbox("Examined eye", ["Left", "Right"])
        first_eye = c3.selectbox("First treated eye", schema["FirstTreatedEye"]["allowed"])

        c4, c5, c6 = st.columns(3)
        gender = c4.selectbox("Gender", schema["Gender"]["allowed"])
        ethnicity = c5.selectbox("Ethnic group", schema["grouped_ethnicity"]["allowed"])
        age_group = c6.selectbox("Age group", schema["grouped_age"]["allowed"])

        st.subheader("OCT Retinal Biomarkers (voxel volumes)")
        b1, b2 = st.columns(2)
        neuro = b1.number_input("Neurosensory retina", value=6200000.0, min_value=0.0,
                                max_value=33438994.0, format="%.0f")
        rpe = b2.number_input("RPE", value=540000.0, min_value=0.0,
                              max_value=2024099.0, format="%.0f")

        b3, b4, b5 = st.columns(3)
        irf = b3.number_input("Intraretinal fluid (IRF)", value=100.0, min_value=0.0,
                              max_value=24837124.0, format="%.0f")
        srf = b4.number_input("Subretinal fluid (SRF)", value=400.0, min_value=0.0,
                              max_value=17149082.0, format="%.0f")
        shrm = b5.number_input("SHRM", value=2800.0, min_value=0.0,
                               max_value=10146135.0, format="%.0f")

        b6, b7, b8 = st.columns(3)
        drusenoid = b6.number_input("Drusenoid PED", value=23000.0, min_value=0.0,
                                    max_value=3077215.0, format="%.0f")
        serous = b7.number_input("Serous PED", value=0.0, min_value=0.0,
                                 max_value=2737818.0, format="%.0f")
        fibro = b8.number_input("Fibrovascular PED", value=52000.0, min_value=0.0,
                                max_value=27852477.0, format="%.0f")

        predict_clicked = st.button("**Predict Visual Acuity Group**", type="primary",
                                    use_container_width=True)

    with col_result:
        st.subheader("Prediction Result")

        if predict_clicked:
            record = {
                "DaysSinceBaseline": int(days), "Eye": eye,
                "FirstTreatedEye": first_eye, "Gender": gender,
                "grouped_ethnicity": ethnicity, "grouped_age": age_group,
                "Neurosensory": neuro, "RPE": rpe, "IRF": irf, "SRF": srf,
                "SHRM": shrm, "Drusenoid_PED": drusenoid, "Serous_PED": serous,
                "Fibrovascular_PED": fibro,
            }

            row, errors = _check_record(record, schema)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                X = validate_input(record, schema)
                X = prepare_longitudinal_features(X)
                X_pred = X[CATBOOST_FEATURES].fillna(0)
                proba = model.predict_proba(X_pred)[0]
                idx = int(np.argmax(proba))
                predicted_class = CLASS_ORDER[idx]
                confidence = float(proba[idx])

                st.success(f"**Predicted group: {CLASS_LABELS[predicted_class]}**")
                st.metric("Confidence", f"{confidence:.1%}")
                st.caption(SNELLEN[predicted_class])

                st.markdown("#### Class Probabilities")
                for i, c in enumerate(CLASS_ORDER):
                    p = float(proba[i])
                    label = CLASS_LABELS[c]
                    marker = " ◀" if i == idx else ""
                    st.progress(p, text=f"{label}: **{p:.1%}**{marker}")

                warnings = input_warnings(record, schema)
                if warnings:
                    st.warning("**Unusual values:**\n" + "\n".join(f"- {w}" for w in warnings))

                if confidence < 0.4:
                    st.info("Low confidence — the second most likely group is close.")

                st.download_button("Download result (JSON)",
                    data=json.dumps({
                        "predicted_class": predicted_class,
                        "confidence": confidence,
                        "probabilities": {c: float(proba[i]) for i, c in enumerate(CLASS_ORDER)},
                        "input": record,
                    }, indent=2),
                    file_name="prediction_result.json", mime="application/json")
        else:
            st.info("Enter patient details on the left and click **Predict** to see results.")

# ── Batch prediction ───────────────────────────────────────────────────────
with tab_batch:
    st.subheader("Batch Prediction from CSV")
    st.caption("Upload a CSV with the required columns to predict for many visits at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write(f"**{len(df)} rows loaded**, columns: {list(df.columns)}")
        missing_cols = [c for c in RAW_FEATURES if c not in df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            if st.button("Run batch prediction", type="primary"):
                results = []
                progress = st.progress(0, text="Predicting...")
                for i, rec in enumerate(df[RAW_FEATURES].to_dict("records")):
                    row, errors = _check_record(rec, schema)
                    if errors:
                        results.append({"row": i, "predicted": None, "confidence": None,
                                        "error": "; ".join(errors)})
                    else:
                        X = pd.DataFrame([row], columns=RAW_FEATURES)
                        X = prepare_longitudinal_features(X)
                        X_pred = X[CATBOOST_FEATURES].fillna(0)
                        proba = model.predict_proba(X_pred)[0]
                        idx = int(np.argmax(proba))
                        results.append({"row": i, "predicted": CLASS_ORDER[idx],
                                        "confidence": float(proba[idx]), "error": ""})
                    progress.progress((i + 1) / len(df))
                progress.empty()

                res_df = pd.DataFrame(results)
                valid = res_df["error"] == ""
                c1, c2, c3 = st.columns(3)
                c1.metric("Total rows", len(res_df))
                c2.metric("Predicted", int(valid.sum()))
                c3.metric("Invalid", int((~valid).sum()))
                st.dataframe(res_df, use_container_width=True)
                st.download_button("Download predictions (CSV)",
                    data=res_df.to_csv(index=False),
                    file_name="batch_predictions.csv", mime="text/csv")

# ── Model performance ──────────────────────────────────────────────────────
with tab_perf:
    st.subheader("Model Performance")
    test_metrics = meta.get("test_metrics", {})
    if test_metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{test_metrics.get('accuracy', 0):.3f}")
        c2.metric("Balanced Accuracy", f"{test_metrics.get('balanced_accuracy', 0):.3f}")
        c3.metric("Macro F1", f"{test_metrics.get('f1_macro', 0):.3f}")
        c4.metric("Quadratic Kappa", f"{test_metrics.get('quadratic_kappa', 0):.3f}")

    comparison_path = "results/model_comparison.csv"
    try:
        comp = pd.read_csv(comparison_path, index_col=0)
        st.markdown("#### Model Comparison (validation set)")
        display_cols = [c for c in ["accuracy", "balanced_accuracy", "f1_macro",
                                    "quadratic_kappa", "ordinal_mae"] if c in comp.columns]
        st.dataframe(comp[display_cols].style.format("{:.4f}").highlight_max(axis=0),
                     use_container_width=True)
    except FileNotFoundError:
        st.info("Run train.py first to generate model comparison data.")

    img_col1, img_col2 = st.columns(2)
    try:
        img_col1.image("visualizations/confusion_matrix_test.png",
                       caption="Confusion Matrix (test set)")
    except FileNotFoundError:
        pass
    try:
        img_col2.image("visualizations/roc_curves.png", caption="ROC Curves")
    except FileNotFoundError:
        pass
    try:
        st.image("visualizations/feature_importance.png", caption="Feature Importance")
    except FileNotFoundError:
        pass

# ── About ──────────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("About This System")
    st.markdown("""
**Purpose:** This academic prototype estimates a visual acuity group for an eye treated
for neovascular age-related macular degeneration, using OCT biomarkers and patient
information.

**Visual Acuity Groups:**

| ETDRS Letters | Group | Approx. Snellen |
|---|---|---|
| 0–35 | Severely reduced | 6/60 or worse |
| 36–52 | Moderately reduced | 6/60 to 6/30 |
| 53–69 | Mildly reduced | 6/24 to 6/15 |
| ≥70 | Good | 6/12 or better |

**Limitations:**
- Accuracy is ~62% on held-out test visits
- Data comes from a single hospital
- Model probabilities are not calibrated
- Academic prototype
""")
