"""Retinal Visual Acuity Prediction System - run with: streamlit run gui/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from gui import components as ui
from src.config import AGE_COL, BIOMARKERS, RAW_FEATURES, TARGET, TEST_CSV, TIME_COL
from src.predict import load_metadata, load_model, predict_record

st.set_page_config(
    page_title="Retinal Visual Acuity Prediction System",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()

FRIENDLY = {
    TIME_COL: "Days since baseline",
    "Eye": "Examined eye",
    "FirstTreatedEye": "First treated eye",
    "Gender": "Gender",
    "grouped_ethnicity": "Ethnic group",
    AGE_COL: "Age group",
    "Neurosensory": "Neurosensory retina",
    "RPE": "Retinal pigment epithelium (RPE)",
    "IRF": "Intraretinal fluid (IRF)",
    "SRF": "Subretinal fluid (SRF)",
    "SHRM": "Subretinal hyperreflective material (SHRM)",
    "Drusenoid_PED": "Drusenoid PED",
    "Serous_PED": "Serous PED",
    "Fibrovascular_PED": "Fibrovascular PED",
}
PATIENT_FIELDS = [TIME_COL, "Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity", AGE_COL]


@st.cache_resource(show_spinner="Loading trained model...")
def get_assets():
    return load_model(), load_metadata()


@st.cache_data
def get_examples():
    try:
        return pd.read_csv(TEST_CSV).sample(12, random_state=1).reset_index(drop=True)
    except Exception:
        return None


try:
    model, meta = get_assets()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}\n\nRun `python train.py` first.")
    st.stop()

schema = meta["input_schema"]
examples = get_examples()
tm = meta["test_metrics"]


def load_example(i: int):
    row = examples.iloc[i]
    for feature in RAW_FEATURES:
        value = row[feature]
        if schema[feature]["type"] == "numeric":
            st.session_state[f"in_{feature}"] = float(value) if pd.notna(value) else schema[feature]["median"]
        else:
            st.session_state[f"in_{feature}"] = value if pd.notna(value) else schema[feature]["default"]
    st.session_state["example_truth"] = row[TARGET]
    st.session_state["result"] = None
    st.session_state["error"] = None


def reset_inputs():
    for feature in RAW_FEATURES:
        st.session_state.pop(f"in_{feature}", None)
    st.session_state.pop("example_truth", None)
    st.session_state["result"] = None
    st.session_state["error"] = None


ui.header(
    "Retinal Visual Acuity Prediction System",
    "Use patient information and OCT retinal biomarkers to estimate the likely visual acuity group for an anti-VEGF treated eye.",
)

ui.metric_strip([
    ("Selected model", meta["model_name"]),
    ("Test accuracy", f"{tm['accuracy']:.1%}"),
    ("Macro F1", f"{tm['f1_macro']:.3f}"),
    ("Test records", f"{meta['n_test_rows']:,}"),
])

with st.sidebar:
    st.markdown("## Model overview")
    st.markdown(f"**{meta['model_name']}**")
    st.caption("Model trained using grouped eye-level validation to avoid repeated visits of the same eye in both sets.")

    st.markdown("### Held-out performance")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{tm['accuracy']:.1%}")
    c2.metric("Macro F1", f"{tm['f1_macro']:.3f}")
    c1.metric("Balanced accuracy", f"{tm['balanced_accuracy']:.1%}")
    c2.metric("ROC-AUC", f"{tm['roc_auc_ovr_macro']:.3f}")

    st.markdown("### Clinical example")
    if examples is not None:
        idx = st.selectbox(
            "Load a test record",
            range(len(examples)),
            format_func=lambda i: f"Example {i + 1}",
        )
        st.button("Load example", use_container_width=True, on_click=load_example, args=(idx,))
    else:
        st.caption("No test examples are available.")

    st.markdown("")
    st.button("Clear all fields", use_container_width=True, on_click=reset_inputs)


def render_field(feature: str):
    spec = schema[feature]
    key = f"in_{feature}"
    label = FRIENDLY.get(feature, feature)

    if spec["type"] == "categorical":
        options = spec["allowed"]
        default = options.index(spec["default"])
        return st.selectbox(label, options, index=default, key=key)

    if spec.get("integer"):
        return st.number_input(
            label,
            value=int(spec["median"]),
            step=1,
            key=key,
            help=f"Typical range: {spec['q05']:,.0f} to {spec['q95']:,.0f} days; negative values indicate dates before baseline.",
        )

    return st.number_input(
        label,
        min_value=0.0,
        value=float(round(spec["median"], 1)),
        step=1000.0,
        format="%.1f",
        key=key,
        help=f"VOXEL count — typical range: {spec['q05']:,.0f} to {spec['q95']:,.0f}; maximum in training: {spec['max']:,.0f}.",
    )


values = {}
ui.section("Patient information")
st.caption("Complete the demographic and treatment details below.")
with st.container(border=True):
    patient_cols = st.columns(3)
    for index, feature in enumerate(PATIENT_FIELDS):
        with patient_cols[index % 3]:
            values[feature] = render_field(feature)

ui.section("OCT retinal biomarkers")
st.caption("Enter segmented volume values in voxels. Use values from the OCT biomarker report when available.")
with st.container(border=True):
    biomarker_cols = st.columns(2)
    for index, feature in enumerate(BIOMARKERS):
        with biomarker_cols[index % 2]:
            values[feature] = render_field(feature)

ui.section("Generate prediction")
st.caption("Review the fields, then run the prediction model.")
left_action, right_action = st.columns([3, 1])
with left_action:
    predict_clicked = st.button("Predict Visual Acuity Group", use_container_width=True)
with right_action:
    clear_clicked = st.button("Clear", use_container_width=True, on_click=reset_inputs)

if predict_clicked:
    try:
        result = predict_record(values, model=model, metadata=meta)
        st.session_state["result"] = result
        st.session_state["error"] = None
    except ValueError as exc:
        st.session_state["result"] = None
        st.session_state["error"] = str(exc)

if st.session_state.get("error"):
    st.error("Please correct the following input issues:\n\n" +
             "\n".join(f"- {message}" for message in st.session_state["error"].split("\n")))

result = st.session_state.get("result")
if result:
    ui.section("Prediction result")
    result_left, result_right = st.columns([1, 1], gap="large")
    with result_left:
        ui.result_card(result["predicted_class"], result["confidence"])
        truth = st.session_state.get("example_truth")
        if truth:
            st.success(f"Recorded VA group for the loaded example: **{truth}**")
    with result_right:
        ui.probability_bars(result["probabilities"], result["predicted_class"])

    if result["confidence"] < 0.5:
        st.info("Lower confidence result: the class probabilities are distributed across more than one VA group. Review the input values and use clinical judgement.")

    ui.section("Result interpretation")
    interpret_left, interpret_right = st.columns([1, 1], gap="large")
    with interpret_left:
        st.markdown('<div class="info-card"><b>What this result means</b></div>', unsafe_allow_html=True)
        st.write(ui.EXPLANATIONS[result["predicted_class"]])
        st.caption("VA ranges are provided for educational context and are not a standalone diagnosis.")
    with interpret_right:
        st.markdown('<div class="info-card"><b>Model details</b></div>', unsafe_allow_html=True)
        st.write(f"**Selected model:** {meta['model_name']}  ")
        st.write(f"**Target:** `{TARGET}`")
        st.write("**Ordered classes:** " + " < ".join(meta["classes"]))

ui.disclaimer()
