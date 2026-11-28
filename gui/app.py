"""Retinal Visual Acuity Prediction System  -  run with:  streamlit run gui/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from gui import components as ui
from src.config import AGE_COL, BIOMARKERS, CATEGORICAL, RAW_FEATURES, TARGET, TEST_CSV, TIME_COL
from src.predict import load_metadata, load_model, predict_record

st.set_page_config(page_title="Retinal Visual Acuity Prediction System", page_icon="🩺",
                   layout="wide")
ui.inject_css()

FRIENDLY = {
    TIME_COL: "Days since baseline (first injection)",
    "Eye": "Eye examined", "FirstTreatedEye": "First treated eye", "Gender": "Gender",
    "grouped_ethnicity": "Ethnic group", AGE_COL: "Age group",
    "Neurosensory": "Neurosensory retina (voxels)", "RPE": "Retinal pigment epithelium - RPE (voxels)",
    "IRF": "Intraretinal fluid - IRF (voxels)", "SRF": "Subretinal fluid - SRF (voxels)",
    "SHRM": "Subretinal hyperreflective material - SHRM (voxels)",
    "Drusenoid_PED": "Drusenoid PED (voxels)", "Serous_PED": "Serous PED (voxels)",
    "Fibrovascular_PED": "Fibrovascular PED (voxels)",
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
except Exception as exc:  # model missing -> clear message
    st.error(f"Could not load the trained model: {exc}\n\nRun `python train.py` first.")
    st.stop()
schema = meta["input_schema"]
examples = get_examples()


def load_example(i: int):
    row = examples.iloc[i]
    for f in RAW_FEATURES:
        v = row[f]
        if schema[f]["type"] == "numeric":
            st.session_state[f"in_{f}"] = float(v) if pd.notna(v) else schema[f]["median"]
        else:
            st.session_state[f"in_{f}"] = v if pd.notna(v) else schema[f]["default"]
    st.session_state["example_truth"] = row[TARGET]


def reset_inputs():
    for f in RAW_FEATURES:
        st.session_state.pop(f"in_{f}", None)
    st.session_state.pop("example_truth", None)


ui.header("Retinal Visual Acuity Prediction System",
          "Predict the Visual Acuity (VA) group of an eye receiving anti-VEGF treatment for "
          "neovascular AMD from OCT retinal biomarkers and patient information")

with st.sidebar:
    st.markdown("### Model information")
    st.markdown(f"**Selected model:** {meta['model_name']}")
    tm = meta["test_metrics"]
    st.markdown("**Held-out test performance**")
    st.metric("Macro F1-score", f"{tm['f1_macro']:.3f}")
    st.metric("Balanced accuracy", f"{tm['balanced_accuracy']:.3f}")
    st.metric("Accuracy", f"{tm['accuracy']:.3f}")
    st.metric("ROC-AUC (OvR, macro)", f"{tm['roc_auc_ovr_macro']:.3f}")
    st.caption(f"Test set: {meta['n_test_rows']:,} visits from eyes never seen in training.")
    if examples is not None:
        st.markdown("---")
        st.markdown("**Try a real example from the test set**")
        idx = st.selectbox("Example record", range(len(examples)),
                           format_func=lambda i: f"Example {i+1}")
        st.button("Load example", on_click=load_example, args=(idx,))
    st.button("Clear form", on_click=reset_inputs)


def render_field(f: str):
    spec = schema[f]
    key = f"in_{f}"
    label = FRIENDLY.get(f, f)
    if spec["type"] == "categorical":
        opts = spec["allowed"]
        default = opts.index(spec["default"])
        return st.selectbox(label, opts, index=default, key=key)
    if spec.get("integer"):
        return st.number_input(label, value=int(spec["median"]), step=1, key=key,
                               help=f"Typical range {spec['q05']:.0f} to {spec['q95']:.0f} days; "
                                    f"negative = before baseline.")
    return st.number_input(label, min_value=0.0, value=float(round(spec["median"], 1)),
                           step=1000.0, format="%.1f", key=key,
                           help=f"Voxel count. Typical range {spec['q05']:,.0f} to {spec['q95']:,.0f} "
                                f"(max in training data: {spec['max']:,.0f}).")


values = {}
ui.section("A. Patient Information")
cols = st.columns(3)
for i, f in enumerate(PATIENT_FIELDS):
    with cols[i % 3]:
        values[f] = render_field(f)

ui.section("B. Retinal Biomarkers (OCT segmentation volumes)")
st.caption("Number of OCT voxels segmented as each retinal feature (as in the original dataset).")
cols = st.columns(2)
for i, f in enumerate(BIOMARKERS):
    with cols[i % 2]:
        values[f] = render_field(f)

ui.section("C. Prediction")
if st.button("Predict Visual Acuity Group"):
    try:
        res = predict_record(values, model=model, metadata=meta)
        st.session_state["result"] = res
        st.session_state["error"] = None
    except ValueError as e:
        st.session_state["result"] = None
        st.session_state["error"] = str(e)

if st.session_state.get("error"):
    st.error("Please correct the following input problems:\n\n" +
             "\n".join(f"- {m}" for m in st.session_state["error"].split("\n")))
res = st.session_state.get("result")
if res:
    left, right = st.columns([1, 1])
    with left:
        ui.result_card(res["predicted_class"], res["confidence"])
        truth = st.session_state.get("example_truth")
        if truth:
            st.caption(f"Recorded VA group for the loaded example (ground truth): **{truth}**")
    with right:
        st.markdown("**Class probabilities**")
        ui.probability_bars(res["probabilities"], res["predicted_class"])

    ui.section("D. Additional Information")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Selected model:** {meta['model_name']}  \n"
                    f"**Target:** `{TARGET}` (ordered: {' < '.join(meta['classes'])})")
        st.markdown(f"**Interpretation:** {ui.EXPLANATIONS[res['predicted_class']]}")
    with c2:
        vm = meta["validation_metrics"]
        st.markdown("**Evaluation summary (held-out test set)**")
        st.table(pd.DataFrame({"Metric": ["Accuracy", "Balanced accuracy", "Macro F1", "Weighted F1",
                                          "ROC-AUC (OvR macro)"],
                               "Value": [f"{tm['accuracy']:.3f}", f"{tm['balanced_accuracy']:.3f}",
                                         f"{tm['f1_macro']:.3f}", f"{tm['f1_weighted']:.3f}",
                                         f"{tm['roc_auc_ovr_macro']:.3f}"]}).set_index("Metric"))
    if res["confidence"] < 0.5:
        st.info("The model is not very confident for this record - the class probabilities are "
                "spread across several groups.")
ui.disclaimer()
