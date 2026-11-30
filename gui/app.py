"""Retinal Visual Acuity Prediction System - run with: streamlit run gui/app.py"""
import json
import sys
from bisect import bisect_left
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from gui import components as ui
from src.config import (AGE_COL, CLASS_ORDER, RAW_FEATURES, RESULTS_DIR, TARGET, TEST_CSV,
                        TIME_COL, VIS_DIR)
from src.predict import (input_warnings, load_metadata, load_model, predict_dataframe,
                         predict_record)

st.set_page_config(page_title="Retinal Visual Acuity Prediction System", page_icon="👁️",
                   layout="wide")
ui.inject_css()

LABELS = {
    TIME_COL: "Days since first injection",
    "Eye": "Examined eye",
    "FirstTreatedEye": "First treated eye",
    "Gender": "Gender",
    "grouped_ethnicity": "Ethnic group",
    AGE_COL: "Age group",
    "Neurosensory": "Neurosensory retina",
    "RPE": "Retinal pigment epithelium",
    "IRF": "Intraretinal fluid (IRF)",
    "SRF": "Subretinal fluid (SRF)",
    "SHRM": "Hyperreflective material (SHRM)",
    "Drusenoid_PED": "Drusenoid PED",
    "Serous_PED": "Serous PED",
    "Fibrovascular_PED": "Fibrovascular PED",
}
BIOMARKER_GROUPS = [
    ("Retinal tissue", ["Neurosensory", "RPE"]),
    ("Fluid and subretinal material", ["IRF", "SRF", "SHRM"]),
    ("Pigment epithelial detachment (PED)", ["Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]),
]


@st.cache_resource(show_spinner="Loading trained model...")
def get_assets():
    return load_model(), load_metadata()


@st.cache_data
def get_examples():
    try:
        return pd.read_csv(TEST_CSV).sample(12, random_state=1).reset_index(drop=True)
    except (OSError, ValueError):
        return None


@st.cache_data
def read_results(name: str):
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


try:
    model, meta = get_assets()
except Exception as exc:  # any load failure must be shown to the user, not crash the page
    st.error(f"Could not load the trained model: {exc}\n\nRun `python train.py` first.")
    st.stop()

schema = meta["input_schema"]
examples = get_examples()
metrics = meta["test_metrics"]
state = st.session_state


# ---------------------------------------------------------------- input state
def default_value(feature: str):
    spec = schema[feature]
    if spec["type"] == "categorical":
        return spec["default"]
    return int(spec["median"]) if spec.get("integer") else float(round(spec["median"], 1))


# Defaults live in session state only (widgets get no `value=`), so loading and
# resetting never conflict with a widget's own default.
for _feature in RAW_FEATURES:
    state.setdefault(f"in_{_feature}", default_value(_feature))


def forget_result():
    state.pop("result", None)
    state.pop("error", None)


def load_example():
    row = examples.iloc[state["example_index"]]
    for feature in RAW_FEATURES:
        value = row[feature]
        if pd.isna(value):
            value = default_value(feature)
        elif schema[feature]["type"] == "numeric":
            value = int(value) if schema[feature].get("integer") else float(value)
        state[f"in_{feature}"] = value
    state["example"] = {"inputs": current_inputs(), "truth": row[TARGET]}
    forget_result()


def reset_inputs():
    for feature in RAW_FEATURES:
        state[f"in_{feature}"] = default_value(feature)
    state.pop("example", None)
    forget_result()


def current_inputs() -> dict:
    return {feature: state[f"in_{feature}"] for feature in RAW_FEATURES}


def run_prediction():
    inputs = current_inputs()
    forget_result()
    try:
        state["result"] = {"inputs": inputs,
                           "output": predict_record(inputs, model=model, metadata=meta)}
    except ValueError as exc:
        state["error"] = {"inputs": inputs, "messages": str(exc).split("\n")}


# ---------------------------------------------------------------- widgets
def choice(feature: str):
    spec = schema[feature]
    key = f"in_{feature}"
    names = {"ge80": "80+"}
    if feature == "grouped_ethnicity":
        st.selectbox(LABELS[feature], spec["allowed"], key=key)
    else:
        st.segmented_control(LABELS[feature], spec["allowed"], key=key, required=True,
                             width="stretch", format_func=lambda v: names.get(v, v))


def percentile_note(feature: str) -> str:
    points = schema[feature].get("percentiles")
    if not points:
        return ""
    value = state[f"in_{feature}"]
    if value > points[-1]:
        return "Higher than any training visit"
    below = min(bisect_left(points, value), 100)
    if below == 0:
        return "Among the lowest values in training"
    return f"Higher than about {below}% of training visits"


def biomarker(feature: str):
    spec = schema[feature]
    st.number_input(
        LABELS[feature], min_value=0.0, step=1000.0, format="%.1f", key=f"in_{feature}",
        help=f"Voxel count. 90% of training visits lie between {spec['q05']:,.0f} and "
             f"{spec['q95']:,.0f}.")
    st.caption(percentile_note(feature))


# ---------------------------------------------------------------- prediction tab
def input_column():
    if examples is not None:
        with st.container(border=True, key="card_examples"):
            ui.card_title("Try a real record", "Unseen test-set visits. Loading one fills the form.")
            pick, load = st.columns([3, 1], vertical_alignment="bottom")
            with pick:
                st.selectbox(
                    "Test record", range(len(examples)), key="example_index",
                    format_func=lambda i: f"Record {i + 1}  ·  {examples.Gender[i]}, age "
                    f"{str(examples[AGE_COL][i]).replace('ge80', '80+')}, "
                    f"day {examples[TIME_COL][i]}")
            with load:
                st.button("Load example", on_click=load_example, width="stretch")

    with st.container(border=True, key="card_patient"):
        ui.card_title("1 · Patient and visit")
        left, right = st.columns(2)
        with left:
            st.number_input(
                LABELS[TIME_COL], step=1, key=f"in_{TIME_COL}",
                help="Negative values are visits before the first injection.")
            choice("Eye")
            choice("FirstTreatedEye")
        with right:
            choice("grouped_ethnicity")
            choice("Gender")
            choice(AGE_COL)

    with st.container(border=True, key="card_biomarkers"):
        ui.card_title("2 · OCT retinal biomarkers",
                      "Segmented volume of each feature, in voxels.")
        for title, features in BIOMARKER_GROUPS:
            st.markdown(f"**{title}**")
            for column, feature in zip(st.columns(len(features)), features):
                with column:
                    biomarker(feature)


@st.cache_data
def precision_by_class():
    """How often each predicted group was correct on the held-out test set."""
    d = read_results("train_run_test_predictions.csv")
    if d is None:
        return {}
    return d.groupby("predicted").apply(lambda g: float((g["true"] == g.name).mean()),
                                        include_groups=False).to_dict()


def show_result(result: dict):
    output, inputs = result["output"], result["inputs"]
    label, probs = output["predicted_class"], output["probabilities"]
    ui.result_headline(label)
    ui.acuity_scale(label)

    ui.card_title("Model probabilities")
    ui.probability_bars(probs, label)

    ranked = sorted(probs, key=probs.get, reverse=True)
    margin = probs[ranked[0]] - probs[ranked[1]]
    if margin < 0.10:
        st.warning(f"**Close call.** {ui.CLASS_LABEL[ranked[0]]} and "
                   f"{ui.CLASS_LABEL[ranked[1]]} are only {margin * 100:.1f} points apart.",
                   icon="⚖️")
    precision = precision_by_class().get(label)
    if precision is not None:
        st.info(f"On unseen test visits, a **{ui.CLASS_LABEL[label]}** prediction was correct "
                f"**{precision:.0%}** of the time.", icon="📊")

    example = state.get("example")
    if example and example["inputs"] == inputs:
        truth = example["truth"]
        if truth == label:
            st.success(f"Recorded group for this test record: **{ui.CLASS_LABEL[truth]}**. "
                       "The prediction matches.", icon="✅")
        else:
            st.error(f"Recorded group for this test record: **{ui.CLASS_LABEL[truth]}**. "
                     "The prediction does not match.", icon="❌")

    for note in input_warnings(inputs, schema):
        name = note.split("'")[1]
        st.warning(note.replace(f"'{name}'", f"**{LABELS[name]}**"), icon="⚠️")

    report = {"inputs": inputs, "prediction": output, "model": meta["model_name"]}
    st.download_button("Download result (JSON)", json.dumps(report, indent=2),
                       file_name="va_prediction.json", mime="application/json",
                       on_click="ignore", width="stretch")


def result_column():
    with st.container(border=True, key="card_result"):
        st.button("Predict Visual Acuity Group", type="primary", on_click=run_prediction,
                  width="stretch")
        st.button("Reset form", on_click=reset_inputs, width="stretch")
        inputs = current_inputs()
        result, error = state.get("result"), state.get("error")
        # A result or error is only shown for exactly the values it was computed from.
        if error and error["inputs"] == inputs:
            st.error("Please correct the following:\n\n" +
                     "\n".join(f"- {m}" for m in error["messages"]))
        elif result and result["inputs"] == inputs:
            show_result(result)
        elif result or error:
            st.info("**Inputs changed.** Press **Predict Visual Acuity Group** to update "
                    "the result.", icon="🔄")
        else:
            ui.empty_result()


# ---------------------------------------------------------------- performance tab
def performance_tab():
    summary = read_results("cv_summary.csv")
    st.subheader(f"Selected model: {meta['model_name']}")
    st.caption(f"Held-out test set: {meta['n_test_rows']:,} visits from eyes never seen in "
               "training. Arrows show the difference from always guessing the largest group.")
    baseline = {"accuracy": None, "balanced_accuracy": 0.25, "f1_macro": None,
                "quadratic_kappa": 0.0}
    if summary is not None:
        summary = summary.set_index("model")
        if "Majority Baseline" in summary.index:
            base = summary.loc["Majority Baseline"]
            baseline = {k: float(base[k]) for k in baseline}
    cards = [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
             ("Macro F1", "f1_macro"), ("Quadratic kappa", "quadratic_kappa")]
    for column, (title, key) in zip(st.columns(4), cards):
        delta = None if baseline[key] is None else f"{metrics[key] - baseline[key]:+.3f}"
        column.metric(title, f"{metrics[key]:.3f}", delta, border=True)

    if summary is None:
        st.warning("Cross-validation results were not found. Run `python train.py`.")
        return

    with st.container(border=True, key="card_cv"):
        ui.card_title("Model comparison",
                      "Repeated 5-fold cross-validation on the training data, split by eye. "
                      "The selected model is dark blue.")
        st.altair_chart(ui.cv_chart(summary, meta["model_name"]), width="stretch")
        table = summary[["f1_macro", "f1_macro_std", "balanced_accuracy", "accuracy",
                         "quadratic_kappa", "ordinal_mae", "p_value_vs_selected"]]
        table = table.sort_values("f1_macro", ascending=False)
        table.columns = ["Macro F1", "Std. dev.", "Balanced acc.", "Accuracy",
                         "Quadratic kappa", "Ordinal error", "p-value vs selected"]
        p_values = table["p-value vs selected"].map(
            lambda p: "selected" if pd.isna(p) else "< 0.001" if p < 0.001 else f"{p:.3f}")
        table = table.apply(lambda column: column.map("{:.3f}".format))
        table["p-value vs selected"] = p_values
        table.index.name = "Model"
        st.dataframe(table, width="stretch")
        st.caption("Ordinal error: average number of groups between prediction and truth (lower "
                   "is better). p-value: corrected resampled t-test on macro-F1; above 0.05 "
                   "means the difference from the selected model is not statistically clear.")

    matrices = read_results("cv_confusion_matrices.csv")
    left, right = st.columns(2)
    if matrices is not None:
        with left, st.container(border=True, key="card_cm"):
            ui.card_title("Confusion matrix",
                          "Cross-validated predictions. Each row adds up to 100%.")
            names = matrices["model"].unique().tolist()
            preferred = meta["model_name"] if meta["model_name"] in names else names[0]
            name = st.selectbox("Model", names, index=names.index(preferred))

            st.altair_chart(ui.confusion_chart(matrices[matrices["model"] == name]),
                            width="stretch")
    with right, st.container(border=True, key="card_figures"):
        ui.card_title("Selected model on the test set")
        figures = {"Feature importance": "feature_importance.png",
                   "ROC curves": "roc_curves.png",
                   "Confusion matrix": "confusion_matrix.png"}
        shown = st.segmented_control("Figure", list(figures), default="Feature importance",
                                     required=True)
        path = VIS_DIR / figures[shown]
        if path.exists():
            st.image(str(path), width="stretch")


# ---------------------------------------------------------------- batch tab
def batch_tab():
    st.subheader("Predict many visits at once")
    st.caption("Upload a CSV with one visit per row. Rows with invalid values are reported "
               "and left without a prediction.")
    template = pd.DataFrame([{f: default_value(f) for f in RAW_FEATURES}])
    st.download_button("Download CSV template", template.to_csv(index=False),
                       file_name="va_template.csv", mime="text/csv", on_click="ignore")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return
    try:
        data = pd.read_csv(upload)
        if data.empty:
            raise ValueError("The file has no data rows.")
        predictions = predict_dataframe(data, model=model, metadata=meta)
    except (ValueError, UnicodeDecodeError) as exc:
        st.error(f"Could not process the file: {exc}")
        return
    good = predictions["predicted_grouped_VA"].notna()
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(data):,}", border=True)
    b.metric("Predicted", f"{int(good.sum()):,}", border=True)
    c.metric("Invalid", f"{int((~good).sum()):,}", border=True)
    full = pd.concat([data, predictions], axis=1)
    results = predictions[["predicted_grouped_VA", "error"] +
                          [f"proba_{c}" for c in CLASS_ORDER]]
    preview = pd.concat([results, data], axis=1).head(200)
    st.dataframe(preview, width="stretch", hide_index=True,
                 column_config={"error": st.column_config.TextColumn("error", width="large")})
    if len(full) > 200:
        st.caption("Showing the first 200 rows. The download contains all rows.")
    st.download_button("Download predictions", full.to_csv(index=False),
                       file_name="va_predictions.csv", mime="text/csv", type="primary",
                       on_click="ignore")


# ---------------------------------------------------------------- about tab
def about_tab():
    st.subheader("About this tool")
    st.markdown(
        f"The model estimates the visual acuity group (`{TARGET}`) of an eye treated for "
        "neovascular age-related macular degeneration, from one OCT visit and basic patient "
        "information.")
    st.table(pd.DataFrame({"Group": [ui.CLASS_LABEL[c] for c in CLASS_ORDER],
                           "Meaning": [ui.EXPLANATIONS[c] for c in CLASS_ORDER]})
             .set_index("Group"))
    st.markdown(f"""
**Training data:** {meta['n_train_rows_available']:,} visits. Visits of one eye are never
split between training and testing.

**Model selection:** {meta['selection_rule']}.

**Limitations**
- Accuracy on unseen eyes is moderate ({metrics['accuracy']:.0%}); the 36–52 group is the hardest.
- Data come from a single hospital and have not been validated elsewhere.
- Earlier visits and earlier vision measurements are not used.
- Probabilities are model scores that have not been calibrated.
""")


# ---------------------------------------------------------------- page
ui.header("Retinal Visual Acuity Prediction System",
          "Estimate the visual acuity group from OCT retinal biomarkers and patient information.",
          "Academic prototype")
tab_predict, tab_performance, tab_batch, tab_about = st.tabs(
    ["Predict", "Model performance", "Batch prediction", "About"])

with tab_predict:
    form_side, result_side = st.columns([1.55, 1], gap="medium")
    with form_side:
        input_column()
    with result_side:
        result_column()
with tab_performance:
    performance_tab()
with tab_batch:
    batch_tab()
with tab_about:
    about_tab()
ui.disclaimer()
