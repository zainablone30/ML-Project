"""Retinal Visual Acuity Prediction System - run with: streamlit run gui/app.py"""
import json
import sys
from bisect import bisect_left
from html import escape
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

st.set_page_config(page_title="Retinal Visual Acuity Prediction System", page_icon=":material/visibility:",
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


def days_input():
    st.number_input(
        LABELS[TIME_COL], step=1, key=f"in_{TIME_COL}",
        help="Negative values are visits before the first injection.")
    st.caption("Integer; may be negative.")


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
            ui.card_title("Try a real record", "Load a held-out test visit to explore the result.")
            pick, load = st.columns([3, 1], vertical_alignment="bottom")
            with pick:
                st.selectbox(
                    "Test record", range(len(examples)), key="example_index",
                    format_func=lambda i: f"Record {i + 1}  ·  {examples.Gender[i]}, age "
                    f"{str(examples[AGE_COL][i]).replace('ge80', '80+')}, "
                    f"day {examples[TIME_COL][i]}")
            with load:
                st.button("Load example", on_click=load_example, width="stretch")

    with st.container(border=True, key="card_inputs"):
        ui.card_title("Patient and visit", step="1")
        # one row of columns per pair keeps the reading order when the columns stack on phones
        for pair in [(TIME_COL, "Eye"), ("FirstTreatedEye", "Gender"),
                     ("grouped_ethnicity", AGE_COL)]:
            for column, feature in zip(st.columns(2), pair):
                with column:
                    if feature == TIME_COL:
                        days_input()
                    else:
                        choice(feature)

        ui.rule()
        ui.card_title("OCT retinal biomarkers", step="2", aside="Volumes in voxels")
        for number, (title, features) in enumerate(BIOMARKER_GROUPS):
            if number:
                ui.rule()
            ui.subhead(title)
            for start in range(0, len(features), 2):
                for column, feature in zip(st.columns(2), features[start:start + 2]):
                    with column:
                        biomarker(feature)


def show_result(result: dict):
    output, inputs = result["output"], result["inputs"]
    label, probs = output["predicted_class"], output["probabilities"]
    ui.result_headline(label, probs[label])
    ui.acuity_scale(label)
    ui.probability_bars(probs, label)

    ranked = sorted(probs, key=probs.get, reverse=True)
    margin = probs[ranked[0]] - probs[ranked[1]]
    if margin < 0.10:
        st.warning(f"**Close call.** {ui.CLASS_NAME[ranked[0]]} and "
                   f"{ui.CLASS_NAME[ranked[1]].lower()} are only {margin * 100:.1f} points apart.")

    example = state.get("example")
    if example and example["inputs"] == inputs:
        truth = example["truth"]
        recorded = f"**{ui.CLASS_NAME[truth]}** ({ui.CLASS_LABEL[truth]} letters)"
        if truth == label:
            st.success(f"Recorded group for this test record: {recorded}. "
                       "The prediction matches.")
        else:
            st.error(f"Recorded group for this test record: {recorded}. "
                     "The prediction does not match.")

    for note in input_warnings(inputs, schema):
        name = note.split("'")[1]
        st.warning(note.replace(f"'{name}'", f"**{LABELS[name]}**"))

    report = {"inputs": inputs, "prediction": output, "model": meta["model_name"]}
    st.download_button("Download result (JSON)", json.dumps(report, indent=2),
                       file_name="va_prediction.json", mime="application/json",
                       on_click="ignore", width="stretch", key="download_result")


def result_column():
    with st.container(border=True, key="card_result"):
        ui.card_title("Prediction", f"{meta['model_name']} · four visual acuity groups",
                      pill="ETDRS")
        st.button("Predict Visual Acuity Group", type="primary", on_click=run_prediction,
                  width="stretch")
        st.button("Reset form", on_click=reset_inputs, width="stretch")
        ui.rule()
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
                    "the result.")
        else:
            ui.empty_result()


# ---------------------------------------------------------------- performance tab
def cv_results():
    """Cross-validation summary indexed by model name, or None if the file is missing."""
    summary = read_results("cv_summary.csv")
    return None if summary is None else summary.set_index("model")


def comparison_table(summary: pd.DataFrame):
    name = meta["model_name"]
    # The p-values are relative to the one model whose own p-value is blank.  That is not
    # necessarily the saved model, so the reference is read from the file.
    blank = summary.index[summary["p_value_vs_selected"].isna()].tolist()
    reference = blank[0] if len(blank) == 1 else None
    p_title = ("p-value vs selected" if reference == name
               else f"p-value vs {reference}" if reference else "p-value")
    columns = {"f1_macro": "Macro F1", "f1_macro_std": "Std. dev.",
               "balanced_accuracy": "Balanced acc.", "accuracy": "Accuracy",
               "quadratic_kappa": "Quadratic kappa", "ordinal_mae": "Ordinal error"}
    table = summary.sort_values("f1_macro", ascending=False)
    rows = []
    for model_name, row in table.iterrows():
        p = row["p_value_vs_selected"]
        if pd.isna(p):
            shown = ("selected" if model_name == name
                     else "reference" if model_name == reference else "—")
        else:
            shown = "< 0.001" if p < 0.001 else f"{p:.3f}"
        rows.append([model_name] + [f"{row[c]:.3f}" for c in columns] + [shown])
    names = table.index.tolist()
    ui.data_table(["Model", *columns.values(), p_title], rows,
                  selected=names.index(name) if name in names else None)
    compared = ("the selected model" if reference == name
                else reference or "the reference model")
    st.caption("Ordinal error: average number of groups between prediction and truth (lower "
               "is better). p-value: corrected resampled t-test on macro-F1; above 0.05 "
               f"means the difference from {compared} is not statistically clear.")


def performance_tab():
    name = meta["model_name"]
    summary = cv_results()
    in_cv = summary is not None and name in summary.index
    ui.section_head("Evaluation", "Model performance",
                    f"Selected model: {name} · Held-out test set: {meta['n_test_rows']:,} visits "
                    "from IDs not used in training.")

    # Always guessing one group gives these two scores on any data set with all four groups.
    baseline = {"balanced_accuracy": 1 / len(CLASS_ORDER), "quadratic_kappa": 0.0}
    cards = [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
             ("Macro F1", "f1_macro"), ("Quadratic kappa", "quadratic_kappa")]
    ui.metric_tiles([
        (title, f"{metrics[key]:.3f}",
         f"{metrics[key] - baseline[key]:+.3f} vs baseline" if key in baseline else "")
        for title, key in cards])
    ui.alert("These test metrics were measured with visit-history features that this app does "
             "not supply, so they may not reflect predictions made here. Baseline means always "
             "guessing a single group.")

    with st.container(border=True, key="card_cv"):
        ui.card_title("Model comparison",
                      "Repeated 5-fold cross-validation on the training data, split by ID.")
        if summary is None:
            st.warning("Cross-validation results were not found.")
        else:
            if in_cv:
                st.caption(f"The selected model, {name}, is highlighted.")
            else:
                ui.alert(f"Cross-validation results are not available for {name}, so no model "
                         "is highlighted.")
            st.altair_chart(ui.cv_chart(summary, name), width="stretch", theme=None)
            comparison_table(summary)

    with st.container(key="stack_performance"):
        left, right = st.columns(2)
    with left, st.container(border=True, key="card_cm"):
        ui.card_title("Confusion matrix",
                      "Cross-validated predictions. Rows show the actual group and add up "
                      "to 100%.")
        matrices = read_results("cv_confusion_matrices.csv")
        if matrices is None or matrices.empty:
            st.warning("Cross-validated confusion matrices were not found.")
        else:
            names = matrices["model"].unique().tolist()
            preferred = name
            if name not in names:
                # fall back to the best cross-validated model that has a matrix
                ranked = [] if summary is None else [
                    m for m in summary.sort_values("f1_macro", ascending=False).index
                    if m in names]
                preferred = ranked[0] if ranked else names[0]
                st.caption(f"Cross-validation results are not available for {name}. The matrix "
                           "below is for the model chosen here.")
            shown = st.selectbox("Model", names, index=names.index(preferred))
            ui.confusion_matrix(matrices[matrices["model"] == shown])
    with right, st.container(border=True, key="card_figures"):
        ui.card_title("Diagnostic views", "Saved test-set figures from the project.")
        figures = {"Feature importance": "feature_importance.png",
                   "ROC curves": "roc_curves.png",
                   "Confusion matrix": "confusion_matrix.png"}
        view = st.segmented_control("Figure", list(figures), default="Feature importance",
                                    required=True)
        if not in_cv:
            ui.alert(f"These saved figures may describe a model other than {name}. Check the "
                     "model named in each image title.")
        path = VIS_DIR / figures[view]
        if path.exists():
            st.image(str(path), width="stretch")
        else:
            st.caption("This figure has not been saved.")


# ---------------------------------------------------------------- batch tab
def batch_tab():
    ui.section_head("Multiple visits", "Predict many visits at once",
                    "Upload a CSV with one visit per row. Rows with invalid values are reported "
                    "and left without a prediction.")
    note, download = st.columns([3, 1], vertical_alignment="center")
    with note:
        st.caption("Required columns follow the individual prediction form. Each row is "
                   "predicted as a single visit with no history.")
    with download:
        template = pd.DataFrame([{f: default_value(f) for f in RAW_FEATURES}])
        st.download_button("Download CSV template", template.to_csv(index=False),
                           file_name="va_template.csv", mime="text/csv", on_click="ignore",
                           width="stretch")
    with st.container(border=True, key="card_upload"):
        ui.upload_heading()
        upload = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")

    data = predictions = None
    if upload is not None:
        try:
            data = pd.read_csv(upload)
            if data.empty:
                raise ValueError("The file has no data rows.")
            predictions = predict_dataframe(data, model=model, metadata=meta)
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Could not process the file: {exc}")

    counts, full = ["—", "—", "—"], None
    if predictions is not None:
        good = predictions["predicted_grouped_VA"].notna()
        counts = [f"{len(data):,}", f"{int(good.sum()):,}", f"{int((~good).sum()):,}"]
        full = pd.concat([data, predictions], axis=1)
    ui.metric_tiles([(title, value, "") for title, value in
                     zip(["Rows", "Predicted", "Invalid"], counts)])

    with st.container(border=True, key="card_batch_results"):
        head, button = st.columns([3, 1], vertical_alignment="center")
        with head:
            ui.card_title("Results", "No results yet." if full is None
                          else f"{upload.name} · {len(data):,} data rows")
        with button:
            st.download_button("Download predictions",
                               "" if full is None else full.to_csv(index=False),
                               file_name="va_predictions.csv", mime="text/csv", type="primary",
                               on_click="ignore", disabled=full is None, width="stretch",
                               key="download_predictions")
        batch_table(data, predictions)
        if full is not None and len(full) > 200:
            st.caption("Showing the first 200 rows. The download contains all rows.")


def batch_table(data, predictions):
    """Preview of the first 200 rows: outcome first, then probabilities and the other inputs."""
    headers = ["Row", "Days", "Visual acuity group", "Status"]
    if predictions is None:
        ui.data_table(headers, [], empty="Upload a CSV file to see predictions here.")
        return
    shown = data.head(200)
    others = [i for i, column in enumerate(shown.columns) if column != TIME_COL]
    headers += [f"Probability {ui.CLASS_LABEL[c]}" for c in CLASS_ORDER]
    headers += [shown.columns[i] for i in others]
    rows = []
    for number in range(len(shown)):
        outcome = predictions.iloc[number]
        label = outcome["predicted_grouped_VA"]
        valid = pd.notna(label)
        days = shown[TIME_COL].iloc[number]
        row = [number + 1, "—" if pd.isna(days) else days,
               f"{ui.CLASS_NAME[label]} ({ui.CLASS_LABEL[label]})" if valid else "—",
               "Predicted" if valid else outcome["error"]]
        row += [f"{outcome[f'proba_{c}']:.1%}" if valid else "—" for c in CLASS_ORDER]
        row += ["—" if pd.isna(shown.iat[number, i]) else shown.iat[number, i] for i in others]
        rows.append(row)
    ui.data_table(headers, rows)


# ---------------------------------------------------------------- about tab
def about_tab():
    name = meta["model_name"]
    summary = cv_results()
    ui.section_head("Project information", "About this prototype",
                    "What the model estimates and where it falls short.")
    groups = ui.table_html(
        ["ETDRS letters", "Group", "Approximate Snellen"],
        [[ui.CLASS_LABEL[c], ui.CLASS_NAME[c], ui.SNELLEN[c]] for c in CLASS_ORDER])
    if summary is not None and name in summary.index:
        selection = f"The saved model is {name}. Selection rule: {meta['selection_rule']}."
    else:
        selection = (f"The saved model is {name}. Cross-validation results are not available "
                     "for it.")

    with st.container(key="stack_about"):
        left, right = st.columns([1.15, 0.85])
    with left, st.container(border=True, key="card_purpose"):
        ui.card_title("Purpose")
        st.html(
            '<div class="va-about"><p>This academic prototype estimates the visual acuity group '
            f'(<code>{escape(TARGET)}</code>) of an eye treated for neovascular age-related '
            'macular degeneration, using OCT biomarkers and patient information.</p>'
            '<p>It is intended for demonstration and educational use.</p></div>')
        ui.rule()
        st.html(f'<div class="va-about"><h3>Visual acuity groups</h3>{groups}</div>')
        ui.rule()
        st.html(
            '<div class="va-about"><h3>Training data</h3>'
            f"<p>{meta['n_train_rows_available']:,} training visits were available and "
            f"{meta['n_test_rows']:,} visits were held out for testing. Data is split by ID, so "
            "the same ID is never in both parts. One ID can contain both eyes.</p>"
            f"<h3>Model selection</h3><p>{escape(selection)}</p></div>")
    with right, st.container(border=True, key="card_limits"):
        ui.card_title("Limitations")
        ui.alert(f"Moderate accuracy: {metrics['accuracy']:.0%} on held-out test visits, "
                 "measured with visit-history features the app does not supply.")
        st.html(
            '<div class="va-about"><ul>'
            '<li>The app sends one visit with no history. Previous-visit inputs, including the '
            'previous visual acuity group and changes since the last visit, use default values.'
            '</li><li>Test metrics for these app conditions are not reported.</li>'
            '<li>Data comes from a single hospital and has not been validated elsewhere.</li>'
            '<li>Predicted probabilities are not calibrated.</li></ul>'
            '<p>Predictions are estimates and may not represent an individual patient&#x27;s '
            'outcome.</p></div>')


# ---------------------------------------------------------------- page
ui.header("Retinal Visual Acuity Prediction System",
          "Estimate the visual acuity group from OCT retinal biomarkers and patient information.",
          "Academic prototype", "Retinal imaging · ML research")
tab_predict, tab_performance, tab_batch, tab_about = st.tabs(
    ["Predict", "Model performance", "Batch prediction", "About"])

with tab_predict:
    with st.container(key="stack_predict"):
        form_side, result_side = st.columns([1.45, 0.95], gap="medium")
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
