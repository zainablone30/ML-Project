"""Generate architecture / workflow diagrams (Graphviz) as PNG files."""
from graphviz import Digraph
from .config import FIGURES_DIR

BLUE, LIGHT, GREY = "#0b5ed7", "#e7f1ff", "#f4f6f9"


def _g(name, rankdir="LR", **kw):
    g = Digraph(name, format="png")
    kw.setdefault("nodesep", "0.35"); kw.setdefault("ranksep", "0.45")
    g.attr(rankdir=rankdir, dpi="220", fontname="Helvetica", **kw)
    g.attr("node", shape="box", style="rounded,filled", fillcolor=LIGHT, color=BLUE,
           fontname="Helvetica", fontsize="11", margin="0.15,0.08")
    g.attr("edge", color="#335566", fontname="Helvetica", fontsize="9")
    return g


def render(g, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    g.render(str(FIGURES_DIR / name), cleanup=True)


def system_architecture():
    g = _g("arch", "TB", compound="true")
    with g.subgraph(name="cluster_data") as c:
        c.attr(label="Data Layer", style="rounded", color=BLUE, fontname="Helvetica-Bold")
        c.node("raw", "Original dataset\n(AMD longitudinal OCT CSV)")
        c.node("tt", "Train.csv / test.csv\n(grouped by eye ID)", fillcolor=GREY)
    with g.subgraph(name="cluster_ml") as c:
        c.attr(label="Machine Learning Layer (src/)", style="rounded", color=BLUE, fontname="Helvetica-Bold")
        c.node("prep", "Preprocessing &\nFeature Engineering")
        c.node("train", "Model Training &\nHyper-parameter Search")
        c.node("eval", "Evaluation &\nModel Selection")
        c.node("ckpt", "Model Checkpoint\nbest_model.pkl + metadata.json", fillcolor="#cfe2ff")
    with g.subgraph(name="cluster_app") as c:
        c.attr(label="Application Layer", style="rounded", color=BLUE, fontname="Helvetica-Bold")
        c.node("pred", "Prediction Module\n(validation + inference)")
        c.node("gui", "Streamlit GUI\n(gui/app.py)")
        c.node("cli", "CLI: predict.py / test.py")
    g.node("user", "Clinician / Student\n(user)", shape="ellipse", fillcolor="white")
    g.edge("raw", "prep"); g.edge("prep", "tt", label="split")
    g.edge("tt", "train"); g.edge("train", "eval"); g.edge("eval", "ckpt", label="best model")
    g.edge("ckpt", "pred"); g.edge("pred", "gui"); g.edge("pred", "cli")
    g.edge("user", "gui", label="enters parameters"); g.edge("gui", "user", label="predicted grouped_VA")
    render(g, "system_architecture")


def snake(g, nodes, per_row=3):
    """Lay a linear chain out in rows (left->right, right->left, ...) so it stays legible in one column."""
    ids = []
    for i, (nid, label, *opt) in enumerate(nodes):
        g.node(nid, label, **(opt[0] if opt else {}))
        ids.append(nid)
    rows = [ids[i:i + per_row] for i in range(0, len(ids), per_row)]
    for r, row in enumerate(rows):
        with g.subgraph() as sg:
            sg.attr(rank="same")
            for n in row:
                sg.node(n)
        ordered = row if r % 2 == 0 else row[::-1]
        for a, b in zip(ordered, ordered[1:]):
            g.edge(a, b, style="invis")
    for a, b in zip(ids, ids[1:]):
        same_row = any(a in row and b in row for row in rows)
        g.edge(a, b, constraint="false" if same_row else "true")


def preprocessing_workflow():
    g = _g("prep", "TB", nodesep="0.3", ranksep="0.35")
    dark = {"fillcolor": "#cfe2ff"}
    snake(g, [
        ("a", "Load CSV\n169,716 x 16"), ("b", "Validate schema\n& target"), ("c", "Drop rows: no target /\nall biomarkers missing"),
        ("d", "Check duplicates"), ("e", "Grouped stratified\nsplit by eye ID", dark), ("f", "Feature engineering\n(log1p, totals, ratio)"),
        ("g", "Impute (median /\nmode), fit on train"), ("h", "One-Hot / Ordinal\nencoding"), ("i", "StandardScaler\n(fit on train)"),
        ("j", "Model-ready matrix\n(24 features)", dark)], per_row=3)
    render(g, "preprocessing_workflow")


def training_pipeline():
    g = _g("train", "TB", nodesep="0.3", ranksep="0.35")
    dark = {"fillcolor": "#cfe2ff"}
    snake(g, [
        ("a", "Training part\n(80% of eyes)"), ("b", "Grouped split:\nsub-train / validation"),
        ("c", "RandomizedSearchCV\n3-fold grouped CV\n(macro-F1), 7 models", dark),
        ("d", "Fit tuned models\non sub-train"), ("e", "Evaluate on\nvalidation set"), ("f", "Select best by\nvalidation macro-F1", dark),
        ("g", "Refit best on full\ntraining part"), ("h", "One evaluation on\nuntouched test set", {"fillcolor": "#d1e7dd"}),
        ("i", "Save checkpoint,\nmetadata, figures")], per_row=3)
    render(g, "training_pipeline")


def prediction_workflow():
    g = _g("pred", "TB")
    g.node("in", "Patient & retinal\nparameters (14 fields)")
    g.node("val", "Validate input\n(schema, ranges, categories)")
    g.node("err", "Report errors\nto user", fillcolor="#f8d7da", color="#b02a37")
    g.node("pipe", "Load best_model.pkl\n(prep + classifier)", fillcolor="#cfe2ff")
    g.node("proba", "predict_proba()")
    g.node("out", "grouped_VA class\n+ probabilities", fillcolor="#d1e7dd")
    g.edge("in", "val"); g.edge("val", "err", label="invalid"); g.edge("val", "pipe", label="valid")
    g.edge("pipe", "proba"); g.edge("proba", "out")
    render(g, "prediction_workflow")


def gui_workflow():
    g = _g("gui", "TB")
    g.node("start", "streamlit run gui/app.py", shape="ellipse")
    g.node("load", "Load model + metadata\n(cached)")
    g.node("form", "Render form from saved schema:\nA. Patient information\nB. Retinal biomarkers")
    g.node("ex", "(optional) Load real example\nfrom test set", fillcolor=GREY)
    g.node("click", "User clicks\n'Predict Visual Acuity Group'")
    g.node("v", "Input valid?", shape="diamond", fillcolor="white")
    g.node("e", "Show error messages", fillcolor="#f8d7da", color="#b02a37")
    g.node("p", "Run pipeline.predict_proba()")
    g.node("r", "C. Result panel: class, confidence,\nprobability bars\nD. Model info, interpretation, disclaimer", fillcolor="#d1e7dd")
    g.edge("start", "load"); g.edge("load", "form"); g.edge("ex", "form", style="dashed")
    g.edge("form", "click"); g.edge("click", "v")
    g.edge("v", "e", label="no"); g.edge("e", "form", style="dashed"); g.edge("v", "p", label="yes"); g.edge("p", "r")
    render(g, "gui_workflow")


def ml_workflow():
    g = _g("ml", "TB", nodesep="0.3", ranksep="0.35")
    labels = ["Data acquisition", "EDA", "Cleaning &\npreprocessing", "Feature\nengineering", "Model training\n& tuning",
              "Evaluation &\nselection", "Checkpoint", "GUI deployment"]
    snake(g, [(f"n{i}", l, {"fillcolor": "#cfe2ff"} if i in (4, 5) else {}) for i, l in enumerate(labels)], per_row=3)
    render(g, "ml_workflow")


def main():
    for f in (system_architecture, preprocessing_workflow, training_pipeline, prediction_workflow,
              gui_workflow, ml_workflow):
        f()
    print("diagrams written to", FIGURES_DIR)


if __name__ == "__main__":
    main()
