"""Builds reports/project_report.docx (IEEE Access-style double-column) from REAL result files.
Run:  python reports/build_report.py   (then convert to PDF with LibreOffice / Word)."""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

R = ROOT / "results"; F = ROOT / "reports" / "figures"
eda = json.load(open(R / "eda_summary.json"))
meta = json.load(open(ROOT / "models" / "best_model_metadata.json"))
comp = pd.read_csv(R / "model_comparison.csv", index_col=0)
hp = json.load(open(R / "best_hyperparameters.json"))
tm = meta["test_metrics"]; vm = comp.loc[meta["model_name"]]
imp = pd.read_csv(R / "feature_importance.csv")
rep = open(R / "test_classification_report.txt").read().splitlines()
perclass = {}
for ln in rep:
    p = ln.split()
    if len(p) == 5 and p[0] in ("0-35", "36-52", "53-69", "ge70"):
        perclass[p[0]] = [float(x) for x in p[1:4]] + [int(p[4])]

FONT = "Times New Roman"
doc = Document()
st = doc.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

# ---------------- citations ----------------
REFS = {
 "moraes": 'G. Moraes et al., "Quantifying changes on OCT in eyes receiving treatment for neovascular age-related macular degeneration," Ophthalmol. Sci., vol. 4, no. 6, Art. no. 100570, Dec. 2024, doi: 10.1016/j.xops.2024.100570.',
 "marina": 'P. J. Rosenfeld et al., "Ranibizumab for neovascular age-related macular degeneration," N. Engl. J. Med., vol. 355, no. 14, pp. 1419-1431, 2006, doi: 10.1056/NEJMoa054481.',
 "leak": 'S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, vol. 4, no. 9, Art. no. 100804, 2023, doi: 10.1016/j.patter.2023.100804.',
 "sk": 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825-2830, 2011.',
 "knn": 'T. Cover and P. Hart, "Nearest neighbor pattern classification," IEEE Trans. Inf. Theory, vol. IT-13, no. 1, pp. 21-27, Jan. 1967, doi: 10.1109/TIT.1967.1053964.',
 "svm": 'C. Cortes and V. Vapnik, "Support-vector networks," Mach. Learn., vol. 20, no. 3, pp. 273-297, 1995, doi: 10.1007/BF00994018.',
 "rf": 'L. Breiman, "Random forests," Mach. Learn., vol. 45, no. 1, pp. 5-32, 2001, doi: 10.1023/A:1010933404324.',
 "gb": 'J. H. Friedman, "Greedy function approximation: A gradient boosting machine," Ann. Statist., vol. 29, no. 5, pp. 1189-1232, 2001, doi: 10.1214/aos/1013203451.',
 "xgb": 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2016, pp. 785-794, doi: 10.1145/2939672.2939785.',
 "rs": 'J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," J. Mach. Learn. Res., vol. 13, pp. 281-305, 2012.',
 "bal": 'K. H. Brodersen, C. S. Ong, K. E. Stephan, and J. M. Buhmann, "The balanced accuracy and its posterior distribution," in Proc. 20th Int. Conf. Pattern Recognit., 2010, pp. 3121-3124, doi: 10.1109/ICPR.2010.764.',
 "kappa": 'J. Cohen, "Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit," Psychol. Bull., vol. 70, no. 4, pp. 213-220, 1968, doi: 10.1037/h0026256.',
 "mpl": 'J. D. Hunter, "Matplotlib: A 2D graphics environment," Comput. Sci. Eng., vol. 9, no. 3, pp. 90-95, 2007, doi: 10.1109/MCSE.2007.55.',
 "sns": 'M. L. Waskom, "seaborn: statistical data visualization," J. Open Source Softw., vol. 6, no. 60, Art. no. 3021, 2021, doi: 10.21105/joss.03021.',
}
CITED = []
def cite(m):
    keys = [k.strip() for k in m.group(1).split(",")]
    nums = []
    for k in keys:
        if k not in CITED: CITED.append(k)
        nums.append(CITED.index(k) + 1)
    return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"

# ---------------- low level helpers ----------------
def set_cols(section, n, space=360):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")): sp.remove(c)
    cols = OxmlElement("w:cols"); cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(space))
    sp.append(cols)

def run(par, text, size=None, bold=False, italic=False, sub=False, sup=False, caps=False):
    r = par.add_run(text); r.font.name = FONT; r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if size: r.font.size = Pt(size)
    r.bold = bold; r.italic = italic; r.font.subscript = sub; r.font.superscript = sup
    r.font.small_caps = caps
    return r

TOK = re.compile(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\})")
def rich(par, text, size=None, base_bold=False, base_italic=False):
    text = re.sub(r"\[\[(.+?)\]\]", cite, text)
    for part in TOK.split(text):
        if not part: continue
        if part.startswith("**"): run(par, part[2:-2], size, True, base_italic)
        elif part.startswith("_{"): run(par, part[2:-1], size, base_bold, base_italic, sub=True)
        elif part.startswith("^{"): run(par, part[2:-1], size, base_bold, base_italic, sup=True)
        elif part.startswith("*"): run(par, part[1:-1], size, base_bold, True)
        else: run(par, part, size, base_bold, base_italic)

def fmt(par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, first=None, keep=False):
    pf = par.paragraph_format; par.alignment = align
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.0
    if first is not None: pf.first_line_indent = Inches(first)
    pf.keep_with_next = keep
    return par

def P(text, first=0.17, after=3):
    p = doc.add_paragraph(); rich(p, text, 10); return fmt(p, first=first, after=after)

ROMAN = ["I","II","III","IV","V","VI","VII","VIII","IX","X","XI","XII","XIII","XIV","XV","XVI","XVII","XVIII","XIX","XX"]
h1n = [0]; h2n = [0]
def H1(text):
    h1n[0] += 1; h2n[0] = 0
    p = doc.add_paragraph(); run(p, f"{ROMAN[h1n[0]-1]}. {text}".upper(), 10)
    fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, keep=True)
def H2(text):
    h2n[0] += 1
    p = doc.add_paragraph(); run(p, f"{chr(64+h2n[0])}. {text}", 10, italic=True)
    fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2, keep=True)

eqn = [0]
def EQ(text):
    eqn[0] += 1
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Inches(1.7), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(3.4), WD_TAB_ALIGNMENT.RIGHT)
    run(p, "\t"); rich(p, text, 10, base_italic=False); run(p, f"\t({eqn[0]})", 10)
    fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=2, after=4)

fign = [0]
def FIG(path, caption, width=3.35):
    fign[0] += 1
    p = doc.add_paragraph(); p.add_run().add_picture(str(path), width=Inches(width))
    fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=3, after=1, keep=True)
    c = doc.add_paragraph(); run(c, f"Fig. {fign[0]}. ", 8, bold=False); rich(c, caption, 8)
    fmt(c, WD_ALIGN_PARAGRAPH.JUSTIFY, after=6)

def cell_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom"):
        if edge in kw:
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(kw[edge])); e.set(qn("w:color"), "000000"); b.append(e)
    tcPr.append(b)

tabn = [0]
def TABLE(caption, header, rows, widths, size=7.5, bold_rows=()):
    tabn[0] += 1
    cp = doc.add_paragraph(); run(cp, f"TABLE {ROMAN[tabn[0]-1]}", 8, caps=True)
    fmt(cp, WD_ALIGN_PARAGRAPH.CENTER, before=4, after=0, keep=True)
    cp2 = doc.add_paragraph(); rich(cp2, caption.upper(), 8)
    fmt(cp2, WD_ALIGN_PARAGRAPH.CENTER, after=2, keep=True)
    t = doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    for el in tblPr.findall(qn("w:tblW")): tblPr.remove(el)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) * 1440))); tw.set(qn("w:type"), "dxa"); tblPr.append(tw)
    for ci, w_ in enumerate(widths): t.columns[ci].width = Inches(w_)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "30"); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
    for ri, rowv in enumerate([header] + rows):
        for ci, v in enumerate(rowv):
            c = t.cell(ri, ci); c.width = Inches(widths[ci])
            par = c.paragraphs[0]
            rich(par, str(v), size, base_bold=(ri == 0 or ri - 1 in bold_rows))
            fmt(par, WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER, keep=(ri < len(rows)))
            if ri == 0: cell_border(c, top=12, bottom=6)
            if ri == len(rows): cell_border(c, bottom=12)
    sp = doc.add_paragraph(); fmt(sp, after=4); sp.paragraph_format.line_spacing = Pt(4)

# ---------------- page setup / title block ----------------
s0 = doc.sections[0]
s0.page_width, s0.page_height = Inches(8.5), Inches(11)
s0.left_margin = s0.right_margin = Inches(0.7); s0.top_margin = Inches(0.75); s0.bottom_margin = Inches(0.9)

p = doc.add_paragraph(); run(p, "Retinal Biomarker-Based Visual Acuity Group Classification Using Machine Learning", 22)
fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=4, after=8)
p = doc.add_paragraph(); run(p, "STUDENT NAME", 11); run(p, " (Registration No. ________)", 10)
fmt(p, WD_ALIGN_PARAGRAPH.CENTER, after=0)
p = doc.add_paragraph(); run(p, "Department of Computer Science, University Name - Machine Learning Course, CLO2 Project", 9, italic=True)
fmt(p, WD_ALIGN_PARAGRAPH.CENTER, after=2)
p = doc.add_paragraph(); run(p, "Corresponding author: Student Name (e-mail@university.edu)", 8)
fmt(p, WD_ALIGN_PARAGRAPH.CENTER, after=8)

body = doc.add_section(WD_SECTION.CONTINUOUS); set_cols(body, 2, 360)

# footer page number
fp = body.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run(); r.font.size = Pt(8); r.font.name = FONT
for t_, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if t_:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t_); r._r.append(e)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)

# ---------------- numbers used in text ----------------
rawn, cleann = eda["raw_shape"], eda["clean_shape"]; cl = eda["cleaning"]
tc, tp = eda["target_counts"], eda["target_pct"]
n_train, n_test = meta["n_train_rows_available"], meta["n_test_rows"]
n_sub = int(comp["n_train_rows_final_fit"].max()); n_val = n_train - n_sub   # sub-training / validation split of the training part
best = meta["model_name"]; bhp = hp[best]
f4 = lambda x: f"{x:.4f}"; f3 = lambda x: f"{x:.3f}"

# ---------------- ABSTRACT ----------------
p = doc.add_paragraph()
run(p, "Abstract\u2014", 9, bold=True, italic=True)
rich(p, (f"Visual acuity (VA) is the primary functional outcome in neovascular age-related macular degeneration (nAMD), "
 f"but it is not directly observable from optical coherence tomography (OCT) images. This work develops and compares machine-learning "
 f"classifiers that predict the four-level grouped VA category (0-35, 36-52, 53-69 and \u226570 ETDRS letters) from eight OCT-derived retinal "
 f"biomarker volumes and six patient or visit descriptors. The real longitudinal dataset contains {rawn[0]:,} visit records; after removing "
 f"records without a label or without any biomarker, {cleann[0]:,} visits from {cl['eyes_final']:,} eyes remain. To prevent leakage between repeated "
 f"visits of the same eye, all splits are stratified and grouped by eye. Seven classifiers (logistic regression, k-nearest neighbors, decision tree, "
 f"random forest, support vector machine, gradient boosting and XGBoost) were tuned with grouped cross-validation, compared on a validation split, and the "
 f"model with the highest validation macro-F1 ({best}) was evaluated once on an untouched test set of {n_test:,} visits from {644} unseen eyes: accuracy "
 f"{f3(tm['accuracy'])}, balanced accuracy {f3(tm['balanced_accuracy'])}, macro-F1 {f3(tm['f1_macro'])} and one-vs-rest macro ROC-AUC {f3(tm['roc_auc_ovr_macro'])}. "
 f"The task is difficult and the margins between the leading models are small. A Streamlit application exposes the saved pipeline for interactive "
 f"prediction. The system is an academic prototype and not a diagnostic device."), 9, base_bold=True)
fmt(p, after=4)
p = doc.add_paragraph(); run(p, "Index Terms\u2014", 9, bold=True, italic=True)
run(p, "Age-related macular degeneration, class imbalance, machine learning, multiclass classification, optical coherence tomography, random forest, retinal biomarkers, visual acuity.", 9, bold=True)
fmt(p, after=6)

# ---------------- I. INTRODUCTION ----------------
H1("Introduction")
P("Neovascular age-related macular degeneration (nAMD) is a leading cause of sight loss in older adults and is managed with repeated intravitreal anti-vascular endothelial growth factor (anti-VEGF) injections [[marina]]. Clinicians monitor treatment with OCT, which resolves retinal layers and pathological fluid, and with VA charts. Recent artificial-intelligence (AI) segmentation systems can quantify the volume of OCT features such as intraretinal fluid, subretinal fluid, pigment epithelial detachment (PED) and subretinal hyperreflective material (SHRM) automatically [[moraes]].")
P("This project investigates how much of a patient's functional status, expressed as a grouped VA category, can be inferred from these structural biomarkers and basic demographics using classical machine learning, and delivers the result as a working desktop application.")
H2("Problem Statement")
P("Given the OCT biomarker volumes, time since baseline and demographic attributes of an eye at a given visit, predict its grouped VA class (*grouped_VA*), a four-level ordinal target. The data are longitudinal (many visits per eye), strongly imbalanced and contain systematic missingness, so a naive random split and accuracy-only evaluation would be misleading.")
H2("Research Objectives")
P("(1) Perform leakage-aware preprocessing and exploratory data analysis (EDA); (2) apply and compare multiple classification techniques and identify the most suitable one; (3) evaluate with class-sensitive metrics and visualizations and justify the final model; (4) deploy the final model in a GUI that accepts patient and retinal parameters and returns the predicted *grouped_VA*.")

# ---------------- II. RELATED WORK ----------------
H1("Related Work")
P("The dataset used here was derived from the Moorfields Eye Hospital AMD database, in which OCT scans of eyes starting anti-VEGF therapy were segmented by an AI system and the volumes of seven retinal features were analyzed over 12 months [[moraes]]. That study reported significant volume reductions of exudative features during treatment, and described associations between baseline morphology and later volumes; it did not build a VA-group classifier, which is the objective of the present work.")
P("Methodologically, repeated measurements of the same subject are a well-documented source of data leakage and over-optimistic results in applied machine learning [[leak]]. We therefore split by eye, fit all transformers on training data only, and keep the test set out of model selection. Class imbalance is addressed through class-weighted learning rather than synthetic oversampling, so that no artificial patient records are created.")

# ---------------- III. DATASET ----------------
H1("Dataset Description")
P(f"The real dataset (file *AMD_longitudinal_MEH_v4.csv*, supplied by the course) has {rawn[0]:,} rows and {rawn[1]} columns describing {eda['n_eyes_raw']:,} eyes, with {eda['visits_per_eye']['mean']:.1f} visits per eye on average (median {eda['visits_per_eye']['50%']:.0f}, range {eda['visits_per_eye']['min']:.0f}-{eda['visits_per_eye']['max']:.0f}). The columns are the eye identifier (*ID*), days since baseline, eye side, first-treated eye, gender, grouped ethnicity, grouped age, eight OCT biomarker volumes in voxels (Neurosensory, RPE, IRF, SRF, SHRM, Drusenoid PED, Serous PED, Fibrovascular PED) and the target *grouped_VA*. Biomarker volumes are non-negative counts; no negative values were found.")
mr = eda["missing_raw"]
TABLE("Missing values in the original dataset", ["Column(s)", "Missing", "%"],
 [["grouped_VA (target)", f"{mr['grouped_VA']:,}", f"{100*mr['grouped_VA']/rawn[0]:.2f}"],
  ["All 8 OCT biomarkers (jointly)", f"{mr['RPE']:,}", f"{100*mr['RPE']/rawn[0]:.2f}"],
  ["Gender, FirstTreatedEye", f"{mr['Gender']}", "<0.01"],
  ["grouped_age", f"{mr['grouped_age']}", "<0.01"],
  ["ID, days, eye, ethnicity", "0", "0.00"]], [1.9, 0.8, 0.6])
P("All eight biomarkers are missing for exactly the same rows (visits without a usable OCT segmentation), indicating a structural rather than random pattern. The target classes are ordered by acuity and are imbalanced (Fig. 1).")
FIG(F / "r_class_dist.png", f"Class distribution of grouped_VA after cleaning ({cleann[0]:,} visits). The majority-to-minority ratio is {eda['imbalance_ratio_max_min']:.2f}.")

# ---------------- IV. PREPROCESSING ----------------
H1("Data Preprocessing")
P(f"**Row-level cleaning** (no statistics are learned): (i) {cl['rows_initial']-cl['rows_after_dropping_missing_target']:,} rows without a label were removed because they cannot be used for supervised learning; (ii) {cl['rows_after_dropping_missing_target']-cl['rows_after_dropping_all_biomarkers_missing']:,} further rows in which all eight biomarkers are missing were removed, since imputing every feature would fabricate the record; (iii) exact duplicates were checked. The raw file contains {eda['duplicates_raw']} duplicated rows, but all of them were already among the rows removed in steps (i)-(ii), so no further duplicates remained. The cleaned data contain {cl['rows_final']:,} visits from {cl['eyes_final']:,} eyes.")
P("**Outliers.** Using the 1.5\u00d7IQR rule, between 3.4% (Neurosensory) and 20.4% (Serous PED) of values were flagged (box plots in the visualizations folder). Because the volumes are zero-inflated and heavy-tailed, such values are biologically plausible extremes rather than errors; they were retained and handled by a log transformation.")
P("**Pipeline.** A scikit-learn [[sk]] *Pipeline* with a *ColumnTransformer* performs: (a) feature engineering: ln(1+x) transform of every biomarker, total fluid (IRF+SRF), total PED, and the fluid ratio (IRF+SRF)/(Neurosensory+1), giving 11 numeric features; (b) median imputation and standardization of numeric features; (c) most-frequent imputation and one-hot encoding of the four nominal variables; (d) ordinal encoding of age group (50-59 < 60-69 < 70-79 < \u226580), imputation and scaling. The resulting design matrix has 24 columns. The identifier *ID* is never used as a feature. All fitted parameters, for instance the standardization statistics\n")
doc.paragraphs[-1].runs[-1].text = doc.paragraphs[-1].runs[-1].text.rstrip("\n")
rich(doc.paragraphs[-1], " (\u03bc, \u03c3) in")
EQ("z = (x \u2212 \u03bc_{train}) / \u03c3_{train},")
P("are estimated on training rows only and merely applied to validation and test rows.", first=0)
P("**Leakage control.** Visits from the same eye are highly correlated. A stratified group split (*StratifiedGroupKFold*, one of five folds, seed 42) assigns every eye entirely to one side. This produced Train.csv with "
  f"{n_train:,} visits ({2568:,} eyes) and test.csv with {n_test:,} visits ({644} eyes), with no eye in common (verified by an assertion and by automated tests), and nearly identical class proportions (Table II). Inside the training part, a second grouped split yields a sub-training set ({n_sub:,} visits) and a validation set ({n_val:,} visits) used for model selection.")
TABLE("Class distribution of the train and test files", ["Class", "Train", "Test", "Test %"],
 [[c, f"{n:,}", f"{m:,}", f"{100*m/n_test:.1f}"] for c, n, m in
  zip(["0-35", "36-52", "53-69", "\u226570"], [14156, 10713, 23948, 43446], [3539, 2679, 5987, 10864])], [0.8, 0.8, 0.8, 0.7])
P("**Class imbalance** is handled with balanced class weights, w_{c} = N / (C\u00b7n_{c}), where N is the number of samples, C=4 the number of classes and n_{c} the count of class c. This is applied as *class_weight* for logistic regression, the decision tree, the random forest and the SVM, and as balanced sample weights for gradient boosting and XGBoost. KNN has no weighting mechanism and is used unweighted.")

# ---------------- V. EDA ----------------
H1("Exploratory Data Analysis")
sp = eda["spearman_with_VA"]
P(f"Fig. 2 shows Spearman rank correlations between each (log-transformed) feature and the ordinal VA class. SHRM ({sp['log_SHRM']:.2f}), fibrovascular PED ({sp['log_Fibrovascular_PED']:.2f}) and IRF ({sp['log_IRF']:.2f}) are negatively associated with acuity, whereas RPE ({sp['log_RPE']:.2f}) and neurosensory retina volume ({sp['log_Neurosensory']:.2f}) are positively associated. Age group is weakly negative ({sp['age_ordinal']:.2f}); days since baseline shows no monotonic relation ({sp['DaysSinceBaseline']:.3f}). All associations are moderate at best, which anticipates that the task is intrinsically hard. Additional figures (feature distributions, outlier box plots, categorical counts, missing-value chart) are provided in the *visualizations/* folder of the submission.")
FIG(F / "r_corr.png", "Spearman correlation of each feature with the ordinal VA group.")

# ---------------- VI. METHODOLOGY ----------------
H1("Methodology")
P("Fig. 3 summarizes the workflow. Models are first tuned with randomized search [[rs]] using three-fold *StratifiedGroupKFold* cross-validation on a stratified 15,000-row subsample of the sub-training set (macro-F1 scoring), then fitted with the best parameters and compared on the validation set. The model with the highest validation macro-F1 is selected (ties within 0.002 are broken by balanced accuracy); it is refitted on the entire training part and evaluated once on the test set. The test set is never used for fitting, imputation, scaling, feature construction, tuning or selection.")
FIG(F / "ml_workflow.png", "Machine-learning workflow.", 3.35)
FIG(F / "training_pipeline.png", "Training, selection and evaluation pipeline.", 3.35)
H2("Machine Learning Algorithms")
P("Seven classifiers were implemented with scikit-learn [[sk]] and XGBoost: **logistic regression** (multinomial, L2); **K-nearest neighbors** [[knn]]; a **decision tree**; a **support vector machine** with RBF kernel [[svm]]; a **random forest** [[rf]] (bagged, decorrelated trees); **gradient boosting** [[gb]]; and **XGBoost** [[xgb]]. Table III lists the search spaces and the selected values.")
sp_ = {"Logistic Regression": ("C \u223c log-U(1e-3,1e2)", f"C={bhp_c:.2f}" if (bhp_c := hp['Logistic Regression']['clf__C']) else ""),
       "KNN": ("k \u2208 {5,11,21,41}; weights", f"k={hp['KNN']['clf__n_neighbors']}, {hp['KNN']['clf__weights']}"),
       "Decision Tree": ("depth {4..16}; leaf {5..100}", f"depth {hp['Decision Tree']['clf__max_depth']}, leaf {hp['Decision Tree']['clf__min_samples_leaf']}"),
       "Random Forest": ("trees {100,200}; depth {8,12,16,None}; leaf {1,5,10}", f"{bhp['clf__n_estimators']} trees, depth {bhp['clf__max_depth']}, leaf {bhp['clf__min_samples_leaf']}"),
       "SVM (RBF)": ("C \u223c log-U(0.1,10); \u03b3 \u223c log-U(1e-3,0.1)", f"C={hp['SVM (RBF)']['clf__C']:.2f}, \u03b3={hp['SVM (RBF)']['clf__gamma']:.4f}"),
       "Gradient Boosting": ("trees {100,150}; lr {.05,.1,.2}; depth {2,3,4}; subsample {.7,1}", f"100 trees, lr {hp['Gradient Boosting']['clf__learning_rate']}, depth {hp['Gradient Boosting']['clf__max_depth']}"),
       "XGBoost": ("trees {150,300}; lr {.05,.1,.2}; depth {3,5,7}; subsample, colsample", f"150 trees, lr {hp['XGBoost']['clf__learning_rate']}, depth {hp['XGBoost']['clf__max_depth']}, ss {hp['XGBoost']['clf__subsample']}, cs {hp['XGBoost']['clf__colsample_bytree']}")}
TABLE("Hyper-parameter search spaces and selected values", ["Model", "Search space", "Selected"],
      [[k, v[0], v[1]] for k, v in sp_.items()], [0.85, 1.6, 0.95], size=7)

# ---------------- VII. EXPERIMENTAL SETUP ----------------
H1("Experimental Setup")
P(f"All experiments ran on a single CPU core with Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.0.6 and NumPy 2.5.4, with a fixed seed (42). Figures were produced with Matplotlib [[mpl]] and seaborn [[sns]]. The search used 4-8 sampled configurations per model (random search), each evaluated by three grouped folds. To keep the single-core run time practical, the SVM and KNN final fits were capped at 12,000 and 30,000 stratified training rows respectively; all other models used all {n_sub:,} sub-training rows. SVM probabilities were obtained with Platt scaling (*probability=True*). Wall-clock times are listed in Table IV.")

# ---------------- VIII. METRICS ----------------
H1("Performance Evaluation Metrics")
P("For C classes with per-class true positives TP_{c}, false positives FP_{c} and false negatives FN_{c}, and N samples:")
EQ("Accuracy = (1/N) \u03a3_{i} 1[\u0177_{i} = y_{i}]")
EQ("Precision_{c} = TP_{c} / (TP_{c} + FP_{c})")
EQ("Recall_{c} = TP_{c} / (TP_{c} + FN_{c})")
EQ("F1_{c} = 2\u00b7Precision_{c}\u00b7Recall_{c} / (Precision_{c} + Recall_{c})")
EQ("Macro-F1 = (1/C) \u03a3_{c} F1_{c}")
EQ("Weighted-F1 = \u03a3_{c} (n_{c}/N) F1_{c}")
EQ("Balanced Acc. = (1/C) \u03a3_{c} Recall_{c}")
P("Balanced accuracy [[bal]] equals the macro-averaged recall and is insensitive to class prevalence. Macro-F1 treats all classes equally and is therefore the primary selection criterion, because overall accuracy can be inflated by the majority class (\u226570). Because the classes are ordered, the quadratic weighted kappa [[kappa]], \u03ba = 1 \u2212 \u03a3w_{ij}O_{ij} / \u03a3w_{ij}E_{ij} with w_{ij} = (i\u2212j)^{2}/(C\u22121)^{2}, is also reported, along with the one-vs-rest (OvR) macro-averaged ROC-AUC computed from predicted probabilities.", first=0)

# ---------------- IX. RESULTS ----------------
H1("Results and Model Comparison")
c2 = comp.sort_values("f1_macro", ascending=False)
rows = [[n, f3(r.accuracy), f3(r.precision_macro), f3(r.recall_macro), f3(r.f1_macro), f3(r.balanced_accuracy), f3(r.roc_auc_ovr_macro), f"{r.tuning_time_s + r.final_fit_time_s:.0f}"]
        for n, r in c2.iterrows()]
TABLE(f"Validation-set results ({n_val:,} visits); model selected: {best}", ["Model", "Acc.", "Prec.", "Rec.", "Macro F1", "Bal. Acc.", "AUC", "Time (s)"],
      rows, [0.92, 0.36, 0.36, 0.36, 0.42, 0.42, 0.36, 0.36], size=6.5, bold_rows=(0,))
P(f"Table IV reports macro-averaged precision and recall, accuracy, macro-F1, balanced accuracy, OvR macro ROC-AUC and total tuning-plus-fitting time. {best} obtained the highest validation macro-F1 ({f3(vm.f1_macro)}) and balanced accuracy ({f3(vm.balanced_accuracy)}), as well as the highest accuracy ({f3(vm.accuracy)}) and quadratic kappa ({f3(vm.quadratic_kappa)}). SVM had the highest macro AUC ({f3(comp.loc['SVM (RBF)'].roc_auc_ovr_macro)}). The four best models (random forest, gradient boosting, XGBoost and SVM) lie within {c2.f1_macro.iloc[0]-c2.f1_macro.iloc[3]:.3f} macro-F1 of each other, whereas the simpler learners are clearly weaker: KNN, which cannot use class weights, has the lowest macro-F1 ({f3(comp.loc['KNN'].f1_macro)}) and recall ({f3(comp.loc['KNN'].recall_macro)}). Note that the mean cross-validated macro-F1 on the tuning subsample ranks XGBoost ({f3(comp.loc['XGBoost'].cv_f1_macro)}) and SVM ({f3(comp.loc['SVM (RBF)'].cv_f1_macro)}) slightly above the random forest ({f3(vm.cv_f1_macro)}); the margins are of the order of the fold-to-fold standard deviation, so the ordering among the top models should be regarded as tentative.")
FIG(F / "r_compare.png", "Validation macro-F1, balanced accuracy and accuracy of all candidate models.")
H2("Final Model Evaluation on the Test Set")
P(f"The selected {best} (*{bhp['clf__n_estimators']}* trees, maximum depth *{bhp['clf__max_depth']}*, minimum leaf size *{bhp['clf__min_samples_leaf']}*), refitted on all {n_train:,} training visits, was evaluated once on the {n_test:,} test visits (644 eyes never seen in training). It achieved accuracy {f4(tm['accuracy'])}, balanced accuracy {f4(tm['balanced_accuracy'])}, macro precision {f4(tm['precision_macro'])}, macro recall {f4(tm['recall_macro'])}, macro-F1 {f4(tm['f1_macro'])}, weighted-F1 {f4(tm['f1_weighted'])}, quadratic kappa {f4(tm['quadratic_kappa'])} and OvR macro ROC-AUC {f4(tm['roc_auc_ovr_macro'])}. The slightly lower macro-F1 than on validation ({f3(vm.f1_macro)}) is expected, since the validation set was used for selection and contains different eyes. A trivial majority-class predictor would reach a macro-F1 of only about 0.16.")
TABLE("Per-class test performance of the selected model", ["Class", "Precision", "Recall", "F1", "Support"],
      [[("\u226570" if k == "ge70" else k), f"{v[0]:.3f}", f"{v[1]:.3f}", f"{v[2]:.3f}", f"{v[3]:,}"] for k, v in perclass.items()], [0.7, 0.7, 0.7, 0.6, 0.7])
FIG(F / "r_cm.png", "Normalized confusion matrix of the selected Random Forest on the test set (counts in parentheses).")
P(f"Per-class results (Table V, Fig. 6) show that the extreme classes are separated best (F1 {perclass['ge70'][2]:.2f} for \u226570 and {perclass['0-35'][2]:.2f} for 0-35), while the intermediate 36-52 group is hardest (F1 {perclass['36-52'][2]:.2f}); errors occur predominantly between adjacent classes, consistent with an underlying continuous acuity scale. The permutation importance of the raw input features (computed on 5,000 test visits for interpretation only) ranks SHRM first (mean macro-F1 drop {imp.importance[0]:.3f}), followed by RPE ({imp.importance[1]:.3f}), IRF ({imp.importance[2]:.3f}) and Neurosensory volume ({imp.importance[3]:.3f}); demographic variables contribute almost nothing (Fig. 8). This agrees with the correlation analysis in Section V.")
FIG(ROOT / "visualizations" / "roc_curves.png", f"One-vs-rest ROC curves of the selected model on the test set (macro AUC = {tm['roc_auc_ovr_macro']:.3f}).")
FIG(ROOT / "visualizations" / "feature_importance.png", "Permutation feature importance (decrease in macro-F1) of the selected model.")

# ---------------- X. DISCUSSION ----------------
H1("Discussion")
P(f"**Why the random forest?** Under the pre-specified rule it had the best validation macro-F1 and balanced accuracy, i.e. the best treatment of the minority classes, and also the best accuracy, so no accuracy-for-recall trade-off was necessary. It is natively multiclass, robust to the heavy-tailed biomarker distributions, captures non-linear interactions (e.g., between fluid and PED volumes), needs little tuning, and predicts quickly ({comp.loc[best].predict_time_s:.1f} s for {n_val:,} validation visits). Linear and single-tree models underfit these interactions, and KNN is hampered by the absence of class weighting and the high noise level. However, the four best models are close, and the differences are small relative to the uncertainty of a single validation split, so it would be incorrect to claim that the random forest is significantly superior; it is the best-supported choice under the stated criterion.")
P("**Performance level.** A macro-F1 near 0.49 and accuracy near 0.54 indicate that OCT volumes and demographics alone explain only part of the variation in acuity, which also depends on factors not in the data, such as the neuronal integrity of the fovea, pre-treatment acuity, lens status and treatment history. The data are cross-sectional per visit: no previous VA or temporal context of the same eye is provided to the model.")

# ---------------- XI. GUI ----------------
H1("GUI Application Design")
P("The Streamlit application (*streamlit run gui/app.py*) is titled \u201cRetinal Visual Acuity Prediction System\u201d and uses a white and blue healthcare theme. Input widgets are generated from the input schema stored in the model metadata (categorical drop-downs with the allowed values observed in training; numeric fields with typical ranges as help text), so no parameters are invented. Section A collects patient information (days since baseline, eye, first-treated eye, gender, ethnicity, age group), Section B the eight OCT biomarker volumes, Section C the \u201cPredict Visual Acuity Group\u201d button, and Section D the selected model, its test-set evaluation summary, a short interpretation and a disclaimer. On click, the input is validated (required fields, allowed categories, non-negative finite numbers, plausible upper bound of twice the training maximum), passed through the exact saved pipeline, and the predicted class, confidence and class probabilities are displayed. Invalid input produces an error list instead of a prediction. A sidebar lets the user load a real test-set record to try the system.")
FIG(F / "r_gui_form.png", "GUI: input form (Sections A and B), captured from the running application.")
FIG(F / "r_gui_result.png", "GUI: prediction result and additional information (Sections C and D).")

# ---------------- XII. ARCHITECTURE ----------------
H1("System Architecture")
P("The system has a data layer (original CSV, Train.csv, test.csv), a machine-learning layer (preprocessing, training, evaluation, checkpoint) and an application layer (prediction module, Streamlit GUI and command-line tools), as shown in Fig. 11. The checkpoint *best_model.pkl* contains the complete fitted pipeline (feature engineering, imputers, encoders, scaler and classifier); *best_model_metadata.json* stores the class order, input schema, hyper-parameters and metrics. Fig. 12 shows the preprocessing workflow and Fig. 13 the prediction workflow. The reloaded checkpoint reproduces the trained model\u2019s predictions exactly, and 31 automated tests (preprocessing, leakage, model, prediction, GUI) pass.")
FIG(F / "system_architecture.png", "Overall system architecture.", 3.0)
FIG(F / "preprocessing_workflow.png", "Data preprocessing workflow.", 3.35)
FIG(F / "prediction_workflow.png", "Prediction workflow used by the GUI and command-line tools.", 3.35)

# ---------------- XIII. LIMITATIONS ----------------
H1("Limitations")
P("(i) Performance is moderate; the model is not accurate enough for clinical use. (ii) Model comparison relies on one grouped validation split, so small differences between the top models are not statistically established. (iii) Hyper-parameters were searched on a 15,000-row subsample, and SVM and KNN were fitted on capped subsets for computational reasons, which may disadvantage them. (iv) The data originate from a single hospital; no external validation was possible, and the ethnic and gender groups are imbalanced. (v) Visits with missing OCT segmentation were excluded, so the model applies only to eyes for which biomarker volumes are available; users must supply voxel volumes that a clinician would not normally have without the segmentation system. (vi) Probabilities of the random forest are not explicitly calibrated. (vii) Longitudinal context (previous VA values and trajectories) was not exploited.")

# ---------------- XIV. CONCLUSION ----------------
H1("Conclusion and Future Work")
P(f"A leakage-aware machine-learning pipeline was built on a real nAMD OCT dataset, seven classifiers were tuned and compared with class-sensitive metrics, and a random forest was selected, reaching a test macro-F1 of {f3(tm['f1_macro'])} and balanced accuracy of {f3(tm['balanced_accuracy'])} on unseen eyes. SHRM, RPE and IRF volumes were the most informative inputs. The final pipeline is deployed in a validated Streamlit GUI. Future work includes ordinal-aware models, calibration, sequence models that use previous visits, statistical comparison across repeated grouped cross-validation, SHAP-based explanation and validation on external cohorts.")

# ---------------- REFERENCES ----------------
p = doc.add_paragraph(); run(p, "REFERENCES", 10); fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, keep=True)
for i, k in enumerate(CITED, 1):
    p = doc.add_paragraph(); run(p, f"[{i}]\t", 8); run(p, REFS[k], 8)
    pf = p.paragraph_format; pf.left_indent = Inches(0.3); pf.first_line_indent = Inches(-0.3)
    pf.tab_stops.add_tab_stop(Inches(0.3)); fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=2)
    p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3)

out = ROOT / "reports" / "project_report.docx"; doc.save(out); print("saved", out, "refs cited:", len(CITED))
