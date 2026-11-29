# Retinal Biomarker-Based Visual Acuity Group Classification Using Machine Learning

University Machine Learning project (CLO2). A complete, reproducible pipeline that predicts the
**Visual Acuity group (`grouped_VA`)** of an eye with neovascular AMD from OCT retinal biomarkers and
patient information, plus a Streamlit GUI and an IEEE-style report.

## 1. Project overview
* Real dataset: longitudinal OCT biomarker data (Moorfields AMD database), 169,716 rows x 16 columns, 3,359 eyes.
* Target `grouped_VA` (ETDRS letters): `0-35`, `36-52`, `53-69`, `ge70` (4 ordered classes, imbalanced).
* A majority-class baseline and eight classifiers compared: Logistic Regression, KNN, Decision Tree,
  Random Forest, SVM (RBF), Gradient Boosting, XGBoost and an Ordinal Random Forest (Frank & Hall).
  Selection: highest **mean macro-F1 over repeated grouped cross-validation** (3 x 5 folds, not accuracy).
* **Leakage control:** repeated visits of the same eye (`ID`) are never split across train / validation / test
  (`StratifiedGroupKFold`); all transformers are fitted on training data only; the test set is used once.

## 2. Problem statement
Given OCT biomarker volumes (Neurosensory, RPE, IRF, SRF, SHRM, Drusenoid/Serous/Fibrovascular PED), days since
baseline and demographics (eye, first treated eye, gender, ethnicity, age group), predict `grouped_VA`.

## 3. Dataset source
`dataset/original_dataset.csv` is the file `AMD_longitudinal_MEH_v4.csv` from the `Dataset.zip` supplied with the
assignment (the course Google Drive link). It is used **unmodified**; no data were synthesized. Column
descriptions are in `dataset/DATASET_README.md`. `Train.csv` / `test.csv` are generated from it by `train.py`.

## 4. Folder structure
```
Retinal_VA_Classification/
  dataset/            original_dataset.csv, Train.csv, test.csv, DATASET_README.md
  notebooks/          01_data_exploration ... 04_model_evaluation (executed, with outputs)
  src/                config, data_loader, preprocessing, feature_engineering, estimators, eda,
                      model_comparison, cross_validation, evaluate, train, test, predict, diagrams
  models/             best_model.pkl, best_model_metadata.json, preprocessing_pipeline.pkl
  visualizations/     all EDA / evaluation PNG figures (300 dpi)
  results/            model_comparison.csv, test_metrics.json, classification reports, predictions, logs
  gui/                app.py, components.py   (Streamlit)
  reports/            project_report.docx / .pdf, figures/ (diagrams, GUI screenshots), build scripts
  tests/              pytest suite (preprocessing, model, prediction, GUI)
  train.py  test.py  predict.py  requirements.txt  README.md  .gitignore
```

## 5. Technologies
Python 3.11+ (tested on 3.12), pandas, NumPy, SciPy, scikit-learn, XGBoost, Matplotlib, seaborn, Streamlit,
joblib, pytest, python-docx, Graphviz (only to regenerate diagrams).

## 6. Environment setup (Windows)
```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
(macOS/Linux: `source venv/bin/activate`.) Library versions are pinned because the model file is a
scikit-learn pickle and must be loaded with the same versions.

## 7. Dataset preparation and model training
```bat
python train.py
```
Loads `dataset/original_dataset.csv`, validates the target, cleans, creates the grouped stratified split, writes
`dataset/Train.csv` and `dataset/test.csv`, runs EDA, tunes all models, compares them on a validation split and with
repeated grouped cross-validation, selects the best by cross-validated macro-F1, refits it on the full training set, evaluates it once on the test set and saves the checkpoint, metadata,
metrics and figures. Takes about 20 minutes on a 20-thread machine (cross-validation runs in parallel;
use `--jobs` and `--cv-repeats` to change that). `python train.py --quick` is a fast smoke test
(do **not** use it for submission; it overwrites the model with a tiny one).

## 8. Model evaluation
```bat
python test.py
```
Loads `models/best_model.pkl` and `dataset/test.csv`, prints all metrics and the classification report, and saves
`results/test_predictions.csv`, `results/test_results_testpy.json` and `visualizations/confusion_matrix_test.png`.

## 9. Running the GUI
```bat
streamlit run gui/app.py
```
Run it from the project root so the theme in `.streamlit/config.toml` is applied. Opens http://localhost:8501.
* **Predict:** enter patient and biomarker values (or load a real record from `test.csv`) and click
  **Predict Visual Acuity Group**. A result is hidden as soon as any input changes.
* **Model performance:** cross-validated comparison, confusion matrix of every model, test-set figures.
* **Batch prediction:** upload a CSV; invalid rows are reported.

## 10. Making predictions from the command line
```bat
python predict.py --sample 3
python predict.py --json-file patient.json
python predict.py --csv dataset\test.csv --out results\batch_predictions.csv
```
Inputs are validated (required fields, allowed categories, non-negative numeric ranges); errors are listed and the
exit code is 2. Required fields: `DaysSinceBaseline, Eye, FirstTreatedEye, Gender, grouped_ethnicity, grouped_age,
Neurosensory, RPE, IRF, SRF, SHRM, Drusenoid_PED, Serous_PED, Fibrovascular_PED`.

## 11. Automated tests
```bat
pytest -v
```
41 tests: dataset/schema, cleaning, leakage (no eye overlap, scaler fitted on train only), missing values,
checkpoint loading and metadata consistency, input validation, CLI, and headless GUI tests.

## 12. Expected output files
`dataset/Train.csv`, `dataset/test.csv`, `models/best_model.pkl`, `models/best_model_metadata.json`,
`models/preprocessing_pipeline.pkl`, `results/model_comparison.csv`, `results/cv_summary.csv`,
`results/cv_fold_scores.csv`, `results/cv_confusion_matrices.csv`, `results/test_metrics.json`,
`visualizations/*.png` (target_distribution, missing_values, correlation_heatmap, feature_distributions,
confusion_matrix, classification_comparison, roc_curves, feature_importance, ...).

## 13. Results (from the actual run)
Selected model: **Random Forest** (200 trees, depth 12, min leaf 5). Test set (23,069 visits from 644 unseen eyes):
accuracy 0.541, balanced accuracy 0.494, macro-F1 0.487, weighted-F1 0.550, quadratic kappa 0.624,
OvR macro ROC-AUC 0.770.

Repeated grouped cross-validation (training data): Random Forest 0.482, Ordinal Random Forest 0.479,
XGBoost 0.478, Gradient Boosting 0.477, SVM 0.476, majority baseline 0.160 (macro-F1). The differences from
the Random Forest are not statistically clear (p > 0.05) for the Ordinal Random Forest, XGBoost and SVM.
See `results/cv_summary.csv`.

## 14. Regenerating the report
```bat
python reports\report_figures.py
python reports\build_report.py
```
(PDF: open `project_report.docx` in Word and export, or convert with LibreOffice.)

## Disclaimer
Academic machine-learning prototype. **Not** a medical device; not for diagnosis or treatment decisions.
