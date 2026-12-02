# Project Summary: Retinal Biomarker-Based Visual Acuity Classification

## 1. Problem Statement

Predict the **Visual Acuity group** (`grouped_VA`) of a patient's eye with neovascular AMD (wet age-related macular degeneration) using OCT retinal biomarker volumes and patient demographics.

**Target classes** (ETDRS letters, ordered worst to best):

| Class | Meaning |
|-------|---------|
| `0-35` | Severe vision loss |
| `36-52` | Moderate vision loss |
| `53-69` | Mild vision loss |
| `ge70` | Near-normal / normal vision |

---

## 2. Dataset

- **Source:** Moorfields Eye Hospital AMD longitudinal OCT database (`AMD_longitudinal_MEH_v4.csv`)
- **Published paper:** Moraes et al., *Ophthalmology Science* (2024)
- **Size:** ~169,716 rows, 16 columns, 3,359 unique eyes
- **Split:** 80% train (73,811 rows, ~2,715 eyes) / 20% test (23,069 rows, ~644 eyes)
- **Nature:** Longitudinal -- each eye has multiple visits over time

### Columns

| Column | Type | Description |
|--------|------|-------------|
| ID | Integer | Anonymous eye identifier (used for grouped splitting and longitudinal feature computation) |
| DaysSinceBaseline | Integer | Days since first injection for that eye |
| Eye | Categorical | Left or Right |
| FirstTreatedEye | Categorical | Which eye was treated first |
| Gender | Categorical | Male or Female |
| grouped_age | Categorical | 50-59, 60-69, 70-79, ge80 |
| grouped_ethnicity | Categorical | White, Black, Asian, Other or unknown |
| Neurosensory | Numeric | OCT voxel count -- neurosensory retina (NSR) |
| RPE | Numeric | OCT voxel count -- retinal pigment epithelium |
| IRF | Numeric | OCT voxel count -- intraretinal fluid |
| SRF | Numeric | OCT voxel count -- subretinal fluid |
| SHRM | Numeric | OCT voxel count -- subretinal hyperreflective material |
| Drusenoid_PED | Numeric | OCT voxel count -- drusen |
| Serous_PED | Numeric | OCT voxel count -- serous pigment epithelium detachment |
| Fibrovascular_PED | Numeric | OCT voxel count -- fibrovascular PED |
| **grouped_VA** | **Target** | **Visual acuity group (4 ordered classes)** |

---

## 3. Data Cleaning

Performed in `src/preprocessing.py` -- the `clean_dataset()` function:

| Step | What was done | Why |
|------|--------------|-----|
| 1 | Dropped rows where `grouped_VA` is missing | Cannot train without a label |
| 2 | Dropped rows where **all 8 biomarkers** are NaN | No retinal information; imputing everything would fabricate data |
| 3 | Removed exact duplicate rows | Duplicates add bias, not information |

### Handling remaining missing values (inside the pipeline, fitted on training data only):

| Feature type | Imputation strategy |
|-------------|---------------------|
| Numeric (biomarkers, DaysSinceBaseline) | **Median** imputation |
| Categorical (Eye, Gender, etc.) | **Most frequent** value imputation |

### Additional preprocessing:

| Step | Details |
|------|---------|
| Negative biomarkers | Clipped to 0 (volumes cannot be negative) |
| Numeric scaling | **StandardScaler** (mean=0, std=1) |
| Categorical encoding | **OneHotEncoding** (Eye, Gender, etc.) |
| Age group encoding | **OrdinalEncoding** (preserves order: 50-59 < 60-69 < 70-79 < ge80) |
| Biomarker transformation | **log1p** (`log(1+x)`) to reduce right-skew |

### No data leakage:

- **StratifiedGroupKFold** ensures the same eye (ID) never appears in both train and test
- All scalers/imputers fitted on **training data only**
- **PreviousVA was explicitly removed** -- it was `grouped_VA.shift(1)` (the target from the previous visit), which constitutes target leakage
- Verified by automated tests (`pytest`)

---

## 4. Feature Engineering

### Static engineered features (from raw biomarkers):

| Feature | Formula | Clinical rationale |
|---------|---------|-------------------|
| log_{biomarker} | `log(1 + biomarker)` | Raw voxel counts are extremely right-skewed |
| total_fluid | `IRF + SRF` | Total fluid burden in the retina |
| total_PED | `Drusenoid + Serous + Fibrovascular PED` | Total pigment epithelium detachment |
| fluid_ratio | `total_fluid / (Neurosensory + 1)` | Fluid relative to retinal thickness |

### Longitudinal features (computed from input data, NOT from the target):

| Feature | Computation | Clinical rationale |
|---------|-------------|-------------------|
| `visit_number` | `groupby(ID).cumcount() + 1` | Which visit this is (1st, 2nd, 3rd...) -- captures treatment duration |
| `days_change` | `groupby(ID).diff()` on DaysSinceBaseline | Time gap between visits -- irregular spacing matters |
| `total_fluid_change` | `groupby(ID).diff()` on total_fluid | Is fluid increasing or decreasing between visits? |
| `total_ped_change` | `groupby(ID).diff()` on total_PED | Is PED burden improving or worsening? |
| `fluid_ratio_change` | `groupby(ID).diff()` on fluid_ratio | Is the relative fluid load changing? |

These longitudinal features capture **temporal trends** -- how a patient's condition changes between visits. They are computed from input measurements (biomarkers + visit timing), never from the target variable. For the first visit of each eye, all change features default to 0.

---

## 5. Models Used

**10 classifiers** were trained and compared:

| # | Model | Type | CV macro-F1 | Test macro-F1 | Notes |
|---|-------|------|-------------|---------------|-------|
| 1 | **XGBoost** | Gradient Boosting | **0.485** | **0.483** | **Selected** by CV; balanced sample weights |
| 2 | Random Forest | Ensemble (bagging) | 0.481 | 0.494 | 300 trees, balanced class weights |
| 3 | Gradient Boosting | Gradient Boosting | 0.477 | 0.488 | Balanced sample weights |
| 4 | Ordinal Random Forest | Ordinal (Frank & Hall) | 0.474 | 0.482 | Respects class ordering |
| 5 | Decision Tree | Single tree | 0.453 | 0.462 | Balanced class weights |
| 6 | Logistic Regression | Linear | 0.452 | 0.466 | Balanced class weights |
| 7 | Histogram Gradient Boosting | Gradient Boosting | 0.453 | 0.465 | sklearn native |
| 8 | KNN | Instance-based | 0.414 | 0.427 | k-nearest neighbours |
| 9 | SVM (RBF) | Kernel method | 0.384 | 0.390 | Balanced class weights |
| 10 | Majority Baseline | Dummy | 0.160 | 0.160 | Always predicts most common class |

### Model selection rule:

Highest **mean macro-F1** over **repeated grouped cross-validation** (3 repeats x 5 folds). Macro-F1 was used instead of accuracy because the classes are imbalanced.

### Hyperparameter tuning:

- **Method:** `RandomizedSearchCV` with `StratifiedGroupKFold` (3-fold)
- **Tuning subset:** 15,000 stratified rows (for speed)
- **XGBoost best params:** subsample=0.7, n_estimators=150, max_depth=5, learning_rate=0.05, colsample_bytree=0.7
- **Final model** refitted on the **entire training set** after selection

---

## 6. Best Model Performance (XGBoost -- Test Set)

| Metric | Value | What it means |
|--------|-------|---------------|
| Accuracy | 53.3% | Fraction of correct predictions |
| Balanced Accuracy | 49.5% | Average per-class accuracy (handles imbalance) |
| Macro-F1 | 0.483 | Average F1 across all 4 classes |
| ROC-AUC (macro) | 0.772 | Discrimination ability (1.0 = perfect) |
| Quadratic Kappa | 0.617 | Agreement with true labels, penalizing distant errors |

### Why these numbers matter:

- **Majority baseline gets only 47.1% accuracy and 0.16 F1** -- our model is significantly better
- **ROC-AUC of 0.772** means the model ranks patients well even when the exact class boundary is missed
- **Quadratic Kappa of 0.617** ("substantial agreement") shows predictions are rarely far from the truth
- This is a **4-class ordinal problem with imbalanced classes** on real clinical data -- 53% accuracy with no target leakage is a meaningful result

---

## 7. Key Design Decisions

| Decision | Reason |
|----------|--------|
| Grouped splitting by eye ID | Same eye's visits are correlated; random split would leak information |
| Macro-F1 for selection (not accuracy) | Accuracy is dominated by the majority class; macro-F1 treats all classes equally |
| No PreviousVA as a feature | Using the target variable from the previous visit would be target leakage |
| No CatBoost | Removed to avoid dependency on PreviousVA and longitudinal target features |
| Longitudinal features from inputs only | visit_number, days_change, fluid/PED changes computed from biomarkers and timing, never from the target |
| Median imputation for numerics | Robust to outliers (biomarker distributions are heavily skewed) |
| log1p transform on biomarkers | Reduces extreme right-skew; makes distributions more symmetric |
| Pipeline object | All preprocessing + model in one object -- prevents train/test leakage |
| Repeated cross-validation | More reliable estimate of model performance than a single split |
| Balanced class weights | Prevents the model from always predicting the majority class |

---

## 8. Technologies

- **Python 3.11+** (tested on 3.14)
- **scikit-learn** -- preprocessing pipelines, model training, evaluation
- **XGBoost** -- gradient boosting classifier (best model)
- **pandas / NumPy** -- data manipulation
- **Matplotlib / seaborn** -- visualizations
- **Streamlit** -- interactive GUI
- **pytest** -- automated testing

---

## 9. How to Run

```bash
# Setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Train all models
python -m src.train

# Evaluate on test set
python -m src.test

# Launch GUI
streamlit run gui/app.py

# Run tests
pytest -v
```

---

## 10. Project Structure

```
ML-Project/
  dataset/            original CSV, Train.csv, test.csv
  src/                all source modules (config, preprocessing, feature engineering, training, evaluation)
  models/             saved model checkpoint (.pkl) and metadata
  visualizations/     all charts and confusion matrices
  results/            metrics, comparison tables, predictions
  gui/                Streamlit web interface
  reports/            IEEE-style project report
  tests/              automated tests
```

---

## 11. How to Answer Viva Questions

### "Accuracy kese achieve ki?"
XGBoost achieved 53.3% accuracy and 0.483 macro-F1 on the test set. We used 10 models, tuned hyperparameters with RandomizedSearchCV, and selected the best model via repeated grouped cross-validation on macro-F1. We also engineered longitudinal features (visit_number, days_change, fluid/PED changes) from input data to capture temporal trends. No target leakage -- PreviousVA was removed because it was the target from the previous visit.

### "Data clean kesay kiya?"
Three steps: (1) dropped rows with missing target, (2) dropped rows where all 8 biomarkers are missing, (3) removed duplicates. Remaining missing values are imputed inside the pipeline (median for numeric, most frequent for categorical), fitted on training data only. Negative biomarker values clipped to 0.

### "PreviousVA kyun nahi use kiya?"
PreviousVA was computed as `grouped_VA.shift(1)` -- the target variable from the previous visit. Using it as a feature is **target leakage**: in a real clinical setting, you would not have a pre-classified VA group from the previous visit. We identified this and removed it. Our longitudinal features (fluid_change, PED_change, etc.) capture temporal trends from input measurements instead.

### "Longitudinal features kya hain?"
Since each eye has multiple visits over time, we compute how biomarkers change between visits: is the fluid increasing or decreasing? How many visits has this eye had? These are computed using `groupby(ID).diff()` on the input columns (biomarkers and visit timing), never from the target variable. This gives the model temporal context without any leakage.

### "Models kon kon sey use kiye?"
10 models: Majority Baseline, Logistic Regression, KNN, Decision Tree, Random Forest, SVM (RBF), Gradient Boosting, XGBoost, Ordinal Random Forest, and Histogram Gradient Boosting. XGBoost won with the highest cross-validated macro-F1 (0.485).

### "XGBoost kya hai?"
XGBoost (Extreme Gradient Boosting) builds many small decision trees sequentially -- each new tree corrects the mistakes of the previous ones. It uses gradient descent to minimize the loss function. It is fast, handles missing values, and has regularization (L1/L2) to prevent overfitting.

### "Dataset dikhao"
169,716 rows, 16 columns, 3,359 unique eyes from Moorfields Eye Hospital. 8 OCT biomarker volumes + demographics. Target is grouped_VA (4 ordered classes of visual acuity in ETDRS letters).

### "Cleaned hai ya nah?"
Yes -- missing targets dropped, all-missing-biomarker rows dropped, duplicates removed, remaining NAs imputed, negative values clipped, all verified by automated tests. No data leakage between train and test -- same eye never appears in both sets.

### "Data leakage kya hoti hai?"
Data leakage means the model accidentally sees test-set information during training. We prevent this in three ways: (1) StratifiedGroupKFold ensures the same eye never appears in both train and test, (2) all preprocessing (scaling, imputation) is fitted on training data only via sklearn Pipeline, (3) PreviousVA (which was the target from a previous visit) was identified and removed.

### "Class imbalance kese handle ki?"
Using `class_weight="balanced"` which gives higher weight to minority classes during training. Combined with macro-F1 as the selection metric, which treats all 4 classes equally regardless of their frequency.
