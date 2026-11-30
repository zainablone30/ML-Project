# ML Project Commands

Run all commands from the project root:

```powershell
cd C:\Users\malik\Downloads\ML-Project-main\ML-Project-main
```

## 0. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

The saved model was trained with the package versions pinned in `requirements.txt`.

## 1. Train the Model (Full Run)

```bash
python -m src.train
```

This runs the complete pipeline:
- Loads and cleans the dataset
- Generates EDA visualizations
- Splits data by eye ID (no data leakage)
- Tunes 10 sklearn models + CatBoost with grouped cross-validation
- Selects the best model by repeated CV macro-F1
- Refits on all training data, evaluates on the held-out test set
- Saves model to `models/best_model.pkl` and metadata to `models/best_model_metadata.json`

**Output files:**
- `results/model_comparison.csv` -- accuracy, macro-F1, balanced accuracy, AUC for every model
- `results/cv_summary.csv` -- repeated cross-validation scores with significance tests
- `results/test_metrics.json` -- final test set metrics
- `results/test_classification_report.txt` -- per-class precision, recall, F1
- `visualizations/` -- confusion matrices, ROC curves, feature importance, CV score distributions

**Expected runtime:** 30-60 minutes depending on hardware.

### Quick Smoke Test

```bash
python -m src.train --quick --no-eda
```

Uses 3,000 rows for tuning, 1 CV repeat, 3 folds. Finishes in ~15 minutes. Good for verifying the pipeline works but metrics will be lower than a full run.

### Options

| Flag | Description |
|------|-------------|
| `--quick` | Small subsample, fewer CV repeats |
| `--no-eda` | Skip EDA figures (faster) |
| `--tune-rows N` | Rows for hyperparameter search (default 15000) |
| `--cv-repeats N` | Repeats of 5-fold grouped CV (default 3) |
| `--jobs N` | Parallel workers for CV, -1 = all cores (default -1) |

---

## 2. View Metrics After Training

### Test set metrics (JSON)

```bash
python -c "import json; m=json.load(open('results/test_metrics.json')); [print(f'{k}: {v:.4f}') for k,v in m.items() if k!='model']"
```

Shows: accuracy, balanced_accuracy, f1_macro, precision_macro, recall_macro, quadratic_kappa, roc_auc_ovr_macro, ordinal_mae

### Model comparison table

```bash
python -c "import pandas as pd; df=pd.read_csv('results/model_comparison.csv',index_col=0); print(df[['accuracy','f1_macro','balanced_accuracy','roc_auc_ovr_macro']].to_string())"
```

### Cross-validation summary

```bash
python -c "import pandas as pd; df=pd.read_csv('results/cv_summary.csv',index_col=0); print(df[['f1_macro','f1_macro_std','balanced_accuracy','accuracy']].to_string())"
```

### Per-class classification report

```bash
type results\test_classification_report.txt
```

---

## 3. Run the Web GUI

```bash
python gui.py
```

Open http://localhost:5000 in your browser.

The restored Flask interface is the primary GUI. It includes prediction, test-row loading, batch prediction, performance visualizations, and the project information page.

### Streamlit GUI (alternative)

```powershell
streamlit run gui/app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

Features:
- **Predict tab** -- enter patient biomarkers, get VA group prediction with probabilities
- **Test row loader** -- load any row from the test set or a random one to verify predictions
- **Batch tab** -- upload a CSV for batch predictions, download results
- **Performance tab** -- view model metrics and all visualizations
- **About tab** -- VA group definitions and model limitations

---

## 4. Predict on New / Unseen Data

### Single record (command line)

```bash
python -c "
from src.predict import predict_record
result = predict_record({
    'DaysSinceBaseline': 180,
    'Eye': 'Left', 'FirstTreatedEye': 'Left',
    'Gender': 'Male', 'grouped_ethnicity': 'White',
    'grouped_age': '70-79',
    'Neurosensory': 350.0, 'RPE': 25.0,
    'IRF': 5.2, 'SRF': 12.0, 'SHRM': 0.0,
    'Drusenoid_PED': 0.0, 'Serous_PED': 8.5,
    'Fibrovascular_PED': 3.1
})
print(result)
"
```

### Batch CSV

```bash
python -c "
import pandas as pd
from src.predict import predict_dataframe
df = pd.read_csv('your_data.csv')
out = predict_dataframe(df)
out.to_csv('predictions.csv', index=False)
print(out.head())
"
```

Required CSV columns: DaysSinceBaseline, Eye, FirstTreatedEye, Gender, grouped_ethnicity, grouped_age, Neurosensory, RPE, IRF, SRF, SHRM, Drusenoid_PED, Serous_PED, Fibrovascular_PED

Allowed age groups: `50-59`, `60-69`, `70-79`, and `ge80`.

---

## 5. Evaluate on a Specific Test Set

```bash
python -c "
import pandas as pd, numpy as np, json
from src.predict import load_model, prepare_longitudinal_features, CATBOOST_FEATURES
from src.preprocessing import encode_target
from src.evaluate import compute_metrics
from src.config import TARGET

test = pd.read_csv('dataset/test.csv')
model = load_model()
test_long = prepare_longitudinal_features(test)
X = test_long[CATBOOST_FEATURES].fillna(0)
y = encode_target(test_long[TARGET])
proba = model.predict_proba(X)
pred = proba.argmax(1)
m = compute_metrics(y, pred, proba)
for k, v in m.items():
    print(f'{k}: {v:.4f}')
"
```

---

## 6. Run Tests

```powershell
python -m pytest -q
```

This validates preprocessing, predictions, model artifacts, the Flask-compatible model path, and the Streamlit interface.
