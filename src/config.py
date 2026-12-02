"""Central configuration: paths, column definitions and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
VIS_DIR = ROOT / "visualizations"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ORIGINAL_CSV = DATASET_DIR / "original_dataset.csv"
TRAIN_CSV = DATASET_DIR / "Train.csv"
TEST_CSV = DATASET_DIR / "test.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"
METADATA_PATH = MODELS_DIR / "best_model_metadata.json"

TARGET = "grouped_VA"
ID_COL = "ID"  # eye identifier -> used for grouped splitting and longitudinal feature computation

# Ordered from worst to best visual acuity (ETDRS letters). Index == encoded label.
CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]

BIOMARKERS = [
    "Neurosensory", "RPE", "IRF", "SRF", "SHRM",
    "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
]
CATEGORICAL = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity"]
AGE_COL = "grouped_age"
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]
TIME_COL = "DaysSinceBaseline"

# Raw model inputs (exactly what the GUI / predict.py ask for)
RAW_FEATURES = [TIME_COL, "Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity",
                AGE_COL] + BIOMARKERS

PIPELINE_FEATURES = [ID_COL] + RAW_FEATURES

RANDOM_STATE = 42
TEST_SIZE_FOLDS = 5   # 1 of 5 grouped folds -> 20 % test
VAL_SIZE_FOLDS = 5    # 1 of 5 grouped folds of the training part -> 20 % validation
