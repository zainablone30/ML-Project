import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def raw():
    from src.data_loader import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def clean(raw):
    from src.preprocessing import clean_dataset
    return clean_dataset(raw)[0]


@pytest.fixture(scope="session")
def good_record():
    return {"DaysSinceBaseline": 120, "Eye": "Right", "FirstTreatedEye": "Right", "Gender": "Female",
            "grouped_ethnicity": "White", "grouped_age": "70-79", "Neurosensory": 6200000.0,
            "RPE": 540000.0, "IRF": 100.0, "SRF": 400.0, "SHRM": 2800.0, "Drusenoid_PED": 23000.0,
            "Serous_PED": 0.0, "Fibrovascular_PED": 52000.0}
