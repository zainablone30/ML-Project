"""Command-line prediction.

Examples (Windows cmd / PowerShell):
  python predict.py --sample 3
  python predict.py --json "{\"DaysSinceBaseline\": 120, \"Eye\": \"Right\", \"FirstTreatedEye\": \"Right\", \"Gender\": \"Female\", \"grouped_ethnicity\": \"White\", \"grouped_age\": \"70-79\", \"Neurosensory\": 6200000, \"RPE\": 540000, \"IRF\": 100, \"SRF\": 400, \"SHRM\": 2800, \"Drusenoid_PED\": 23000, \"Serous_PED\": 0, \"Fibrovascular_PED\": 52000}"
  python predict.py --json-file patient.json
  python predict.py --csv dataset/test.csv --out results/batch_predictions.csv
"""
import argparse
import json
import sys

import pandas as pd

from src.config import RAW_FEATURES, TARGET, TEST_CSV
from src.predict import load_metadata, predict_dataframe, predict_record


def main():
    ap = argparse.ArgumentParser(description="Predict grouped_VA for patient/retinal inputs")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--json", help="patient record as a JSON string")
    g.add_argument("--json-file", help="path to a JSON file with one patient record")
    g.add_argument("--csv", help="CSV with the raw feature columns (batch prediction)")
    g.add_argument("--sample", type=int, help="use row N of dataset/test.csv as the input")
    ap.add_argument("--out", help="output CSV for --csv mode")
    a = ap.parse_args()
    meta = load_metadata()
    if a.csv:
        df = pd.read_csv(a.csv)
        res = predict_dataframe(df, metadata=meta)
        if a.out:
            res.to_csv(a.out, index=False)
            print(f"Saved {len(res)} predictions to {a.out}")
        else:
            print(res.head(20).to_string())
        return 0
    if a.json:
        rec = json.loads(a.json)
    elif a.json_file:
        rec = json.load(open(a.json_file))
    elif a.sample is not None:
        row = pd.read_csv(TEST_CSV).iloc[a.sample]
        rec = {f: (None if pd.isna(row[f]) else row[f]) for f in RAW_FEATURES}
        rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
        print(f"Input (test.csv row {a.sample}); true {TARGET} = {row[TARGET]}")
    else:
        ap.error("provide --json, --json-file, --csv or --sample")
    try:
        r = predict_record(rec, metadata=meta)
    except ValueError as e:
        print("INVALID INPUT:\n" + str(e), file=sys.stderr)
        return 2
    print(f"Model: {meta['model_name']}")
    print(f"Predicted {TARGET}: {r['predicted_class']}  (confidence {r['confidence']:.1%})")
    for c, p in r["probabilities"].items():
        print(f"  {c:>6s}: {p:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
