"""Demo: score shopping sessions with the trained model.

    python -m src.predict                                # scores examples/sample_sessions.csv
    python -m src.predict --csv my_sessions.csv          # any CSV with the 17 input columns
    python -m src.predict --threshold 0.5                # override the tuned threshold
"""
import argparse

import joblib
import pandas as pd

from . import config


def score(df, bundle, threshold=None):
    thr = bundle["threshold"] if threshold is None else threshold
    X = df[bundle["feature_columns"]].copy()  # raw rows; the pipeline cleans them
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "purchase_probability": proba.round(3),
        "prediction": ["BUY" if p >= thr else "no buy" for p in proba],
    }, index=df.index)
    return out, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.EXAMPLES_DIR / "sample_sessions.csv"))
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    bundle = joblib.load(config.MODELS_DIR / "final_model.joblib")
    df = pd.read_csv(args.csv)
    out, thr = score(df, bundle, args.threshold)

    show = ["session_id"] if "session_id" in df else []
    show += ["Month", "VisitorType", "ProductRelated", "PageValues", "ExitRates"]
    result = pd.concat([df[show], out], axis=1)
    if config.TARGET in df:
        result["actual"] = df[config.TARGET].astype(str).str.upper().map(
            {"TRUE": "bought", "FALSE": "no buy"})
    print(f"Model: {bundle['label']}   decision threshold: {thr:.2f}\n")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
