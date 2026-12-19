"""Inspect saved model, pipeline, preprocessor, threshold, and dataset artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent


def _resolve(*candidates: str) -> Path | None:
    for rel in candidates:
        p = BASE / rel
        if p.exists():
            return p
    return None


def main() -> None:
    print("===== ARTIFACT INSPECTION =====")

    # 1. Verified matched pipeline (new)
    pipe_path = _resolve("models/final_model_pipeline.pkl")
    if pipe_path:
        pipe = joblib.load(pipe_path)
        print(f"\n[VERIFIED PIPELINE] {pipe_path.relative_to(BASE)}")
        print("Type:", type(pipe).__name__)
        if hasattr(pipe, "named_steps"):
            print("Steps:", list(pipe.named_steps.keys()))
            clf = pipe.named_steps.get("clf", pipe)
            print("Estimator:", type(clf).__name__)
            print("Params:", clf.get_params())
    else:
        print("\n[VERIFIED PIPELINE] Not yet generated (run src/run_experiments.py).")

    meta_path = _resolve("models/final_model_metadata.json")
    if meta_path:
        print(f"\n[MATCHED METADATA] {meta_path.relative_to(BASE)}")
        with meta_path.open("r", encoding="utf-8") as f:
            print(json.dumps(json.load(f), indent=2))

    # 2. Legacy flat artifacts (preserved untouched)
    for label, cands in [
        ("LEGACY FINAL MODEL", ("models/final_model.pkl", "final_model.pkl")),
        ("LEGACY BASELINE RF", ("models/baseline_random_forest.pkl", "baseline_random_forest.pkl")),
        ("LEGACY TUNED RF", ("models/best_random_forest.pkl", "best_random_forest.pkl")),
        ("LEGACY PREPROCESSOR", ("models/preprocessor.pkl", "preprocessor.pkl")),
    ]:
        p = _resolve(*cands)
        if p:
            try:
                obj = joblib.load(p)
                print(f"\n[{label}] {p.relative_to(BASE)} -> {type(obj).__name__} (n_features_in_={getattr(obj, 'n_features_in_', 'Unknown')})")
            except Exception as exc:
                print(
                    f"\n[{label}] {p.relative_to(BASE)} -> Could not unpickle under current scikit-learn "
                    f"({type(exc).__name__}: {exc}). Legacy artifact was saved with an older scikit-learn version (1.9.1)."
                )

    thr_path = _resolve("models/best_threshold.json", "best_threshold.json")
    if thr_path:
        with thr_path.open("r", encoding="utf-8") as f:
            print(f"\n[LEGACY THRESHOLD] {thr_path.relative_to(BASE)} -> {json.load(f)}")

    fi_path = _resolve("results/feature_importance.csv", "feature_importance.csv")
    if fi_path:
        df = pd.read_csv(fi_path)
        print(f"\n[LEGACY FEATURE IMPORTANCE] {fi_path.relative_to(BASE)}")
        print(df.to_string(index=False))

    ds_path = _resolve("dataset/iranian_churn_raw.csv", "iranian_churn_raw.csv")
    if ds_path:
        data = pd.read_csv(ds_path)
        print(f"\n[RAW DATASET] {ds_path.relative_to(BASE)} -> shape={data.shape}")
        print("Columns:", data.columns.tolist())

    print("\n===== INSPECTION COMPLETED =====")


if __name__ == "__main__":
    main()
