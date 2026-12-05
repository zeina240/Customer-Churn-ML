
import joblib
import json
import pandas as pd
import os

BASE = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE, "models", "final_model.pkl")
)

preprocessor = joblib.load(
    os.path.join(BASE, "models", "preprocessor.pkl")
)

print("\n===== FINAL MODEL =====")
print("Model:", type(model).__name__)
print("Features:", getattr(model, "n_features_in_", "Unknown"))
print("Feature names:",
      getattr(model, "feature_names_in_", "Not available"))

print("\n===== PREPROCESSOR =====")
print("Type:", type(preprocessor).__name__)
print("Features:", getattr(preprocessor, "n_features_in_", "Unknown"))
print("Feature names:",
      getattr(preprocessor, "feature_names_in_", "Not available"))

print("\n===== PREPROCESSOR DETAILS =====")
if hasattr(preprocessor, "get_params"):
    print(preprocessor.get_params(deep=False))

if hasattr(preprocessor, "transformers_"):
    for name, transformer, columns in preprocessor.transformers_:
        print("\nTransformer:", name)
        print("Type:", type(transformer).__name__)
        print("Columns:", columns)

print("\n===== THRESHOLD =====")
with open(
    os.path.join(BASE, "models", "best_threshold.json"),
    "r"
) as f:
    print(json.load(f))

print("\n===== FEATURE IMPORTANCE =====")
path = os.path.join(BASE, "results", "feature_importance.csv")

if os.path.exists(path):
    df = pd.read_csv(path)
    print(df.head(20).to_string(index=False))
    print("Columns:", df.columns.tolist())

print("\n===== DATASET COLUMNS =====")
dataset_path = os.path.join(
    BASE, "dataset", "iranian_churn_raw.csv"
)

if os.path.exists(dataset_path):
    data = pd.read_csv(dataset_path)
    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())
    print("\nSample:")
    print(data.head(3).to_string(index=False))

print("\n===== INSPECTION COMPLETED =====")
