# Customer Churn ML Decision Support System

**An-Najah National University | Computer Engineering**  
**Data Mining & Machine Learning — Semester Project**

A reproducible, leak-free decision-support system for predicting telecom customer churn using the **Iranian Churn Dataset (UCI ID 563)**.

---

## 1. Engineering Framing

- **Decision:** Prioritize at-risk telecom subscribers for proactive retention outreach.
- **Intended User:** Telecom customer retention analysts (human-in-the-loop review, not fully automated cancellation/billing actions).
- **Error Cost Asymmetry:**
  - **False Negative (FN):** Missing a true churner → lost future subscriber revenue (assumed **5×** cost of FP in the recommended policy; 3:1 and 10:1 sensitivity analyses are also reported).
  - **False Positive (FP):** Flagging a loyal customer → unnecessary retention offer / outreach cost (1× unit cost).
- **Dataset Source:** [Iranian Churn Dataset (UCI ID 563)](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) — 3,150 raw records × 14 columns; **2,850 unique records × 11 input features** after removing 300 exact duplicates and excluding `Status` and `Customer Value` (see [DATA_DICTIONARY.md](DATA_DICTIONARY.md)).

---

## 2. Project Structure

```text
Customer-Churn-ML/
├── app.py                               # Streamlit Decision Support UI (matched pipeline + limitations)
├── inspect_artifacts.py                 # Verifies saved models, pipelines, metadata, and dataset
├── requirements.txt                     # Pinned reproducible dependencies
├── DATA_DICTIONARY.md                   # Dataset source, feature schema, caveats, leakage justification
├── EXPERIMENT_LOG.md                    # Complete chronological log including unsuccessful trials
├── INDIVIDUAL_CONTRIBUTION.md           # Team contribution breakdown & AI-assisted disclosure template
├── 01_data_inspection.ipynb             # Initial EDA, missingness, duplicates, correlations, plots
├── 02_data_preprocessing.ipynb          # Cleaning, StratifiedGroupKFold split, initial baselines
├── 03_experiments_and_analysis.ipynb    # Executed notebook covering all controlled experiments
├── src/
│   ├── knn_from_scratch.py              # NumPy KNN implementation + sklearn verification
│   ├── run_experiments.py               # Leak-free master experiment runner (fixed seed=42)
│   └── build_notebook.py                # Generates & executes 03_experiments_and_analysis.ipynb
├── models/
│   ├── final_model_pipeline.pkl         # Matched CV-selected pipeline (StandardScaler + Tuned SVM)
│   └── final_model_metadata.json        # Matched thresholds, Brier scores & disclaimer
├── results/
│   ├── tables/                          # All CSV/JSON experiment tables
│   ├── plots/                           # All PNG figures
│   └── summary.json                     # Master run summary
├── iranian_churn_raw.csv                # Original untouched dataset
├── X_train.csv / y_train.csv            # StratifiedGroupKFold training split (2,280 rows)
├── X_test.csv / y_test.csv              # Untouched holdout test split (570 rows, 0 overlap)
├── X_train_scaled.csv / X_test_scaled.csv
└── [legacy *.pkl / *.json / *.csv]      # Preserved original artifacts from initial notebooks
```

---

## 3. Reproducing Everything from Scratch

```powershell
# 1. Create virtual environment & install pinned dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Verify NumPy KNN from scratch against scikit-learn
python src/knn_from_scratch.py

# 3. Run the complete leak-free experiment suite (generates models/, results/tables/, results/plots/)
python src/run_experiments.py

# 4. (Optional) Regenerate and execute the analysis notebook
python src/build_notebook.py

# 5. Inspect saved artifacts
python inspect_artifacts.py

# 6. Launch the Streamlit Decision Support App
streamlit run app.py
```

All random operations use `random_state = 42`. All preprocessing (scaling, median imputation, Winsorizing, feature selection, PCA) runs inside `sklearn.pipeline.Pipeline` fit strictly on CV training folds.

---

## 4. Headline Results

| Model / Experiment | Key Result |
|---|---|
| Dummy Baseline (`most_frequent`) | Test Acc `0.8439`, **F1 `0.0000`**, ROC-AUC `0.5000` |
| Raw vs Scaled — `KNN (k=5)` | CV F1 `0.3695` (Raw) → **`0.7998`** (Scaled, **+0.4304**) |
| Raw vs Scaled — `SVM (RBF)` | CV F1 `0.4266` (Raw) → **`0.6972`** (Scaled, **+0.2707**) |
| NumPy `KNNFromScratch` vs `sklearn` | **100%** agreement on all non-tie test samples across 12 configs; uniform prob diff `0.0` |
| Best CV-Selected Model (tuned) | **`SVM (RBF)`** (`C=10, gamma=0.2`): CV F1 **`0.8540 ± 0.0243`** (train-CV gap `0.0370`) |
| Final Threshold Policy (`t = 0.200`, Cost 5:1) | Test Recall **`0.8989`**, Precision `0.8163`, F1 **`0.8556`**, **FN cut 18 → 9** (**−36.4% cost** vs `t=0.50`) |
| Calibration Check | Brier Score: OOF `0.0363`, Test `0.0349` (UI displays explicit uncalibrated-score warning) |

Full tables and plots are available in `results/tables/`, `results/plots/`, and [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## 5. Known Limitations & Git Note

- **Legacy artifacts note:** Original root-level `.pkl` / `best_threshold.json` files are preserved for reference, but `app.py` prioritizes the newly verified `models/final_model_pipeline.pkl` + `models/final_model_metadata.json` pair (fixing the earlier untuned/tuned mismatch).
- **Git History:** Remember to commit all new scripts, notebooks, tables, and docs to the team's Git repository so the submission includes the full commit history.
- **Technical Report (6–10 pages):** Prepared jointly by the team using the generated tables in `results/tables/` and figures in `results/plots/`.
