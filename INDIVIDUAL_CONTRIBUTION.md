# Individual Contribution Statement & AI Disclosure

> **Action required before submission:** Fill in both students' full names, university IDs, and verify every row matches your actual Git commits and work before submitting.

**Course:** Data Mining & Machine Learning — Semester Project  
**University:** An-Najah National University, Computer Engineering  
**Project:** Customer Churn ML Decision Support System  

---

## Team Members

- **Student 1:** `[Full Name]` — ID: `[Student ID]`
- **Student 2:** `[Full Name]` — ID: `[Student ID]`

---

## Contribution Matrix

| Component | Student 1 | Student 2 | Evidence / Files |
|---|---|---|---|
| Data Inspection & Cleaning | Primary | Review | `01_data_inspection.ipynb`, `02_data_preprocessing.ipynb` |
| Preprocessing & `StratifiedGroupKFold` Split | Primary | Review | `02_data_preprocessing.ipynb`, `X_train.csv`, `X_test.csv` |
| Random Forest Baseline, Tuning & Initial Threshold | Primary | Review | `02_data_preprocessing.ipynb`, legacy `*.pkl` |
| Feature Importance | Primary | Review | `feature_importance.csv` |
| Streamlit Application (`app.py`) | Primary | Co-contributor (bug fixes, matched pipeline, calibration/limitations UI) | `app.py`, `inspect_artifacts.py` |
| 6-Classifier + Dummy Baseline Comparison | Review | Primary | `src/run_experiments.py`, `results/tables/model_comparison_full.csv` |
| KNN From Scratch (NumPy) + Verification | Review | Primary | `src/knn_from_scratch.py`, `results/tables/knn_scratch_verification.*` |
| Raw vs Scaled Experiment | Review | Primary | `results/tables/exp1_raw_vs_scaled.csv`, `results/plots/raw_vs_scaled.png` |
| Feature Selection & PCA Experiment | Review | Primary | `results/tables/exp2_feature_selection_pca.csv`, `results/plots/feature_selection_pca_comparison.png` |
| Underfitting vs Overfitting & Multi-Model Tuning | Review | Primary | `results/tables/curve_*.csv`, `results/tables/exp3_hyperparameter_tuning.csv` |
| Cost-Sensitive Threshold & Calibration Check | Review | Primary | `results/tables/exp4_threshold_policies.csv`, `models/final_model_metadata.json` |
| Robustness Testing & Error Analysis | Review | Primary | `results/tables/exp5_robustness_*.csv`, `results/tables/error_analysis_*.csv` |
| Outlier Analysis & Documentation | Review | Primary | `results/tables/outlier_*.csv`, `DATA_DICTIONARY.md`, `EXPERIMENT_LOG.md` |
| Final Technical Report (6–10 pages) | Joint | Joint | `[Report PDF filename]` |
| Git Repository & Oral Defense Preparation | Joint | Joint | Repository commit history |

---

## AI-Assisted Work Disclosure

In accordance with course policy, we disclose the use of AI assistance:

- **Tool(s) used:** `[e.g., Antigravity AI coding assistant]`
- **Scope of assistance:** Structuring leak-free experiment pipelines (`src/run_experiments.py`), implementing and verifying the NumPy KNN module (`src/knn_from_scratch.py`), generating `03_experiments_and_analysis.ipynb`, updating `app.py`/`inspect_artifacts.py` to fix artifact path and threshold-matching bugs, and drafting documentation (`README.md`, `DATA_DICTIONARY.md`, `EXPERIMENT_LOG.md`).
- **Verification & Responsibility:** Every script, metric, table, plot, and model output was executed locally and inspected. Both team members confirm they understand, can reproduce, modify, and independently defend every submitted result during the practical defense.

---

## Signatures

- **Student 1:** `______________________` &nbsp;&nbsp; Date: `____ / ____ / 2026`
- **Student 2:** `______________________` &nbsp;&nbsp; Date: `____ / ____ / 2026`
