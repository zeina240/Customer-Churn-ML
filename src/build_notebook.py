"""Generate and execute 03_experiments_and_analysis.ipynb showcasing all completed experiments."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = PROJECT_ROOT / "03_experiments_and_analysis.ipynb"


def build_nb() -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            "# 03 — Complete Experiments, From-Scratch KNN & Robustness Analysis\n"
            "\n"
            "This notebook presents and reproduces the remaining project requirements for the "
            "**Customer Churn ML Decision Support System** (Iranian Churn Dataset, UCI ID 563):\n"
            "1. Data integrity & leakage verification (`StratifiedGroupKFold`, 0 overlapping feature groups).\n"
            "2. **Outlier Analysis** (IQR & Z-score + train-fit capping vs keeping comparison).\n"
            "3. **6 Classifiers vs Simple Baseline** (`DummyClassifier`, Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, SVM).\n"
            "4. **NumPy KNN From Scratch** verified directly against `sklearn.neighbors.KNeighborsClassifier`.\n"
            "5. **Experiment 1:** Raw vs Scaled features for distance-based models.\n"
            "6. **Experiment 2:** All Features vs Feature Selection vs PCA.\n"
            "7. **Experiment 3:** Hyperparameter Tuning & Underfitting vs Overfitting curves.\n"
            "8. **Experiment 4:** Threshold Selection with Error Costs & Calibration Check.\n"
            "9. **Experiment 5:** Robustness Testing (missing values, Gaussian noise, distribution shift) & Error Analysis."
        ),
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "from IPython.display import Image, display\n"
            "\n"
            "ROOT = Path.cwd()\n"
            "TABLES = ROOT / 'results' / 'tables'\n"
            "PLOTS = ROOT / 'results' / 'plots'\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.width', 140)\n"
            "\n"
            "with (TABLES / 'data_integrity_summary.json').open('r', encoding='utf-8') as f:\n"
            "    integrity = json.load(f)\n"
            "print(json.dumps(integrity, indent=2))"
        ),
        new_markdown_cell(
            "## 1. Outlier Analysis (Continuous vs Binary/Ordinal & Train-Fit Capping Comparison)"
        ),
        new_code_cell(
            "out_df = pd.read_csv(TABLES / 'outlier_analysis.csv')\n"
            "display(out_df[['Feature','Type','Train_Min','Train_Q1','Train_Median','Train_Q3','Train_Max','Train_IQR_Outliers','Train_IQR_Pct','Train_Z3_Outliers','Churn_Rate_In_Bounds','Churn_Rate_Outliers']])\n"
            "display(Image(filename=str(PLOTS / 'outlier_boxplots.png')))\n"
            "cap_df = pd.read_csv(TABLES / 'outlier_capping_comparison.csv')\n"
            "display(cap_df.pivot(index='Model', columns='Strategy', values='CV_F1_mean').round(4))\n"
            "display(Image(filename=str(PLOTS / 'outlier_capping_comparison.png')))"
        ),
        new_markdown_cell(
            "## 2. Six Classifiers vs Simple Baseline (5-Fold StratifiedGroupKFold CV + Untouched Test Set)"
        ),
        new_code_cell(
            "comp_df = pd.read_csv(TABLES / 'model_comparison_full.csv')\n"
            "display(comp_df)\n"
            "display(Image(filename=str(PLOTS / 'model_comparison_cv.png')))\n"
            "display(Image(filename=str(PLOTS / 'confusion_matrices_all_models.png')))\n"
            "display(Image(filename=str(PLOTS / 'roc_curves_comparison.png')))\n"
            "display(Image(filename=str(PLOTS / 'pr_curves_comparison.png')))"
        ),
        new_markdown_cell(
            "## 3. KNN From Scratch (NumPy) — Verified Against scikit-learn\n"
            "Implementation lives in `src/knn_from_scratch.py`."
        ),
        new_code_cell(
            "knn_ver = pd.read_csv(TABLES / 'knn_scratch_verification.csv')\n"
            "display(knn_ver)\n"
            "with (TABLES / 'knn_scratch_verification.json').open('r', encoding='utf-8') as f:\n"
            "    knn_meta = json.load(f)\n"
            "print('All non-tie checks passed:', knn_meta['all_non_tie_checks_passed'])\n"
            "print('Synthetic exact match    :', knn_meta['synthetic_exact_match'])\n"
            "print('\\nSmall Hand-Traceable Example (k=3, uniform):')\n"
            "print(json.dumps(knn_meta['hand_trace_example'], indent=2))"
        ),
        new_markdown_cell(
            "## 4. Experiment 1 — Raw vs Scaled Features"
        ),
        new_code_cell(
            "print('Feature Scale Ranges (explains dominance of large-scale features in Euclidean distance):')\n"
            "display(pd.read_csv(TABLES / 'feature_scale_ranges.csv'))\n"
            "exp1 = pd.read_csv(TABLES / 'exp1_raw_vs_scaled.csv')\n"
            "display(exp1)\n"
            "display(Image(filename=str(PLOTS / 'raw_vs_scaled.png')))"
        ),
        new_markdown_cell(
            "## 5. Experiment 2 — Feature Selection & PCA vs All Features"
        ),
        new_code_cell(
            "print('Feature Rankings (computed strictly on X_train):')\n"
            "display(pd.read_csv(TABLES / 'feature_rankings_train_only.csv'))\n"
            "display(Image(filename=str(PLOTS / 'feature_importance_methods.png')))\n"
            "print('PCA Explained Variance:')\n"
            "display(pd.read_csv(TABLES / 'pca_explained_variance.csv'))\n"
            "display(Image(filename=str(PLOTS / 'pca_explained_variance.png')))\n"
            "exp2 = pd.read_csv(TABLES / 'exp2_feature_selection_pca.csv')\n"
            "display(exp2.pivot(index='Feature_Set', columns='Model', values='CV_F1_mean').round(4))\n"
            "display(Image(filename=str(PLOTS / 'feature_selection_pca_comparison.png')))"
        ),
        new_markdown_cell(
            "## 6. Experiment 3 — Hyperparameter Tuning & Underfitting vs Overfitting"
        ),
        new_code_cell(
            "tuning_df = pd.read_csv(TABLES / 'exp3_hyperparameter_tuning.csv')\n"
            "display(tuning_df)\n"
            "for lbl, fname, img in [\n"
            "    ('KNN Complexity Curve', 'curve_knn_k.csv', 'underfit_overfit_knn.png'),\n"
            "    ('Decision Tree Complexity Curve', 'curve_decision_tree_depth.csv', 'underfit_overfit_dt.png'),\n"
            "    ('Random Forest Complexity Curve', 'curve_random_forest_depth.csv', 'underfit_overfit_rf.png'),\n"
            "    ('Logistic Regression Regularization Curve', 'curve_logreg_c.csv', 'underfit_overfit_logreg.png'),\n"
            "]:\n"
            "    print(f'\\n--- {lbl} ---')\n"
            "    display(pd.read_csv(TABLES / fname))\n"
            "    display(Image(filename=str(PLOTS / img)))"
        ),
        new_markdown_cell(
            "## 7. Experiment 4 — Cost-Sensitive Threshold Selection & Calibration Check"
        ),
        new_code_cell(
            "with (ROOT / 'models' / 'final_model_metadata.json').open('r', encoding='utf-8') as f:\n"
            "    meta = json.load(f)\n"
            "print(json.dumps(meta, indent=2))\n"
            "display(pd.read_csv(TABLES / 'exp4_threshold_policies.csv'))\n"
            "display(Image(filename=str(PLOTS / 'threshold_f1_cost_analysis.png')))\n"
            "display(Image(filename=str(PLOTS / 'final_model_confusion_matrix.png')))\n"
            "display(Image(filename=str(PLOTS / 'calibration_curve.png')))"
        ),
        new_markdown_cell(
            "## 8. Experiment 5 — Robustness Testing & Error / Failure-Case Analysis"
        ),
        new_code_cell(
            "print('Missing Values (MCAR, imputed with training medians):')\n"
            "display(pd.read_csv(TABLES / 'exp5_robustness_missing.csv'))\n"
            "print('\\nGaussian Noise (continuous features, sigma * train_std):')\n"
            "display(pd.read_csv(TABLES / 'exp5_robustness_noise.csv'))\n"
            "display(Image(filename=str(PLOTS / 'robustness_missing_and_noise.png')))\n"
            "print('\\nDistribution Shift Scenarios:')\n"
            "display(pd.read_csv(TABLES / 'exp5_robustness_shift.csv'))\n"
            "display(Image(filename=str(PLOTS / 'robustness_distribution_shift.png')))\n"
            "print('\\nError Profile by Outcome (TN, FP, FN, TP):')\n"
            "display(pd.read_csv(TABLES / 'error_analysis_by_outcome.csv'))\n"
            "print('\\nSubgroup Error Rates:')\n"
            "display(pd.read_csv(TABLES / 'error_analysis_subgroups.csv'))\n"
            "display(Image(filename=str(PLOTS / 'error_analysis_breakdown.png')))\n"
            "print('\\nWorst Mistakes (Top 10 High-Confidence FP & Top 10 Low-Score FN):')\n"
            "display(pd.read_csv(TABLES / 'error_analysis_worst_cases.csv'))"
        ),
        new_markdown_cell(
            "## 9. Live Quick Verification of `KNNFromScratch` (Interactive Demo for Defense)"
        ),
        new_code_cell(
            "import sys\n"
            "sys.path.insert(0, str(ROOT / 'src'))\n"
            "from knn_from_scratch import KNNFromScratch\n"
            "from sklearn.neighbors import KNeighborsClassifier\n"
            "\n"
            "X_tr_s = pd.read_csv(ROOT / 'X_train_scaled.csv').to_numpy()\n"
            "X_te_s = pd.read_csv(ROOT / 'X_test_scaled.csv').to_numpy()\n"
            "y_tr = pd.read_csv(ROOT / 'y_train.csv')['Churn'].to_numpy()\n"
            "y_te = pd.read_csv(ROOT / 'y_test.csv')['Churn'].to_numpy()\n"
            "\n"
            "scratch = KNNFromScratch(n_neighbors=5, weights='uniform').fit(X_tr_s, y_tr)\n"
            "skl = KNeighborsClassifier(n_neighbors=5, weights='uniform', algorithm='brute').fit(X_tr_s, y_tr)\n"
            "\n"
            "print('Scratch test accuracy:', round(scratch.score(X_te_s, y_te), 4))\n"
            "print('sklearn test accuracy:', round(skl.score(X_te_s, y_te), 4))\n"
            "print('\\nSingle-sample manual trace (test row #0):')\n"
            "print(json.dumps(scratch.explain_prediction(X_te_s[0]), indent=2))"
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def main() -> None:
    nb = build_nb()
    with OUT_NB.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_ROOT)}})
    client.execute()

    with OUT_NB.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print(f"[OK] Executed and saved {OUT_NB}")


if __name__ == "__main__":
    main()
