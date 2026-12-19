"""
Master reproducible, leak-free experiment suite for the Customer Churn ML
Decision Support System (Iranian Churn Dataset, UCI ID 563).

All preprocessing (scaling, imputation, Winsorizing, feature selection, PCA)
is fit strictly inside CV training folds using sklearn Pipelines with
StratifiedGroupKFold (grouping identical feature rows so zero duplicates cross
train/validation or train/test boundaries).

The untouched holdout test set (X_test.csv, y_test.csv) is evaluated only after
model selection, hyperparameter tuning, and threshold optimization are complete.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Allow importing sibling module knn_from_scratch
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from knn_from_scratch import verify_against_sklearn

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
MODELS_DIR = PROJECT_ROOT / "models"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

BINARY_COLS = ["Complains", "Tariff Plan"]
ORDINAL_COLS = ["Age Group", "Charge  Amount"]
CONTINUOUS_COLS = [
    "Call  Failure",
    "Subscription  Length",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age",
]


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Clip continuous columns to [Q1 - factor*IQR, Q3 + factor*IQR] fit on train only."""

    def __init__(self, columns: list[str] | None = None, factor: float = 1.5) -> None:
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        cols = self.columns if self.columns is not None else list(df.columns)
        self.cols_ = [c for c in cols if c in df.columns]
        self.bounds_ = {}
        for c in self.cols_:
            q1 = df[c].quantile(0.25)
            q3 = df[c].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[c] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for c, (lo, hi) in self.bounds_.items():
            df[c] = df[c].clip(lower=lo, upper=hi)
        return df


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip continuous columns to [lower_q, upper_q] quantiles fit on train only."""

    def __init__(
        self,
        columns: list[str] | None = None,
        lower_q: float = 0.01,
        upper_q: float = 0.99,
    ) -> None:
        self.columns = columns
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        cols = self.columns if self.columns is not None else list(df.columns)
        self.cols_ = [c for c in cols if c in df.columns]
        self.bounds_ = {}
        for c in self.cols_:
            self.bounds_[c] = (df[c].quantile(self.lower_q), df[c].quantile(self.upper_q))
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for c, (lo, hi) in self.bounds_.items():
            df[c] = df[c].clip(lower=lo, upper=hi)
        return df


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    """Compute standardized binary classification metrics."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_score)) > 1 else 0.5,
        "PR_AUC": float(average_precision_score(y_true, y_score)) if len(np.unique(y_score)) > 1 else float(np.mean(y_true)),
    }


def get_continuous_scores(estimator, X) -> np.ndarray:
    """Return continuous positive-class score for ROC-AUC/PR-AUC."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return np.zeros(len(X), dtype=np.float64)
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X).astype(np.float64)


def run_cv_eval(estimator, X, y, cv, groups) -> dict[str, float]:
    """Evaluate estimator via StratifiedGroupKFold returning mean and std."""
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    res = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        groups=groups,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )
    out: dict[str, float] = {}
    for k in scoring:
        out[f"CV_{k}_mean"] = float(np.mean(res[f"test_{k}"]))
        out[f"CV_{k}_std"] = float(np.std(res[f"test_{k}"]))
        out[f"Train_{k}_mean"] = float(np.mean(res[f"train_{k}"]))
    return out


def make_cv() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def mi_score_func(X, y):
    """Top-level picklable wrapper for reproducible mutual information scoring."""
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


def load_and_verify_data():
    """Load raw dataset and untouched train/test split, asserting zero leakage."""
    raw = pd.read_csv(PROJECT_ROOT / "iranian_churn_raw.csv")
    X_train = pd.read_csv(PROJECT_ROOT / "X_train.csv")
    X_test = pd.read_csv(PROJECT_ROOT / "X_test.csv")
    y_train = pd.read_csv(PROJECT_ROOT / "y_train.csv")["Churn"]
    y_test = pd.read_csv(PROJECT_ROOT / "y_test.csv")["Churn"]

    groups_train = pd.util.hash_pandas_object(X_train, index=False)
    groups_test = pd.util.hash_pandas_object(X_test, index=False)
    overlap = len(set(groups_train) & set(groups_test))
    assert overlap == 0, f"Leakage detected! {overlap} overlapping feature rows between train and test."

    # Verify saved X_train_scaled matches StandardScaler fit on X_train
    X_train_scaled_saved = pd.read_csv(PROJECT_ROOT / "X_train_scaled.csv").to_numpy()
    scaler = StandardScaler().fit(X_train)
    assert np.allclose(X_train_scaled_saved, scaler.transform(X_train), atol=1e-8), (
        "Saved X_train_scaled.csv does not match StandardScaler fit on X_train.csv!"
    )

    # Raw duplicate & conflict stats
    feat_cols_raw = [c for c in raw.columns if c != "Churn"]
    exact_dups = int(raw.duplicated().sum())
    dedup = raw.drop_duplicates().reset_index(drop=True)
    dup_feat_mask = raw.duplicated(subset=feat_cols_raw, keep=False)
    conflict_groups = int(
        (raw[dup_feat_mask].groupby(feat_cols_raw)["Churn"].nunique() > 1).sum()
    )

    # Age vs Age Group redundancy check
    age_mapping = raw.groupby("Age Group")["Age"].unique().apply(list).to_dict()
    is_age_one_to_one = all(len(v) == 1 for v in age_mapping.values())

    # Check if any test sample matches a feature row inside conflicting groups on 11 features
    model_cols = list(X_train.columns)
    dedup_dup_feat = dedup[dedup.duplicated(subset=model_cols, keep=False)]
    model_conflict_groups = int(
        (dedup_dup_feat.groupby(model_cols)["Churn"].nunique() > 1).sum()
    )

    integrity = {
        "raw_rows": int(len(raw)),
        "raw_cols": int(raw.shape[1]),
        "missing_values": int(raw.isnull().sum().sum()),
        "exact_duplicates_removed": exact_dups,
        "cleaned_rows": int(len(dedup)),
        "model_features": int(X_train.shape[1]),
        "feature_names": model_cols,
        "dropped_columns": ["Status", "Customer Value"],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "overlapping_feature_groups_train_test": overlap,
        "conflicting_label_groups_raw_13_features": conflict_groups,
        "conflicting_label_groups_dedup_11_features": model_conflict_groups,
        "age_group_to_age_mapping": {str(k): [int(x) for x in v] for k, v in age_mapping.items()},
        "age_and_age_group_one_to_one": bool(is_age_one_to_one),
    }
    with (TABLES_DIR / "data_integrity_summary.json").open("w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("[OK] Data integrity verified (0 train/test feature overlap).")
    return raw, dedup, X_train, X_test, y_train, y_test, groups_train, integrity


# ==============================================================================
# SECTION A: OUTLIER ANALYSIS
# ==============================================================================
def run_outlier_analysis(raw: pd.DataFrame, X_train: pd.DataFrame, y_train: pd.Series, groups_train, cv):
    print("\n--- Section A: Outlier Analysis ---")
    rows = []
    for col in X_train.columns:
        if col in BINARY_COLS:
            ftype = "binary"
        elif col in ORDINAL_COLS:
            ftype = "ordinal"
        else:
            ftype = "continuous"

        s_raw = raw[col]
        s_tr = X_train[col]

        # IQR on train
        q1, q3 = s_tr.quantile(0.25), s_tr.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_cnt_tr = int(((s_tr < lo) | (s_tr > hi)).sum())

        # Z-score on train
        std_tr = float(s_tr.std(ddof=0))
        z_cnt_tr = int((np.abs((s_tr - s_tr.mean()) / std_tr) > 3.0).sum()) if std_tr > 0 else 0

        # IQR on raw
        rq1, rq3 = s_raw.quantile(0.25), s_raw.quantile(0.75)
        riqr = rq3 - rq1
        rlo, rhi = rq1 - 1.5 * riqr, rq3 + 1.5 * riqr
        iqr_cnt_raw = int(((s_raw < rlo) | (s_raw > rhi)).sum())

        # Churn rate inside vs outside IQR bounds (on raw)
        is_out = (s_raw < rlo) | (s_raw > rhi)
        churn_in = float(raw.loc[~is_out, "Churn"].mean()) if (~is_out).any() else np.nan
        churn_out = float(raw.loc[is_out, "Churn"].mean()) if is_out.any() else np.nan

        rows.append(
            {
                "Feature": col,
                "Type": ftype,
                "Train_Min": round(float(s_tr.min()), 2),
                "Train_Q1": round(float(q1), 2),
                "Train_Median": round(float(s_tr.median()), 2),
                "Train_Q3": round(float(q3), 2),
                "Train_Max": round(float(s_tr.max()), 2),
                "Train_Mean": round(float(s_tr.mean()), 2),
                "Train_Std": round(std_tr, 2),
                "Train_IQR_Lower": round(float(lo), 2),
                "Train_IQR_Upper": round(float(hi), 2),
                "Train_IQR_Outliers": iqr_cnt_tr,
                "Train_IQR_Pct": round(100.0 * iqr_cnt_tr / len(X_train), 2),
                "Train_Z3_Outliers": z_cnt_tr,
                "Train_Z3_Pct": round(100.0 * z_cnt_tr / len(X_train), 2),
                "Raw_IQR_Outliers": iqr_cnt_raw,
                "Raw_IQR_Pct": round(100.0 * iqr_cnt_raw / len(raw), 2),
                "Churn_Rate_In_Bounds": round(churn_in, 4) if not np.isnan(churn_in) else None,
                "Churn_Rate_Outliers": round(churn_out, 4) if not np.isnan(churn_out) else None,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "outlier_analysis.csv", index=False)

    # Boxplot figure for continuous + ordinal features
    plot_cols = CONTINUOUS_COLS + ["Charge  Amount"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.flatten(), plot_cols):
        sns.boxplot(x=X_train[col], ax=ax, color="#4C72B0")
        row = out_df.loc[out_df["Feature"] == col].iloc[0]
        ax.set_title(f"{col}\nIQR: {row['Train_IQR_Outliers']} ({row['Train_IQR_Pct']}%) | |z|>3: {row['Train_Z3_Outliers']}")
        ax.set_xlabel("")
    plt.suptitle("Outlier Inspection on Training Set (Continuous & Ordinal Features)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "outlier_boxplots.png")
    plt.close()

    # Controlled CV comparison: No Capping vs IQR Winsorizing vs 1-99% Clipping (continuous cols only)
    cap_strategies = {
        "No Capping (Keep Real Extremes)": None,
        "IQR Winsorizing (1.5xIQR, train-fit)": IQRWinsorizer(columns=CONTINUOUS_COLS, factor=1.5),
        "Percentile Clipping (1%-99%, train-fit)": PercentileClipper(columns=CONTINUOUS_COLS, lower_q=0.01, upper_q=0.99),
    }
    base_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }

    cap_rows = []
    for strat_name, capper in cap_strategies.items():
        for m_name, model in base_models.items():
            steps = []
            if capper is not None:
                steps.append(("cap", clone(capper)))
            if m_name in ("Logistic Regression", "KNN (k=5)", "SVM (RBF)"):
                steps.append(("scaler", StandardScaler()))
            steps.append(("clf", clone(model)))
            pipe = Pipeline(steps)
            res = run_cv_eval(pipe, X_train, y_train, cv, groups_train)
            cap_rows.append(
                {
                    "Strategy": strat_name,
                    "Model": m_name,
                    "CV_F1_mean": round(res["CV_f1_mean"], 4),
                    "CV_F1_std": round(res["CV_f1_std"], 4),
                    "CV_ROC_AUC_mean": round(res["CV_roc_auc_mean"], 4),
                    "CV_ROC_AUC_std": round(res["CV_roc_auc_std"], 4),
                }
            )
    cap_df = pd.DataFrame(cap_rows)
    cap_df.to_csv(TABLES_DIR / "outlier_capping_comparison.csv", index=False)

    # Plot capping comparison
    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.barplot(data=cap_df, x="Model", y="CV_F1_mean", hue="Strategy", ax=ax)
    ax.set_ylabel("5-Fold CV F1-Score")
    ax.set_title("Effect of Outlier Capping (Fit Strictly on Training Folds) on CV F1")
    ax.set_ylim(0.45, 0.95)
    ax.legend(title="Outlier Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "outlier_capping_comparison.png")
    plt.close()

    print(out_df[["Feature", "Type", "Train_IQR_Outliers", "Train_IQR_Pct", "Train_Z3_Outliers"]].to_string(index=False))
    return out_df, cap_df


# ==============================================================================
# SECTION B: 6 CLASSIFIERS + SIMPLE BASELINE
# ==============================================================================
def run_model_comparison(X_train, y_train, X_test, y_test, groups_train, cv):
    print("\n--- Section B: 6 Classifiers + Simple Baseline ---")
    model_defs = {
        "Dummy (Most Frequent)": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Gaussian Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GaussianNB()),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }

    rows = []
    fitted_models = {}
    roc_data = {}
    pr_data = {}
    cms = {}

    for name, pipe in model_defs.items():
        cv_res = run_cv_eval(pipe, X_train, y_train, cv, groups_train)
        fitted = clone(pipe).fit(X_train, y_train)
        fitted_models[name] = fitted

        y_pred = fitted.predict(X_test)
        y_score = get_continuous_scores(fitted, X_test)
        te_res = compute_metrics(y_test, y_pred, y_score)
        cms[name] = confusion_matrix(y_test, y_pred)
        roc_data[name] = (y_score, te_res["ROC_AUC"])
        pr_data[name] = (y_score, te_res["PR_AUC"])

        rows.append(
            {
                "Model": name,
                "CV_Accuracy_mean": round(cv_res["CV_accuracy_mean"], 4),
                "CV_Accuracy_std": round(cv_res["CV_accuracy_std"], 4),
                "CV_Precision_mean": round(cv_res["CV_precision_mean"], 4),
                "CV_Recall_mean": round(cv_res["CV_recall_mean"], 4),
                "CV_F1_mean": round(cv_res["CV_f1_mean"], 4),
                "CV_F1_std": round(cv_res["CV_f1_std"], 4),
                "CV_ROC_AUC_mean": round(cv_res["CV_roc_auc_mean"], 4),
                "CV_ROC_AUC_std": round(cv_res["CV_roc_auc_std"], 4),
                "Test_Accuracy": round(te_res["Accuracy"], 4),
                "Test_Precision": round(te_res["Precision"], 4),
                "Test_Recall": round(te_res["Recall"], 4),
                "Test_F1": round(te_res["F1"], 4),
                "Test_ROC_AUC": round(te_res["ROC_AUC"], 4),
                "Test_PR_AUC": round(te_res["PR_AUC"], 4),
                "Test_TN": int(cms[name][0, 0]),
                "Test_FP": int(cms[name][0, 1]),
                "Test_FN": int(cms[name][1, 0]),
                "Test_TP": int(cms[name][1, 1]),
            }
        )

    comp_df = pd.DataFrame(rows).sort_values("CV_F1_mean", ascending=False).reset_index(drop=True)
    comp_df.to_csv(TABLES_DIR / "model_comparison_full.csv", index=False)

    # CV comparison bar plot
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_melt = comp_df.melt(
        id_vars="Model",
        value_vars=["CV_F1_mean", "CV_ROC_AUC_mean", "CV_Precision_mean", "CV_Recall_mean"],
        var_name="Metric",
        value_name="Score",
    )
    plot_melt["Metric"] = plot_melt["Metric"].str.replace("CV_", "").str.replace("_mean", "")
    sns.barplot(data=plot_melt, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("5-Fold StratifiedGroupKFold CV Comparison (6 Classifiers vs Dummy Baseline)")
    ax.set_ylabel("Mean CV Score")
    plt.xticks(rotation=20, ha="right")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison_cv.png")
    plt.close()

    # Confusion matrices grid (all 7 models)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8))
    for ax, name in zip(axes.flatten(), model_defs.keys()):
        sns.heatmap(
            cms[name],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Stayed", "Churned"],
            yticklabels=["Stayed", "Churned"],
        )
        f1_v = comp_df.loc[comp_df["Model"] == name, "Test_F1"].iloc[0]
        ax.set_title(f"{name}\n(Test F1 = {f1_v:.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    axes.flatten()[-1].axis("off")
    plt.suptitle("Confusion Matrices — 6 Classifiers + Baseline (Untouched Test Set, n=570)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrices_all_models.png")
    plt.close()

    # ROC curves
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for name, (score, auc_v) in roc_data.items():
        if name == "Dummy (Most Frequent)":
            continue
        fpr, tpr, _ = roc_curve(y_test, score)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves Comparison (Untouched Test Set)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves_comparison.png")
    plt.close()

    # PR curves
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    baseline_rate = float(y_test.mean())
    for name, (score, ap_v) in pr_data.items():
        if name == "Dummy (Most Frequent)":
            continue
        p, r, _ = precision_recall_curve(y_test, score)
        ax.plot(r, p, lw=2, label=f"{name} (AP = {ap_v:.3f})")
    ax.axhline(baseline_rate, color="k", linestyle="--", lw=1, label=f"No-skill baseline ({baseline_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves Comparison (Untouched Test Set)")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "pr_curves_comparison.png")
    plt.close()

    print(comp_df[["Model", "CV_F1_mean", "CV_F1_std", "CV_ROC_AUC_mean", "Test_F1", "Test_ROC_AUC"]].to_string(index=False))
    return comp_df


# ==============================================================================
# SECTION C: EXPERIMENT 1 — RAW VS SCALED FEATURES
# ==============================================================================
def run_raw_vs_scaled(X_train, y_train, X_test, y_test, groups_train, cv):
    print("\n--- Section C: Experiment 1 — Raw vs Scaled Features ---")
    models = {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11),
        "SVM (RBF)": SVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }

    # Feature scale disparity summary (explains mathematically why scaling matters)
    scale_rows = []
    for col in X_train.columns:
        scale_rows.append(
            {
                "Feature": col,
                "Min": round(float(X_train[col].min()), 2),
                "Max": round(float(X_train[col].max()), 2),
                "Range": round(float(X_train[col].max() - X_train[col].min()), 2),
                "Std": round(float(X_train[col].std(ddof=0)), 4),
            }
        )
    scale_df = pd.DataFrame(scale_rows).sort_values("Std", ascending=False)
    scale_df.to_csv(TABLES_DIR / "feature_scale_ranges.csv", index=False)

    rows = []
    for name, clf in models.items():
        raw_pipe = Pipeline([("clf", clone(clf))])
        scaled_pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(clf))])

        raw_cv = run_cv_eval(raw_pipe, X_train, y_train, cv, groups_train)
        scl_cv = run_cv_eval(scaled_pipe, X_train, y_train, cv, groups_train)

        rows.append(
            {
                "Model": name,
                "Type": "Distance / Margin / Linear" if name in ("KNN (k=5)", "KNN (k=11)", "SVM (RBF)", "Logistic Regression") else "Tree / Probabilistic",
                "Raw_CV_Accuracy": round(raw_cv["CV_accuracy_mean"], 4),
                "Scaled_CV_Accuracy": round(scl_cv["CV_accuracy_mean"], 4),
                "Raw_CV_F1": round(raw_cv["CV_f1_mean"], 4),
                "Scaled_CV_F1": round(scl_cv["CV_f1_mean"], 4),
                "Delta_F1": round(scl_cv["CV_f1_mean"] - raw_cv["CV_f1_mean"], 4),
                "Raw_CV_ROC_AUC": round(raw_cv["CV_roc_auc_mean"], 4),
                "Scaled_CV_ROC_AUC": round(scl_cv["CV_roc_auc_mean"], 4),
                "Delta_ROC_AUC": round(scl_cv["CV_roc_auc_mean"] - raw_cv["CV_roc_auc_mean"], 4),
                "Raw_CV_Recall": round(raw_cv["CV_recall_mean"], 4),
                "Scaled_CV_Recall": round(scl_cv["CV_recall_mean"], 4),
                "Raw_CV_Precision": round(raw_cv["CV_precision_mean"], 4),
                "Scaled_CV_Precision": round(scl_cv["CV_precision_mean"], 4),
            }
        )

    df_exp1 = pd.DataFrame(rows)
    df_exp1.to_csv(TABLES_DIR / "exp1_raw_vs_scaled.csv", index=False)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    melt_f1 = df_exp1.melt(id_vars="Model", value_vars=["Raw_CV_F1", "Scaled_CV_F1"], var_name="Input", value_name="CV F1")
    melt_f1["Input"] = melt_f1["Input"].map({"Raw_CV_F1": "Raw", "Scaled_CV_F1": "StandardScaler"})
    sns.barplot(data=melt_f1, x="Model", y="CV F1", hue="Input", ax=axes[0])
    axes[0].set_title("Raw vs Scaled — 5-Fold CV F1-Score")
    axes[0].set_ylim(0, 1.02)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend_.remove()

    melt_auc = df_exp1.melt(id_vars="Model", value_vars=["Raw_CV_ROC_AUC", "Scaled_CV_ROC_AUC"], var_name="Input", value_name="CV ROC-AUC")
    melt_auc["Input"] = melt_auc["Input"].map({"Raw_CV_ROC_AUC": "Raw", "Scaled_CV_ROC_AUC": "StandardScaler"})
    sns.barplot(data=melt_auc, x="Model", y="CV ROC-AUC", hue="Input", ax=axes[1])
    axes[1].set_title("Raw vs Scaled — 5-Fold CV ROC-AUC")
    axes[1].set_ylim(0.5, 1.04)
    axes[1].tick_params(axis="x", rotation=25)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend_.remove()

    fig.legend(handles, labels, title="Feature Input", loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99), frameon=True)
    plt.suptitle("Experiment 1: Impact of Feature Scaling (Fit Inside Each CV Fold)", fontsize=14, y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(PLOTS_DIR / "raw_vs_scaled.png")
    plt.close()

    print(df_exp1[["Model", "Raw_CV_F1", "Scaled_CV_F1", "Delta_F1", "Raw_CV_ROC_AUC", "Scaled_CV_ROC_AUC", "Delta_ROC_AUC"]].to_string(index=False))
    return df_exp1


# ==============================================================================
# SECTION D: EXPERIMENT 2 — FEATURE SELECTION & PCA VS ALL FEATURES
# ==============================================================================
def run_feature_selection_pca(X_train, y_train, groups_train, cv):
    print("\n--- Section D: Experiment 2 — Feature Selection & PCA vs All Features ---")
    all_cols = list(X_train.columns)
    no_age_group = [c for c in all_cols if c != "Age Group"]
    no_tariff = [c for c in all_cols if c != "Tariff Plan"]
    no_age_group_tariff = [c for c in all_cols if c not in ("Age Group", "Tariff Plan")]

    # Compute multiple feature ranking scores strictly on X_train
    X_tr_scaled = StandardScaler().fit_transform(X_train)
    mi_scores = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)
    f_scores, f_pvals = f_classif(X_train, y_train)
    rf_for_imp = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)
    gini_imp = rf_for_imp.feature_importances_
    perm_imp = permutation_importance(rf_for_imp, X_train, y_train, scoring="f1", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1).importances_mean

    ranking_df = pd.DataFrame(
        {
            "Feature": all_cols,
            "Mutual_Info": np.round(mi_scores, 4),
            "ANOVA_F": np.round(f_scores, 2),
            "ANOVA_p_value": [float(f"{p:.3e}") for p in f_pvals],
            "RF_Gini_Importance": np.round(gini_imp, 4),
            "RF_Permutation_F1_Drop": np.round(perm_imp, 4),
        }
    ).sort_values("RF_Gini_Importance", ascending=False)
    ranking_df.to_csv(TABLES_DIR / "feature_rankings_train_only.csv", index=False)

    # PCA explained variance on X_train
    pca_full = PCA().fit(X_tr_scaled)
    pca_var_df = pd.DataFrame(
        {
            "Component": [f"PC{i+1}" for i in range(len(all_cols))],
            "Explained_Variance_Ratio": np.round(pca_full.explained_variance_ratio_, 4),
            "Cumulative_Variance_Ratio": np.round(np.cumsum(pca_full.explained_variance_ratio_), 4),
        }
    )
    pca_var_df.to_csv(TABLES_DIR / "pca_explained_variance.csv", index=False)

    # Plot PCA scree / cumulative variance
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    x_idx = np.arange(1, len(all_cols) + 1)
    ax1.bar(x_idx, pca_full.explained_variance_ratio_, alpha=0.75, color="#4C72B0", label="Individual")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance Ratio", color="#4C72B0")
    ax1.set_xticks(x_idx)
    ax2 = ax1.twinx()
    ax2.plot(x_idx, np.cumsum(pca_full.explained_variance_ratio_), "o-", color="#C44E52", lw=2, label="Cumulative")
    ax2.axhline(0.95, color="gray", linestyle="--", lw=1, label="95% threshold")
    ax2.set_ylabel("Cumulative Explained Variance", color="#C44E52")
    ax2.set_ylim(0, 1.05)
    plt.title("PCA Explained Variance on Standardized Training Features", pad=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.98, 0.50), frameon=True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "pca_explained_variance.png")
    plt.close()

    # Plot feature importance comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.barplot(data=ranking_df.sort_values("RF_Gini_Importance", ascending=False), y="Feature", x="RF_Gini_Importance", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Random Forest Gini Importance (Train)")
    sns.barplot(data=ranking_df.sort_values("Mutual_Info", ascending=False), y="Feature", x="Mutual_Info", ax=axes[1], color="#55A868")
    axes[1].set_title("Mutual Information with Churn (Train)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance_methods.png")
    plt.close()

    # Define leak-free feature configurations (selection & PCA fit inside each fold)
    feature_configs = {
        "All Features (11)": [],
        "Drop Age Group (10)": [("select_cols", ColumnTransformer([("keep", "passthrough", no_age_group)], remainder="drop"))],
        "Drop Tariff Plan (10)": [("select_cols", ColumnTransformer([("keep", "passthrough", no_tariff)], remainder="drop"))],
        "Drop Age Group & Tariff (9)": [("select_cols", ColumnTransformer([("keep", "passthrough", no_age_group_tariff)], remainder="drop"))],
        "SelectKBest MI (k=8)": [("selector", SelectKBest(score_func=mi_score_func, k=8))],
        "SelectKBest MI (k=6)": [("selector", SelectKBest(score_func=mi_score_func, k=6))],
        "SelectKBest ANOVA-F (k=6)": [("selector", SelectKBest(score_func=f_classif, k=6))],
        "SelectFromModel RF (median)": [("selector", SelectFromModel(RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE), threshold="median"))],
        "PCA (n=6)": [("pca", PCA(n_components=6, random_state=RANDOM_STATE))],
        "PCA (95% var)": [("pca", PCA(n_components=0.95, random_state=RANDOM_STATE))],
    }

    eval_models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    }

    rows = []
    for cfg_name, mid_steps in feature_configs.items():
        for m_name, clf in eval_models.items():
            steps = list(mid_steps)
            if cfg_name.startswith("PCA"):
                steps = [("scaler", StandardScaler())] + [clone_step for clone_step in [(s[0], clone(s[1])) for s in mid_steps]]
            else:
                steps = [(s[0], clone(s[1])) for s in mid_steps]
                if m_name in ("KNN (k=5)", "SVM (RBF)", "Logistic Regression"):
                    steps.append(("scaler", StandardScaler()))
            steps.append(("clf", clone(clf)))
            pipe = Pipeline(steps)
            res = run_cv_eval(pipe, X_train, y_train, cv, groups_train)
            rows.append(
                {
                    "Feature_Set": cfg_name,
                    "Model": m_name,
                    "CV_F1_mean": round(res["CV_f1_mean"], 4),
                    "CV_F1_std": round(res["CV_f1_std"], 4),
                    "CV_ROC_AUC_mean": round(res["CV_roc_auc_mean"], 4),
                    "CV_Precision_mean": round(res["CV_precision_mean"], 4),
                    "CV_Recall_mean": round(res["CV_recall_mean"], 4),
                }
            )

    fs_df = pd.DataFrame(rows)
    # Add delta vs All Features (11) per model
    base_f1 = fs_df[fs_df["Feature_Set"] == "All Features (11)"].set_index("Model")["CV_F1_mean"]
    base_auc = fs_df[fs_df["Feature_Set"] == "All Features (11)"].set_index("Model")["CV_ROC_AUC_mean"]
    fs_df["Delta_F1_vs_All"] = (fs_df["CV_F1_mean"] - fs_df["Model"].map(base_f1)).round(4)
    fs_df["Delta_AUC_vs_All"] = (fs_df["CV_ROC_AUC_mean"] - fs_df["Model"].map(base_auc)).round(4)
    fs_df.to_csv(TABLES_DIR / "exp2_feature_selection_pca.csv", index=False)

    # Plot heatmap of CV F1
    piv = fs_df.pivot(index="Feature_Set", columns="Model", values="CV_F1_mean")
    order = list(feature_configs.keys())
    piv = piv.reindex(order)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax)
    ax.set_title("Experiment 2: 5-Fold CV F1 — All Features vs Feature Selection vs PCA")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_selection_pca_comparison.png")
    plt.close()

    print(fs_df[fs_df["Model"] == "Random Forest"][["Feature_Set", "CV_F1_mean", "Delta_F1_vs_All", "CV_ROC_AUC_mean"]].to_string(index=False))
    return fs_df, ranking_df, pca_var_df


# ==============================================================================
# SECTION E: EXPERIMENT 3 — TUNING + UNDERFITTING VS OVERFITTING
# ==============================================================================
def _complexity_curve(make_pipe_fn, param_values, param_label, X_train, y_train, cv, groups_train, plot_path, title, log_x=False, x_ticks_labels=None):
    rows = []
    for val in param_values:
        pipe = make_pipe_fn(val)
        res = run_cv_eval(pipe, X_train, y_train, cv, groups_train)
        rows.append(
            {
                param_label: "None" if val is None else val,
                "Train_F1": round(res["Train_f1_mean"], 4),
                "CV_F1_mean": round(res["CV_f1_mean"], 4),
                "CV_F1_std": round(res["CV_f1_std"], 4),
                "Train_ROC_AUC": round(res["Train_roc_auc_mean"], 4),
                "CV_ROC_AUC_mean": round(res["CV_roc_auc_mean"], 4),
                "Gap_F1_Train_minus_CV": round(res["Train_f1_mean"] - res["CV_f1_mean"], 4),
            }
        )
    df = pd.DataFrame(rows)

    x_pos = np.arange(len(param_values)) if x_ticks_labels is not None else param_values
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(x_pos, df["Train_F1"], "o-", color="#C44E52", lw=2, label="Training F1")
    ax.plot(x_pos, df["CV_F1_mean"], "s-", color="#4C72B0", lw=2, label="Validation (CV) F1")
    ax.fill_between(
        x_pos,
        df["CV_F1_mean"] - df["CV_F1_std"],
        df["CV_F1_mean"] + df["CV_F1_std"],
        color="#4C72B0",
        alpha=0.18,
        label="CV ± 1 std",
    )
    if log_x:
        ax.set_xscale("log")
    if x_ticks_labels is not None:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_ticks_labels)
    ax.set_xlabel(param_label)
    ax.set_ylabel("F1-Score")
    ax.set_title(title)
    ax.set_ylim(0.35, 1.03)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    return df


def run_tuning_and_bias_variance(X_train, y_train, groups_train, cv):
    print("\n--- Section E: Experiment 3 — Tuning & Underfitting vs Overfitting ---")

    # 1. KNN complexity curve (small K = overfit, large K = underfit)
    k_vals = [1, 2, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]
    knn_curve = _complexity_curve(
        lambda k: Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=k))]),
        k_vals,
        "n_neighbors (K)",
        X_train, y_train, cv, groups_train,
        PLOTS_DIR / "underfit_overfit_knn.png",
        "Underfitting vs Overfitting — KNN (K=1 Overfits, Large K Underfits)",
    )
    knn_curve.to_csv(TABLES_DIR / "curve_knn_k.csv", index=False)

    # 2. Decision Tree complexity curve
    dt_depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
    dt_curve = _complexity_curve(
        lambda d: Pipeline([("clf", DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=RANDOM_STATE))]),
        dt_depths,
        "max_depth",
        X_train, y_train, cv, groups_train,
        PLOTS_DIR / "underfit_overfit_dt.png",
        "Underfitting vs Overfitting — Decision Tree (Depth 1-2 Underfits, Deep Overfits)",
        x_ticks_labels=["1", "2", "3", "4", "5", "6", "8", "10", "12", "15", "20", "None"],
    )
    dt_curve.to_csv(TABLES_DIR / "curve_decision_tree_depth.csv", index=False)

    # 3. Random Forest complexity curve
    rf_depths = [1, 2, 3, 4, 6, 8, 10, 15, 20, 30, None]
    rf_curve = _complexity_curve(
        lambda d: Pipeline([("clf", RandomForestClassifier(n_estimators=200, max_depth=d, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))]),
        rf_depths,
        "max_depth",
        X_train, y_train, cv, groups_train,
        PLOTS_DIR / "underfit_overfit_rf.png",
        "Underfitting vs Overfitting — Random Forest (max_depth)",
        x_ticks_labels=["1", "2", "3", "4", "6", "8", "10", "15", "20", "30", "None"],
    )
    rf_curve.to_csv(TABLES_DIR / "curve_random_forest_depth.csv", index=False)

    # 4. Logistic Regression regularization curve
    c_vals = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]
    lr_curve = _complexity_curve(
        lambda c: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))]),
        c_vals,
        "C (Inverse Regularization)",
        X_train, y_train, cv, groups_train,
        PLOTS_DIR / "underfit_overfit_logreg.png",
        "Regularization Curve — Logistic Regression (Underfits Due to Linear Boundary)",
        log_x=True,
    )
    lr_curve.to_csv(TABLES_DIR / "curve_logreg_c.csv", index=False)

    # Hyperparameter tuning strictly inside Pipeline with StratifiedGroupKFold
    searches = {
        "Logistic Regression": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
            param_grid={
                "clf__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        ),
        "KNN": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            param_grid={
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        ),
        "Decision Tree": GridSearchCV(
            Pipeline([("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            param_grid={
                "clf__max_depth": [3, 5, 7, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__class_weight": [None, "balanced"],
            },
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        ),
        "SVM (RBF)": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=RANDOM_STATE))]),
            param_grid={
                "clf__C": [0.5, 1.0, 5.0, 10.0, 25.0],
                "clf__gamma": ["scale", 0.05, 0.1, 0.2],
                "clf__class_weight": [None, "balanced"],
            },
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        ),
        "Random Forest": RandomizedSearchCV(
            Pipeline([("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
            param_distributions={
                "clf__n_estimators": [150, 250, 350, 500],
                "clf__max_depth": [8, 12, 16, 20, 30, None],
                "clf__min_samples_split": [2, 4, 6, 10],
                "clf__min_samples_leaf": [1, 2, 3, 4],
                "clf__max_features": ["sqrt", "log2"],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
            n_iter=35,
            scoring="f1",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    tuning_rows = []
    best_estimators = {}
    for name, search in searches.items():
        search.fit(X_train, y_train, groups=groups_train)
        best_est = search.best_estimator_
        best_estimators[name] = best_est
        best_cv = run_cv_eval(best_est, X_train, y_train, cv, groups_train)
        tuning_rows.append(
            {
                "Model": name,
                "Best_CV_F1_mean": round(best_cv["CV_f1_mean"], 4),
                "Best_CV_F1_std": round(best_cv["CV_f1_std"], 4),
                "Best_CV_ROC_AUC_mean": round(best_cv["CV_roc_auc_mean"], 4),
                "Best_CV_Precision_mean": round(best_cv["CV_precision_mean"], 4),
                "Best_CV_Recall_mean": round(best_cv["CV_recall_mean"], 4),
                "Best_Train_F1_mean": round(best_cv["Train_f1_mean"], 4),
                "Gap_Train_minus_CV": round(best_cv["Train_f1_mean"] - best_cv["CV_f1_mean"], 4),
                "Best_Params": json.dumps(search.best_params_),
            }
        )

    tuning_df = pd.DataFrame(tuning_rows).sort_values("Best_CV_F1_mean", ascending=False).reset_index(drop=True)
    tuning_df.to_csv(TABLES_DIR / "exp3_hyperparameter_tuning.csv", index=False)

    print(tuning_df[["Model", "Best_CV_F1_mean", "Best_CV_F1_std", "Best_CV_ROC_AUC_mean", "Best_Train_F1_mean", "Gap_Train_minus_CV"]].to_string(index=False))

    # Select winner strictly by CV F1 (tie-break by CV ROC-AUC) — NEVER by peeking at test set!
    winner_name = tuning_df.iloc[0]["Model"]
    winner_pipe = best_estimators[winner_name]
    print(f"[CV Winner selected strictly on validation folds]: {winner_name}")
    return tuning_df, winner_name, winner_pipe, best_estimators


# ==============================================================================
# SECTION F: EXPERIMENT 4 — COST-SENSITIVE THRESHOLD + CALIBRATION + FINAL TEST
# ==============================================================================
def run_threshold_and_final_eval(winner_name, winner_pipe, X_train, y_train, X_test, y_test, groups_train, cv):
    print("\n--- Section F: Experiment 4 — Cost-Sensitive Threshold & Final Untouched Test Eval ---")

    # Out-of-fold probabilities strictly on training set
    oof_probs = cross_val_predict(
        clone(winner_pipe),
        X_train,
        y_train,
        cv=cv,
        groups=groups_train,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    # Sweep thresholds
    thresholds = np.linspace(0.05, 0.95, 181)
    cost_ratios = {"3:1": (3.0, 1.0), "5:1": (5.0, 1.0), "10:1": (10.0, 1.0)}
    sweep_rows = []
    for t in thresholds:
        yp = (oof_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, yp).ravel()
        sweep_rows.append(
            {
                "Threshold": round(float(t), 4),
                "Precision": float(precision_score(y_train, yp, zero_division=0)),
                "Recall": float(recall_score(y_train, yp, zero_division=0)),
                "F1": float(f1_score(y_train, yp, zero_division=0)),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Cost_3to1_per_100": float((3 * fn + 1 * fp) / len(y_train) * 100),
                "Cost_5to1_per_100": float((5 * fn + 1 * fp) / len(y_train) * 100),
                "Cost_10to1_per_100": float((10 * fn + 1 * fp) / len(y_train) * 100),
            }
        )
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(TABLES_DIR / "exp4_threshold_sweep_oof.csv", index=False)

    t_default = 0.50
    t_f1 = float(sweep_df.loc[sweep_df["F1"].idxmax(), "Threshold"])
    t_cost3 = float(sweep_df.loc[sweep_df["Cost_3to1_per_100"].idxmin(), "Threshold"])
    t_cost5 = float(sweep_df.loc[sweep_df["Cost_5to1_per_100"].idxmin(), "Threshold"])
    t_cost10 = float(sweep_df.loc[sweep_df["Cost_10to1_per_100"].idxmin(), "Threshold"])

    # Fit final pipeline on full X_train
    final_pipe = clone(winner_pipe).fit(X_train, y_train)
    test_probs = final_pipe.predict_proba(X_test)[:, 1]

    # Compare policies on BOTH OOF validation and untouched test set
    policies = [
        ("Default (0.50)", t_default, 5.0, 1.0),
        ("F1-Optimal (OOF)", t_f1, 5.0, 1.0),
        ("Cost-Optimal 3:1 (OOF)", t_cost3, 3.0, 1.0),
        ("Cost-Optimal 5:1 (OOF, Recommended)", t_cost5, 5.0, 1.0),
        ("Cost-Optimal 10:1 (OOF)", t_cost10, 10.0, 1.0),
    ]
    policy_rows = []
    for p_name, t_val, c_fn, c_fp in policies:
        yp_val = (oof_probs >= t_val).astype(int)
        tn_v, fp_v, fn_v, tp_v = confusion_matrix(y_train, yp_val).ravel()
        yp_te = (test_probs >= t_val).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, yp_te).ravel()
        policy_rows.append(
            {
                "Policy": p_name,
                "Threshold": round(t_val, 4),
                "FN_FP_Cost_Ratio": f"{int(c_fn)}:{int(c_fp)}",
                "Val_Precision": round(float(precision_score(y_train, yp_val, zero_division=0)), 4),
                "Val_Recall": round(float(recall_score(y_train, yp_val, zero_division=0)), 4),
                "Val_F1": round(float(f1_score(y_train, yp_val, zero_division=0)), 4),
                "Val_Cost_per_100": round(float((c_fn * fn_v + c_fp * fp_v) / len(y_train) * 100), 2),
                "Test_Precision": round(float(precision_score(y_test, yp_te, zero_division=0)), 4),
                "Test_Recall": round(float(recall_score(y_test, yp_te, zero_division=0)), 4),
                "Test_F1": round(float(f1_score(y_test, yp_te, zero_division=0)), 4),
                "Test_TN": int(tn_t),
                "Test_FP": int(fp_t),
                "Test_FN": int(fn_t),
                "Test_TP": int(tp_t),
                "Test_Cost_per_100": round(float((c_fn * fn_t + c_fp * fp_t) / len(y_test) * 100), 2),
                "Test_Dollar_Cost_at_100FP": int(c_fn * 100 * fn_t + c_fp * 100 * fp_t),
            }
        )
    policy_df = pd.DataFrame(policy_rows)
    policy_df.to_csv(TABLES_DIR / "exp4_threshold_policies.csv", index=False)

    # Calibration check (Brier score + reliability diagram on OOF validation)
    brier_val = float(brier_score_loss(y_train, oof_probs))
    brier_test = float(brier_score_loss(y_test, test_probs))
    prob_true_val, prob_pred_val = calibration_curve(y_train, oof_probs, n_bins=10, strategy="uniform")
    prob_true_test, prob_pred_test = calibration_curve(y_test, test_probs, n_bins=10, strategy="uniform")

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.plot(prob_pred_val, prob_true_val, "o-", lw=2, label=f"OOF Validation (Brier = {brier_val:.4f})")
    ax.plot(prob_pred_test, prob_true_test, "s-", lw=2, label=f"Untouched Test (Brier = {brier_test:.4f})")
    ax.set_xlabel("Mean Predicted Score (Uncalibrated)")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title(f"Calibration Check — {winner_name}\n(Model scores are NOT guaranteed to be calibrated probabilities)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "calibration_curve.png")
    plt.close()

    # Plot Threshold vs F1 / Precision / Recall / Cost (5:1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    axes[0].plot(sweep_df["Threshold"], sweep_df["Precision"], lw=2, label="Precision")
    axes[0].plot(sweep_df["Threshold"], sweep_df["Recall"], lw=2, label="Recall")
    axes[0].plot(sweep_df["Threshold"], sweep_df["F1"], lw=2.5, label="F1-Score")
    axes[0].axvline(t_f1, color="green", linestyle="--", label=f"F1-opt ({t_f1:.2f})")
    axes[0].axvline(t_cost5, color="red", linestyle=":", label=f"Cost 5:1 opt ({t_cost5:.2f})")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Precision / Recall / F1 vs Threshold ({winner_name}, OOF)")
    axes[0].legend()

    axes[1].plot(sweep_df["Threshold"], sweep_df["Cost_3to1_per_100"], lw=2, label="FN:FP = 3:1")
    axes[1].plot(sweep_df["Threshold"], sweep_df["Cost_5to1_per_100"], lw=2.5, label="FN:FP = 5:1")
    axes[1].plot(sweep_df["Threshold"], sweep_df["Cost_10to1_per_100"], lw=2, label="FN:FP = 10:1")
    axes[1].axvline(t_cost5, color="red", linestyle=":", label=f"Min Cost 5:1 ({t_cost5:.2f})")
    axes[1].axvline(0.50, color="gray", linestyle="--", label="Default (0.50)")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Expected Cost Units per 100 Customers")
    axes[1].set_title("Expected Error Cost vs Threshold (OOF Validation)")
    axes[1].legend()

    plt.suptitle("Experiment 4: Validation Threshold Selection Using Error Cost", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "threshold_f1_cost_analysis.png")
    plt.close()

    # Final confusion matrices side-by-side (Default 0.50 vs F1-opt vs Cost 5:1 opt)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    for ax, (title_lbl, thr) in zip(
        axes,
        [
            (f"Default (t = 0.50)", t_default),
            (f"F1-Optimal (t = {t_f1:.2f})", t_f1),
            (f"Cost 5:1 Opt (t = {t_cost5:.2f})", t_cost5),
        ],
    ):
        cm = confusion_matrix(y_test, (test_probs >= thr).astype(int))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"],
        )
        ax.set_title(title_lbl)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle(f"Final Model ({winner_name}) — Test Confusion Matrices by Threshold", fontsize=13, y=1.04)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "final_model_confusion_matrix.png")
    plt.close()

    # Save verified matched final model & metadata (fixes the previous mismatch!)
    joblib.dump(final_pipe, MODELS_DIR / "final_model_pipeline.pkl")
    threshold_meta = {
        "model_name": winner_name,
        "artifact": "models/final_model_pipeline.pkl",
        "selection_method": "5-fold StratifiedGroupKFold CV (zero test peeking)",
        "default_threshold": round(t_default, 4),
        "f1_optimal_threshold": round(t_f1, 4),
        "cost_3to1_threshold": round(t_cost3, 4),
        "cost_5to1_threshold": round(t_cost5, 4),
        "cost_10to1_threshold": round(t_cost10, 4),
        "recommended_threshold": round(t_cost5, 4),
        "threshold": round(t_cost5, 4),
        "recommended_policy": "Cost-Optimal 5:1 (FN cost = 5x FP cost, chosen on OOF validation)",
        "brier_score_oof": round(brier_val, 4),
        "brier_score_test": round(brier_test, 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "note": "Predicted scores are uncalibrated class score estimates, not guaranteed true probabilities.",
    }
    with (MODELS_DIR / "final_model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(threshold_meta, f, indent=2)

    print(policy_df[["Policy", "Threshold", "Val_F1", "Test_Precision", "Test_Recall", "Test_F1", "Test_FP", "Test_FN", "Test_Cost_per_100"]].to_string(index=False))
    print(f"Brier score — OOF: {brier_val:.4f} | Test: {brier_test:.4f}")
    return final_pipe, test_probs, oof_probs, policy_df, threshold_meta


# ==============================================================================
# SECTION G: EXPERIMENT 5 — ROBUSTNESS TESTING & ERROR ANALYSIS
# ==============================================================================
def run_robustness_and_error_analysis(
    winner_name,
    final_pipe,
    threshold,
    X_train,
    y_train,
    X_test,
    y_test,
    test_probs,
    dedup,
):
    print("\n--- Section G: Experiment 5 — Robustness Testing & Error Analysis ---")

    train_medians = X_train.median()
    train_stds = X_train.std(ddof=0)
    rng = np.random.default_rng(RANDOM_STATE)

    # Clean baseline on untouched copy
    clean_pred = (test_probs >= threshold).astype(int)
    clean_m = compute_metrics(y_test, clean_pred, test_probs)

    # 1. Missing values (MCAR) — impute strictly using TRAINING medians
    miss_rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    n_repeats = 5
    miss_rows = []
    for rate in miss_rates:
        f1s, aucs, recs, precs = [], [], [], []
        for rep in range(n_repeats if rate > 0 else 1):
            X_mod = X_test.copy().astype(float)
            if rate > 0:
                mask = rng.random(X_mod.shape) < rate
                X_mod = X_mod.mask(mask)
                X_mod = X_mod.fillna(train_medians)
            probs = final_pipe.predict_proba(X_mod)[:, 1]
            yp = (probs >= threshold).astype(int)
            m = compute_metrics(y_test, yp, probs)
            f1s.append(m["F1"]); aucs.append(m["ROC_AUC"]); recs.append(m["Recall"]); precs.append(m["Precision"])
        miss_rows.append(
            {
                "Missing_Rate_Pct": int(rate * 100),
                "F1_mean": round(float(np.mean(f1s)), 4),
                "F1_std": round(float(np.std(f1s)), 4),
                "ROC_AUC_mean": round(float(np.mean(aucs)), 4),
                "ROC_AUC_std": round(float(np.std(aucs)), 4),
                "Recall_mean": round(float(np.mean(recs)), 4),
                "Precision_mean": round(float(np.mean(precs)), 4),
                "Delta_F1": round(float(np.mean(f1s) - clean_m["F1"]), 4),
            }
        )
    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(TABLES_DIR / "exp5_robustness_missing.csv", index=False)

    # 2. Gaussian Noise on continuous features (sigma in units of train std)
    sigmas = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5]
    noise_rows = []
    for sigma in sigmas:
        f1s, aucs, recs, precs = [], [], [], []
        for rep in range(n_repeats if sigma > 0 else 1):
            X_mod = X_test.copy().astype(float)
            if sigma > 0:
                for col in CONTINUOUS_COLS:
                    noise = rng.normal(0.0, sigma * train_stds[col], size=len(X_mod))
                    X_mod[col] = np.clip(X_mod[col] + noise, a_min=0.0, a_max=None)
            probs = final_pipe.predict_proba(X_mod)[:, 1]
            yp = (probs >= threshold).astype(int)
            m = compute_metrics(y_test, yp, probs)
            f1s.append(m["F1"]); aucs.append(m["ROC_AUC"]); recs.append(m["Recall"]); precs.append(m["Precision"])
        noise_rows.append(
            {
                "Noise_Sigma_TrainStd": sigma,
                "F1_mean": round(float(np.mean(f1s)), 4),
                "F1_std": round(float(np.std(f1s)), 4),
                "ROC_AUC_mean": round(float(np.mean(aucs)), 4),
                "ROC_AUC_std": round(float(np.std(aucs)), 4),
                "Recall_mean": round(float(np.mean(recs)), 4),
                "Precision_mean": round(float(np.mean(precs)), 4),
                "Delta_F1": round(float(np.mean(f1s) - clean_m["F1"]), 4),
            }
        )
    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(TABLES_DIR / "exp5_robustness_noise.csv", index=False)

    # 3. Realistic Covariate / Distribution Shifts on copies of X_test
    shift_rows = []
    shift_scenarios = [
        ("Clean (No Shift)", lambda d: d),
        ("Usage Drop -25%", lambda d: d.assign(**{
            "Seconds of Use": d["Seconds of Use"] * 0.75,
            "Frequency of use": d["Frequency of use"] * 0.75,
            "Distinct Called Numbers": d["Distinct Called Numbers"] * 0.75,
        })),
        ("Usage Drop -40%", lambda d: d.assign(**{
            "Seconds of Use": d["Seconds of Use"] * 0.60,
            "Frequency of use": d["Frequency of use"] * 0.60,
            "Distinct Called Numbers": d["Distinct Called Numbers"] * 0.60,
        })),
        ("Call Failure +50%", lambda d: d.assign(**{"Call  Failure": d["Call  Failure"] * 1.5})),
        ("Call Failure +100%", lambda d: d.assign(**{"Call  Failure": d["Call  Failure"] * 2.0})),
        ("Subscription -6 mo (Newer Base)", lambda d: d.assign(**{"Subscription  Length": np.clip(d["Subscription  Length"] - 6, 1, None)})),
        ("SMS Surge +50%", lambda d: d.assign(**{"Frequency of SMS": d["Frequency of SMS"] * 1.5})),
        ("Complaints Surge (+8% flipped 0->1)", None),
        ("Combined Crisis (Fail x1.5, Use x0.75, +5% Complains)", None),
    ]
    for s_name, fn in shift_scenarios:
        X_mod = X_test.copy().astype(float)
        if s_name == "Complaints Surge (+8% flipped 0->1)":
            zero_idx = X_mod.index[X_mod["Complains"] == 0]
            flip = rng.choice(zero_idx, size=max(1, int(0.08 * len(zero_idx))), replace=False)
            X_mod.loc[flip, "Complains"] = 1.0
        elif s_name == "Combined Crisis (Fail x1.5, Use x0.75, +5% Complains)":
            X_mod["Call  Failure"] = X_mod["Call  Failure"] * 1.5
            X_mod["Seconds of Use"] = X_mod["Seconds of Use"] * 0.75
            X_mod["Frequency of use"] = X_mod["Frequency of use"] * 0.75
            zero_idx = X_mod.index[X_mod["Complains"] == 0]
            flip = rng.choice(zero_idx, size=max(1, int(0.05 * len(zero_idx))), replace=False)
            X_mod.loc[flip, "Complains"] = 1.0
        else:
            X_mod = fn(X_mod)

        probs = final_pipe.predict_proba(X_mod)[:, 1]
        yp = (probs >= threshold).astype(int)
        m = compute_metrics(y_test, yp, probs)
        pred_rate = float(yp.mean())
        shift_rows.append(
            {
                "Scenario": s_name,
                "Predicted_Churn_Rate": round(pred_rate, 4),
                "F1": round(m["F1"], 4),
                "Delta_F1": round(m["F1"] - clean_m["F1"], 4),
                "Precision": round(m["Precision"], 4),
                "Recall": round(m["Recall"], 4),
                "ROC_AUC": round(m["ROC_AUC"], 4),
            }
        )
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(TABLES_DIR / "exp5_robustness_shift.csv", index=False)

    # Plots for Robustness
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].errorbar(miss_df["Missing_Rate_Pct"], miss_df["F1_mean"], yerr=miss_df["F1_std"], fmt="o-", lw=2, capsize=4, label="F1 (mean ± std)")
    axes[0].errorbar(miss_df["Missing_Rate_Pct"], miss_df["ROC_AUC_mean"], yerr=miss_df["ROC_AUC_std"], fmt="s-", lw=2, capsize=4, label="ROC-AUC (mean ± std)")
    axes[0].set_xlabel("Missing Values Injected (%)")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.3, 1.02)
    axes[0].set_title("Robustness to Missing Values (Train Median Imputation)")
    axes[0].legend()

    axes[1].errorbar(noise_df["Noise_Sigma_TrainStd"], noise_df["F1_mean"], yerr=noise_df["F1_std"], fmt="o-", lw=2, capsize=4, label="F1 (mean ± std)")
    axes[1].errorbar(noise_df["Noise_Sigma_TrainStd"], noise_df["ROC_AUC_mean"], yerr=noise_df["ROC_AUC_std"], fmt="s-", lw=2, capsize=4, label="ROC-AUC (mean ± std)")
    axes[1].set_xlabel("Gaussian Noise Std (× Feature Train Std)")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.3, 1.02)
    axes[1].set_title("Robustness to Gaussian Noise on Continuous Features")
    axes[1].legend()

    plt.suptitle(f"Experiment 5: Robustness Testing — {winner_name} (t={threshold:.2f})", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "robustness_missing_and_noise.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    colors = ["#55A868" if d >= -0.02 else "#DD8452" if d >= -0.10 else "#C44E52" for d in shift_df["Delta_F1"]]
    bars = ax.barh(shift_df["Scenario"], shift_df["F1"], color=colors)
    ax.axvline(clean_m["F1"], color="black", linestyle="--", lw=1.2, label=f"Clean F1 ({clean_m['F1']:.3f})")
    for bar, val in zip(bars, shift_df["F1"]):
        ax.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlabel("F1-Score (Test Copy Under Shift)")
    ax.set_title(f"Experiment 5: Distribution Shift Impact — {winner_name} (t={threshold:.2f})", pad=38)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "robustness_distribution_shift.png")
    plt.close()

    # 4. Detailed Error & Failure-Case Analysis
    eval_df = X_test.copy()
    eval_df["y_true"] = y_test.values
    eval_df["y_prob"] = test_probs
    eval_df["y_pred"] = clean_pred
    eval_df["Outcome"] = np.where(
        (eval_df["y_true"] == 1) & (eval_df["y_pred"] == 1), "TP",
        np.where((eval_df["y_true"] == 0) & (eval_df["y_pred"] == 0), "TN",
                 np.where((eval_df["y_true"] == 0) & (eval_df["y_pred"] == 1), "FP", "FN"))
    )

    # Check how many test rows belong to conflicting-label groups in dedup data
    model_cols = list(X_train.columns)
    dup_g = dedup.groupby(model_cols)["Churn"].nunique()
    conflict_keys = dup_g[dup_g > 1].reset_index()[model_cols]
    conflict_flag = (
        eval_df[model_cols].merge(conflict_keys.assign(_is_conflict=1), on=model_cols, how="left")["_is_conflict"].fillna(0).astype(int).values
    )
    eval_df["In_Conflicting_Group"] = conflict_flag

    # Feature profile by outcome (TP, TN, FP, FN)
    profile_cols = ["Call  Failure", "Complains", "Subscription  Length", "Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Age", "y_prob", "In_Conflicting_Group"]
    outcome_profile = eval_df.groupby("Outcome")[profile_cols].agg(["count", "mean"]).round(3)
    # Cleaner flat table
    flat_profile = eval_df.groupby("Outcome")[profile_cols].mean().round(3)
    flat_profile.insert(0, "Count", eval_df.groupby("Outcome").size())
    flat_profile.to_csv(TABLES_DIR / "error_analysis_by_outcome.csv")

    # Subgroup error analysis
    subgroups = [
        ("Complains = 0", eval_df["Complains"] == 0),
        ("Complains = 1", eval_df["Complains"] == 1),
        ("Tariff Plan = 1", eval_df["Tariff Plan"] == 1),
        ("Tariff Plan = 2", eval_df["Tariff Plan"] == 2),
        ("Age Group 1-2 (<=25)", eval_df["Age Group"] <= 2),
        ("Age Group 3 (30)", eval_df["Age Group"] == 3),
        ("Age Group 4-5 (>=45)", eval_df["Age Group"] >= 4),
        ("Sub Length < 24 mo", eval_df["Subscription  Length"] < 24),
        ("Sub Length >= 24 mo", eval_df["Subscription  Length"] >= 24),
        ("Low Usage (<1500 sec)", eval_df["Seconds of Use"] < 1500),
        ("Mid/High Usage (>=1500 sec)", eval_df["Seconds of Use"] >= 1500),
        ("In Conflicting Label Group", eval_df["In_Conflicting_Group"] == 1),
    ]
    sub_rows = []
    for s_lbl, mask in subgroups:
        sub = eval_df[mask]
        if len(sub) == 0:
            continue
        tn_s, fp_s, fn_s, tp_s = confusion_matrix(sub["y_true"], sub["y_pred"], labels=[0, 1]).ravel()
        sub_rows.append(
            {
                "Subgroup": s_lbl,
                "N": int(len(sub)),
                "Actual_Churn_Rate": round(float(sub["y_true"].mean()), 4),
                "TP": int(tp_s),
                "FP": int(fp_s),
                "FN": int(fn_s),
                "TN": int(tn_s),
                "Error_Rate": round(float((fp_s + fn_s) / len(sub)), 4),
                "Recall": round(float(tp_s / (tp_s + fn_s)), 4) if (tp_s + fn_s) > 0 else None,
                "Precision": round(float(tp_s / (tp_s + fp_s)), 4) if (tp_s + fp_s) > 0 else None,
            }
        )
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(TABLES_DIR / "error_analysis_subgroups.csv", index=False)

    # Top worst mistakes (highest-confidence FP and lowest-score FN)
    fps = eval_df[eval_df["Outcome"] == "FP"].sort_values("y_prob", ascending=False).head(10)
    fns = eval_df[eval_df["Outcome"] == "FN"].sort_values("y_prob", ascending=True).head(10)
    worst_df = pd.concat([fps, fns], axis=0)
    worst_df.to_csv(TABLES_DIR / "error_analysis_worst_cases.csv", index=False)

    # Plot error analysis
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.boxplot(data=eval_df, x="Outcome", y="y_prob", order=["TN", "FP", "FN", "TP"], ax=axes[0], palette="Set2")
    axes[0].axhline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.2f})")
    axes[0].set_title("Predicted Score Distribution by Outcome (Test Set)")
    axes[0].set_ylabel("Predicted Churn Score")
    axes[0].legend()

    bars = sns.barplot(data=sub_df, y="Subgroup", x="Error_Rate", ax=axes[1], color="#C44E52")
    for p, (_, r) in zip(axes[1].patches, sub_df.iterrows()):
        axes[1].text(p.get_width() + 0.01, p.get_y() + p.get_height() / 2, f"{r['Error_Rate']:.3f} (n={int(r['N'])})", va="center", fontsize=8)
    axes[1].set_xlim(0, 0.65)
    axes[1].set_title("Error Rate by Customer Subgroup (Test Set)")
    axes[1].set_xlabel("Error Rate ((FP + FN) / N)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "error_analysis_breakdown.png")
    plt.close()

    print("Missing Values:\n", miss_df.to_string(index=False))
    print("\nGaussian Noise:\n", noise_df.to_string(index=False))
    print("\nDistribution Shift:\n", shift_df.to_string(index=False))
    print("\nError Profile:\n", flat_profile[["Count", "Complains", "Seconds of Use", "Frequency of use", "y_prob", "In_Conflicting_Group"]].to_string())
    return miss_df, noise_df, shift_df, flat_profile, sub_df


def main() -> None:
    ensure_dirs()
    cv = make_cv()

    raw, dedup, X_train, X_test, y_train, y_test, groups_train, integrity = load_and_verify_data()

    # Run and save KNN from scratch verification against sklearn on the exact same inputs
    print("\n--- Verifying NumPy KNN From Scratch vs scikit-learn ---")
    X_tr_s = pd.read_csv(PROJECT_ROOT / "X_train_scaled.csv").to_numpy()
    X_te_s = pd.read_csv(PROJECT_ROOT / "X_test_scaled.csv").to_numpy()
    knn_report = verify_against_sklearn(X_tr_s, y_train.to_numpy(), X_te_s, y_test.to_numpy())
    pd.DataFrame(knn_report["checks"]).to_csv(TABLES_DIR / "knn_scratch_verification.csv", index=False)
    with (TABLES_DIR / "knn_scratch_verification.json").open("w", encoding="utf-8") as f:
        json.dump(knn_report, f, indent=2)
    print(f"KNN scratch non-tie checks passed: {knn_report['all_non_tie_checks_passed']} | Synthetic exact match: {knn_report['synthetic_exact_match']}")

    # Run all sections
    run_outlier_analysis(raw, X_train, y_train, groups_train, cv)
    comp_df = run_model_comparison(X_train, y_train, X_test, y_test, groups_train, cv)
    run_raw_vs_scaled(X_train, y_train, X_test, y_test, groups_train, cv)
    run_feature_selection_pca(X_train, y_train, groups_train, cv)
    tuning_df, winner_name, winner_pipe, _ = run_tuning_and_bias_variance(X_train, y_train, groups_train, cv)
    final_pipe, test_probs, _, policy_df, threshold_meta = run_threshold_and_final_eval(
        winner_name, winner_pipe, X_train, y_train, X_test, y_test, groups_train, cv
    )
    run_robustness_and_error_analysis(
        winner_name,
        final_pipe,
        threshold_meta["recommended_threshold"],
        X_train,
        y_train,
        X_test,
        y_test,
        test_probs,
        dedup,
    )

    # Save master summary JSON
    summary = {
        "random_state": RANDOM_STATE,
        "data_integrity": integrity,
        "knn_scratch_passed": knn_report["all_non_tie_checks_passed"],
        "knn_scratch_synthetic_exact": knn_report["synthetic_exact_match"],
        "cv_winner_model": winner_name,
        "final_model_metadata": threshold_meta,
    }
    with (PROJECT_ROOT / "results" / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ALL EXPERIMENTS COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
