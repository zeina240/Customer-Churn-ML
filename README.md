# Customer Churn Prediction – Cost-Aware Decision Support

A leak-free machine-learning pipeline that predicts which telecom subscribers are likely to cancel, so a retention team can contact them **before** they leave. The project covers data checks, a six-classifier comparison, a KNN implemented from scratch in NumPy, five experiments, cost-based threshold selection, robustness testing, and a Streamlit decision-support app.

![Python](https://img.shields.io/badge/python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

---

## Key Results

| Item | Value |
|---|---|
| Unique records after cleaning | 2,850 (11 features) |
| Final model | Tuned SVM (RBF), `C=10`, `gamma=0.2` |
| Tuned SVM 5-fold CV F1 | 0.8540 |
| Chosen threshold (5:1 FN:FP cost) | 0.20 |
| Missed churners on test set | 18 → 9 |
| Expected cost reduction (5:1) | −36.4% |
| Test precision / recall / F1 at t = 0.20 | 0.8163 / 0.8989 / 0.8556 |
| Test ROC-AUC | 0.9724 |

> The 5:1 cost ratio is an **assumption** (the dataset contains no real costs). 3:1 and 10:1 are also analysed. Set the ratio from real business figures before any deployment.

---

## 1. Problem Definition

**Decision supported:** which subscribers should the retention team contact proactively before they cancel?

- **Task:** binary classification (`Churn = 1` leaves, `Churn = 0` stays).
- **Intended user:** retention analysts reviewing flagged accounts in the Streamlit app. The system supports human decisions and never changes a plan automatically.
- **False negative (FN):** a churner predicted to stay – the expensive error (lost recurring revenue).
- **False positive (FP):** a loyal customer flagged at risk – cheaper (an unnecessary offer).
- **Why not accuracy:** on the test set (481 stayed, 89 churned) a majority-class `DummyClassifier` reaches 84.39% accuracy and finds 0 of 89 churners.

---

## 2. Data

**Dataset:** [Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) (UCI ID 563) – 3,150 rows × 14 columns, no missing values.

### Cleaning and leakage checks

- **Class imbalance:** raw 84.29% stayed vs 15.71% churned.
- **Duplicates:** 300 exact duplicates removed *before* splitting (3,150 → 2,850).
- **Dropped `Status`:** non-active customers churn at 47.3% vs 5.3% for active ones; the status is likely recorded after departure begins (probable leakage).
- **Dropped `Customer Value`:** a derived summary of other usage columns.
- **Conflicting labels:** identical inputs with opposite labels (22 groups on the 11 model features) set an irreducible error floor.
- **Coupled columns:** `Age Group` maps one-to-one to `Age`, so the 11 kept columns carry 10 independent pieces of information.
- **Outliers:** all values kept. High-usage "outliers" show 0.0% churn (loyal heavy users, not errors), and IQR Winsorizing lowered F1 for four of five models.

### Features (11)

`Call Failure`, `Complains`, `Subscription Length`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`, `Tariff Plan`, `Age Group`, `Age`, `Charge Amount`

> The original UCI headers contain double spaces (e.g. `Call  Failure`); the code preserves them. See `DATA_DICTIONARY.md` for the full dictionary and the exact column list.

---

## 3. Experimental Design

- **Split:** rows are hashed by their 11 features into group ids and split with `StratifiedGroupKFold(shuffle=True, random_state=42)` → 2,280 train / 570 holdout (15.61% churn). An assertion checks that **0 feature groups appear in both sets**.
- **Pipelines:** scaling, imputation, capping, feature selection and PCA are scikit-learn `Pipeline` steps, fitted only on the training part of each fold (5-fold `StratifiedGroupKFold`).
- **Test-set hygiene:** the test set is used only for final reporting. Model and threshold selection use training data only (CV and out-of-fold predictions).
- **Imbalance:** `class_weight="balanced"` where supported, plus threshold tuning.
- **Metrics:** precision, recall, F1 (churn class), ROC-AUC, PR-AUC, confusion matrices, expected cost. Accuracy is for reference only.
- **Seed:** 42 everywhere.

```
raw CSV (3,150 x 14)
  -> remove 300 duplicates, drop Status & Customer Value
  -> group-aware stratified split (2,280 / 570)
  -> in-fold pipelines + CV tuning
  -> out-of-fold threshold selection
  -> one final test evaluation
  -> Streamlit app
```

> An earlier prototype notebook (`02_data_preprocessing.ipynb`) inspected test results several times and shipped a mismatched model and threshold. The full procedure was rebuilt in `src/run_experiments.py`; legacy artifacts are kept for reference only.

---

## 4. Six-Classifier Comparison

Logistic Regression, KNN (k=5), Gaussian Naive Bayes, Decision Tree, Random Forest and SVM (RBF) vs a majority-class Dummy baseline (5-fold CV, default-style settings):

| Model | CV F1 ± Std | CV AUC | Test F1 | Test AUC | Test PR-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.8560 ± 0.0137 | 0.9829 | 0.8729 | 0.9830 | 0.9052 |
| KNN (k=5) | 0.7998 ± 0.0556 | 0.9625 | 0.8284 | 0.9636 | 0.8889 |
| Decision Tree | 0.7905 ± 0.0578 | 0.8832 | 0.7821 | 0.8742 | 0.6602 |
| Logistic Regression | 0.5977 ± 0.0192 | 0.9257 | 0.5874 | 0.9255 | 0.7325 |
| Dummy (majority) | 0.0000 | 0.5000 | 0.0000 | 0.5000 | 0.1561 |

All models beat the baseline by a wide margin. With 84% negatives, PR curves are more informative than ROC.

---

## 5. KNN From Scratch (NumPy)

`src/knn_from_scratch.py` implements KNN using only NumPy:

- Euclidean and Manhattan distance (query chunks of 256 rows to bound memory)
- Uniform and inverse-distance weighting
- `predict`, `predict_proba`, `score`
- `explain_prediction` – prints neighbours, distances and votes for manual tracing
- Deterministic neighbour selection (stable `argsort`); vote ties go to the smallest label

**Verification:** compared with `KNeighborsClassifier(algorithm="brute")` on 12 configurations (k ∈ {1, 3, 5, 7, 11, 15} × uniform/distance) on the same 570 test rows. Agreement on non-tie rows is **100%**. The only mismatches (≤ 1 row per configuration) occur at exact distance ties at the k-th neighbour boundary, which are common because many features are integers.

---

## 6. Experiments

### Experiment 1 – Raw vs scaled features
`Seconds of Use` has a standard deviation ~15,000× larger than `Complains`, so unscaled distance/kernel models ignore small-scale features.

| Model | Raw F1 | Scaled F1 | Δ F1 |
|---|---|---|---|
| KNN (k=5) | 0.3695 | 0.7998 | +0.4304 |
| SVM (RBF) | 0.4266 | 0.6972 | +0.2707 |
| Logistic Regression | 0.5937 | 0.5977 | +0.0040 |
| Random Forest | 0.8560 | 0.8549 | −0.0011 |

Scaling is decisive for KNN and RBF-SVM; trees and Naive Bayes are essentially unaffected.

### Experiment 2 – Feature selection and PCA
Dropping the weakest/redundant columns (`Age Group`, `Tariff Plan`) changes F1 by at most ≈ ±0.01 with a model-dependent sign (not conclusive). Aggressive selection (k=6) and PCA reduce F1 by 0.06–0.13 for most models. **All 11 features were kept.**

### Experiment 3 – Hyperparameter tuning, under/overfitting
- KNN: K=1 overfits (train 0.9741 vs CV 0.8101); K=51 underfits.
- Decision Tree: depth 1 underfits; unlimited depth overfits (gap 0.1849).
- Logistic Regression underfits because of its linear boundary, not regularisation.

| Model | CV F1 ± Std | Train–CV gap | Best parameters |
|---|---|---|---|
| **SVM (RBF)** | **0.8540 ± 0.0243** | **0.0370** | `C=10, gamma=0.2, class_weight=None` |
| Random Forest | 0.8460 ± 0.0168 | 0.1069 | 500 trees, depth 20, sqrt features, balanced |
| KNN | 0.8452 ± 0.0456 | 0.1290 | `k=5`, Manhattan, distance weights |
| Logistic Regression | 0.6155 ± 0.0280 | 0.0056 | `C=1`, no class weight |

**Model selection (honest summary):** SVM (0.8540) and the untuned balanced Random Forest (0.8560) are statistically equivalent in CV F1. The SVM was deployed because of its most stable train–validation behaviour, its scores support a studied threshold policy, and it had the best tuned CV F1 under the pre-declared protocol. Random Forest remains a legitimate alternative (the default RF was not among the tuning candidates).

### Experiment 4 – Threshold selection and calibration
Thresholds were chosen on out-of-fold (OOF) scores only (swept 0.05–0.95) using

```
Cost(r) = (r * FN + FP) / N * 100        # r = FN:FP cost ratio
```

| Policy | Threshold | Ratio | Test Prec | Test Rec | Test F1 | FP | FN | Cost/100 |
|---|---|---|---|---|---|---|---|---|
| Default | 0.500 | 5:1 | 0.8875 | 0.7978 | 0.8402 | 9 | 18 | 17.37 |
| Cost-optimal 3:1 | 0.235 | 3:1 | 0.8298 | 0.8764 | 0.8525 | 16 | 11 | 8.60 |
| Cost-optimal 10:1 | 0.095 | 10:1 | 0.7034 | 0.9326 | 0.8019 | 35 | 6 | 16.67 |

Under 5:1, test cost falls from 17.37 to 11.05 per 100 customers (**−36.4%**) at t = 0.20. Compare rows only under the same ratio.

**Calibration:** Brier score 0.0363 (OOF) / 0.0349 (test), versus ≈ 0.132 for a constant predictor. The reliability diagram is noisy in the middle bins, so scores are good for **ranking** customers but must **not** be presented as reliable probabilities.

### Experiment 5 – Robustness and error analysis (final SVM, t = 0.20)

| Perturbation | F1 | Δ F1 |
|---|---|---|
| Clean | 0.8556 | – |
| 5% missing values | 0.8020 | −0.0536 |
| 10% missing values | 0.7562 | −0.0994 |
| 0.10σ Gaussian noise | 0.8171 | −0.0385 |
| 0.25σ Gaussian noise | 0.7150 | −0.1406 |
| Usage −25% | 0.7633 | −0.0923 |
| Call failures +100% | 0.7193 | −0.1363 |
| Combined crisis | 0.6911 | −0.1646 |

Under usage/failure shifts recall stays at 0.89–0.96 and AUC above 0.93 (ranking is preserved), but precision falls to 0.53–0.67 and the predicted churn rate rises from 17.2% up to 27.5%. In production the threshold would need recalibration, inputs should be validated, and drift monitored.

**Error analysis (test, t = 0.20):** TP 80, FP 18, FN 9, TN 463.
- All 40 customers with `Complains = 1` were classified correctly.
- 16 of 18 false positives are low-usage customers (< 1,500 s) who stayed.
- The 9 false negatives have normal usage and no complaints – likely external reasons (e.g. competitor offers) not present in the data.
- Rows in conflicting-label groups have a 50% error rate (4 of 8), consistent with the irreducible error floor.

---

## 7. Decision-Support App (Streamlit)

`app.py` loads `models/final_model_pipeline.pkl` and `models/final_model_metadata.json`, produced together by `src/run_experiments.py`, so the model and its thresholds always match.

- All 11 inputs via bounded sliders/selectors; `Age` is derived from `Age Group` so impossible combinations cannot be entered.
- Sidebar policy menu (5:1 at 0.20, 3:1, 10:1, F1-optimal, default 0.50) plus a manual threshold slider.
- Returns the decision, the model score and a recommended operational action.
- Shows a notice that the score is a Platt-scaled ranking score, not a guaranteed calibrated probability, and an expandable panel with intended user, error costs and limitations.

---

## Quick Start

```bash
git clone https://github.com/zeina240/Customer-Churn-ML.git
cd Customer-Churn-ML

python -m venv .venv
# Windows:      .venv\Scripts\Activate.ps1
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

python src/knn_from_scratch.py      # verify NumPy KNN against scikit-learn
python src/run_experiments.py       # run all experiments (random_state=42)
python inspect_artifacts.py         # check saved pipeline and metadata
streamlit run app.py                # app at http://localhost:8501
```

Dependencies are pinned in `requirements.txt`.

---

## Repository Structure

```
Customer-Churn-ML/
├── app.py                          # Streamlit decision-support app
├── inspect_artifacts.py            # Validates saved pipeline + metadata
├── iranian_churn_raw.csv           # Raw UCI dataset
├── requirements.txt
├── DATA_DICTIONARY.md              # Feature dictionary
├── EXPERIMENT_LOG.md               # Every trial, including unsuccessful ones
├── 03_experiments_and_analysis.ipynb
├── 02_data_preprocessing.ipynb     # Legacy prototype (reference only)
├── models/
│   ├── final_model_pipeline.pkl
│   └── final_model_metadata.json
└── src/
    ├── run_experiments.py          # Leak-free experiment script
    └── knn_from_scratch.py         # NumPy KNN + verification
```

> Adjust this tree to match the actual repository layout. The root-level legacy `.pkl` files come from the earlier prototype and are kept for reference only.

---

## Experiment Log (selected trials)

| ID | Trial | Result | Decision |
|---|---|---|---|
| E1b | IQR Winsorizing | RF 0.8560 → 0.8459, SVM 0.6972 → 0.6769 | Rejected |
| E1c | 1%–99% clipping | RF unchanged, DT −0.0039, KNN −0.0012 | Rejected (no gain) |
| E3a | Raw features for KNN/SVM | KNN 0.3695, SVM 0.4266 | Rejected |
| E5c | MI / ANOVA (k=6), RF-median selection | RF F1 0.7565–0.7658 | Rejected |
| E5d | PCA (6 comps, 95% variance) | RF F1 0.7657 / 0.7947 | Rejected |
| E6c-RF | Random search for RF (35 draws) | 0.8460 vs default 0.8560 | No improvement |
| E6c-SVM | Grid search for SVM | 0.8540, gap 0.037 | Selected among tuned models |
| E7 | OOF cost threshold (5:1) | t = 0.20, FN 18 → 9, cost −36.4% | Selected |
| Legacy | Prototype model/threshold mismatch | Rebuilt with CV-only selection | Fixed |

See `EXPERIMENT_LOG.md` for the complete log.

---

## Limitations

- **Single snapshot:** no timestamps, so real temporal drift could not be tested; shift scenarios are simulated.
- **Assumed costs:** the 5:1 ratio is a hypothesis, not business data.
- **Small holdout:** 570 rows (89 churners) give wide confidence intervals; ~0.01 F1 differences between models are not meaningful.
- **Conflicting records and redundant features:** 22 ambiguous groups limit accuracy; `Age` and `Age Group` are duplicates.
- **Missing external signals:** false negatives probably react to prices or competitors absent from the data.
- **Calibration is not validated;** scores are for ranking only.
- **Robustness was tested for the final SVM only;** the default RF was not a tuning candidate.

---

## Authors

- **Ziena Hanani** – ~50% of the technical work
- **Mayyasa Shakaa** – ~50% of the technical work

Each student can run, modify and explain every part of the code; the commit history records individual contributions.

## AI-Assisted Work Disclosure

An AI coding assistant (Antigravity) helped structure `src/run_experiments.py`, implement and check `src/knn_from_scratch.py`, generate the analysis notebook, fix path and model-matching bugs in `app.py` and `inspect_artifacts.py`, and draft the documentation files. An AI assistant (Claude) was also used to review and edit the report and this README. All scripts were executed locally, outputs were checked against the saved tables, and the authors take full responsibility for every submitted result.

## References

1. Iranian Churn Dataset (2020). UCI Machine Learning Repository, ID 563. <https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset>
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
3. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
