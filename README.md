# Customer Churn Prediction – Cost-Aware Decision Support

A leak-free ML pipeline that flags telecom subscribers likely to cancel, so a retention team can contact them **before** they leave. The project covers data checks, a six-model comparison, a KNN implemented from scratch in NumPy, five experiments, cost-based threshold selection, robustness testing, and a Streamlit decision-support app.

## Key Results

| Item | Value |
|---|---|
| Data | 2,850 unique records, 11 features ([UCI ID 563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)) |
| Final model | Tuned SVM (RBF), `C=10`, `gamma=0.2` |
| CV F1 (5-fold) | 0.8540 |
| Threshold (assumed 5:1 FN:FP cost) | 0.20 |
| Test precision / recall / F1 | 0.8163 / 0.8989 / 0.8556 |
| Test ROC-AUC | 0.9724 |
| Missed churners on test | 18 → 9 |
| Expected cost | −36.4% |

> The 5:1 cost ratio is an **assumption** (the dataset has no real costs). 3:1 and 10:1 are also analysed. Set the ratio from business figures before deployment.

## 1. Problem Definition

- **Decision supported:** which subscribers should the retention team contact before they cancel?
- **Task:** binary classification (`Churn = 1` leaves, `Churn = 0` stays).
- **User:** retention analysts reviewing flagged accounts in the app. The system never changes a plan automatically.
- **Errors:** a false negative (missed churner) loses recurring revenue and is expensive; a false positive (unneeded offer) is cheaper.
- **Why not accuracy:** on the test set (481 stayed, 89 churned) a majority-class dummy scores 84.39% accuracy and finds 0 of 89 churners.

## 2. Data and Leakage Checks

- **Raw data:** 3,150 rows × 14 columns, no missing values; 84.29% stayed vs 15.71% churned.
- **Duplicates:** 300 exact duplicates removed *before* splitting (→ 2,850 rows).
- **Dropped `Status`:** non-active customers churn at 47.3% vs 5.3% for active ones; likely recorded after departure begins (probable leakage).
- **Dropped `Customer Value`:** derived from other usage columns.
- **Conflicting labels:** 22 groups of identical inputs with opposite labels set an irreducible error floor.
- **Coupled columns:** `Age Group` maps one-to-one to `Age`, so the 11 features carry 10 independent pieces of information.
- **Outliers:** all kept. Heavy-usage rows show 0.0% churn (loyal users, not errors), and IQR Winsorizing lowered F1 for four of five models.

See `DATA_DICTIONARY.md` for the full feature list. Original UCI headers contain double spaces (e.g. `Call  Failure`); the code preserves them.

## 3. Experimental Design

- **Split:** rows are hashed by their 11 features into group ids; `StratifiedGroupKFold(shuffle=True, random_state=42)` gives 2,280 train / 570 test rows, with an assertion that no feature group appears in both.
- **Pipelines:** scaling, imputation, capping, feature selection and PCA are pipeline steps fitted only on the training part of each CV fold.
- **Test-set hygiene:** model and threshold selection use training data only (CV and out-of-fold scores); the test set is used once for final reporting.
- **Imbalance:** `class_weight="balanced"` where supported, plus threshold tuning.
- **Metrics:** precision, recall, F1 (churn class), ROC-AUC, PR-AUC, confusion matrices, expected cost.
- **Seed:** 42 everywhere.

> An earlier prototype (`02_data_preprocessing.ipynb`) inspected test results several times and shipped a mismatched model and threshold. The procedure was rebuilt in `src/run_experiments.py`; legacy artifacts are kept for reference only.

## 4. Model Comparison (5-fold CV, default-style settings)

| Model | CV F1 ± Std | CV AUC | Test F1 | Test PR-AUC |
|---|---|---|---|---|
| Random Forest | 0.8560 ± 0.0137 | 0.9829 | 0.8729 | 0.9052 |
| KNN (k=5) | 0.7998 ± 0.0556 | 0.9625 | 0.8284 | 0.8889 |
| Decision Tree | 0.7905 ± 0.0578 | 0.8832 | 0.7821 | 0.6602 |
| Logistic Regression | 0.5977 ± 0.0192 | 0.9257 | 0.5874 | 0.7325 |
| Dummy (majority) | 0.0000 | 0.5000 | 0.0000 | 0.1561 |

SVM (RBF) and Gaussian Naive Bayes were also compared. Every model beats the baseline by a wide margin. With 84% negatives, PR curves are more informative than ROC.

## 5. KNN From Scratch

`src/knn_from_scratch.py` uses only NumPy: Euclidean/Manhattan distance, uniform/inverse-distance weights, `predict`, `predict_proba`, `score`, and `explain_prediction` (prints neighbours, distances and votes for manual tracing).

Verified against `KNeighborsClassifier(algorithm="brute")` on 12 configurations: **100% agreement on non-tie rows**. The only mismatches (≤ 1 row per configuration) occur at exact distance ties at the k-th neighbour boundary, which are common with integer features.

## 6. Experiments

**Exp. 1 – Scaling.** `Seconds of Use` has a standard deviation ~15,000× larger than `Complains`. Scaling is decisive for distance-based models and irrelevant for trees.

| Model | Raw F1 | Scaled F1 |
|---|---|---|
| KNN (k=5) | 0.3695 | 0.7998 |
| SVM (RBF) | 0.4266 | 0.6972 |
| Random Forest | 0.8560 | 0.8549 |

**Exp. 2 – Feature selection / PCA.** Dropping `Age Group` or `Tariff Plan` changes F1 by at most ≈ ±0.01 with a model-dependent sign (inconclusive). Aggressive selection (k=6) and PCA cut F1 by 0.06–0.13. All 11 features kept.

**Exp. 3 – Tuning and over/underfitting.** KNN K=1 and unlimited-depth trees overfit; K=51 and depth-1 trees underfit. Searches ran inside pipelines on training data only.

| Tuned model | CV F1 ± Std | Train–CV gap | Best parameters |
|---|---|---|---|
| **SVM (RBF)** | **0.8540 ± 0.0243** | **0.0370** | `C=10, gamma=0.2` |
| Random Forest | 0.8460 ± 0.0168 | 0.1069 | 500 trees, depth 20, balanced |
| KNN | 0.8452 ± 0.0456 | 0.1290 | `k=5`, Manhattan, distance weights |
| Logistic Regression | 0.6155 ± 0.0280 | 0.0056 | `C=1` |

*Model selection:* SVM (0.8540) and untuned Random Forest (0.8560) are statistically equivalent in CV F1. SVM was deployed for its stable train–validation behaviour and its scores supporting a studied threshold policy. Random Forest remains a legitimate alternative.

**Exp. 4 – Threshold selection.** Thresholds were chosen on out-of-fold scores only, using `Cost(r) = (r·FN + FP) / N × 100`.

| Policy | Thr. | Ratio | Test Prec | Test Rec | Test F1 | FP | FN |
|---|---|---|---|---|---|---|---|
| Default | 0.500 | 5:1 | 0.8875 | 0.7978 | 0.8402 | 9 | 18 |
| Cost-optimal 3:1 | 0.235 | 3:1 | 0.8298 | 0.8764 | 0.8525 | 16 | 11 |
| Cost-optimal 10:1 | 0.095 | 10:1 | 0.7034 | 0.9326 | 0.8019 | 35 | 6 |

Under 5:1, the chosen threshold t = 0.20 cuts test cost from 17.37 to 11.05 per 100 customers (−36.4%) by finding 9 more churners for 9 more false alarms.
*Calibration:* Brier score 0.0349 (test) vs ≈ 0.132 for a constant predictor, but the reliability diagram is noisy. Scores are good for **ranking**, not for reporting as probabilities.

**Exp. 5 – Robustness (final SVM, t = 0.20).**

| Perturbation | F1 | Δ F1 |
|---|---|---|
| Clean | 0.8556 | – |
| 5% missing values | 0.8020 | −0.0536 |
| 0.25σ Gaussian noise | 0.7150 | −0.1406 |
| Usage −25% | 0.7633 | −0.0923 |
| Call failures +100% | 0.7193 | −0.1363 |
| Combined crisis | 0.6911 | −0.1646 |

Performance holds at 5% missing values or 0.10σ noise, then drops quickly. Under distribution shift, recall (0.89–0.96) and AUC (> 0.93) hold, but precision falls and the predicted churn rate rises from 17.2% up to 27.5%. In production the threshold would need recalibration and drift monitoring.

**Error analysis (test, t = 0.20):** TP 80, FP 18, FN 9, TN 463. All 40 customers with `Complains = 1` were classified correctly. 16 of 18 false positives are low-usage customers who stayed; the 9 false negatives have normal usage and no complaints, so nothing in the features signals their departure (likely external reasons such as competitor offers).

## 7. Streamlit App

`app.py` loads `models/final_model_pipeline.pkl` and `models/final_model_metadata.json`, produced together by `src/run_experiments.py`, so model and thresholds always match.

- Bounded inputs for all 11 features; `Age` is derived from `Age Group`.
- Policy menu (5:1 at 0.20, 3:1, 10:1, F1-optimal, default 0.50) and a manual threshold slider.
- Returns the decision, the score and a recommended action, with a notice that the score is a ranking score, not a calibrated probability.

## Quick Start

```bash
git clone https://github.com/zeina240/Customer-Churn-ML.git
cd Customer-Churn-ML
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python src/knn_from_scratch.py   # verify NumPy KNN vs scikit-learn
python src/run_experiments.py    # all experiments (seed 42)
python inspect_artifacts.py      # check saved pipeline + metadata
streamlit run app.py             # http://localhost:8501
```

## Repository Structure

```
app.py                  # Streamlit app
inspect_artifacts.py    # checks saved pipeline + metadata
iranian_churn_raw.csv   # raw dataset
src/run_experiments.py  # leak-free experiments
src/knn_from_scratch.py # NumPy KNN
models/                 # final pipeline + metadata
DATA_DICTIONARY.md      # feature dictionary
EXPERIMENT_LOG.md       # every trial, including failed ones
```

Root-level legacy `.pkl` files come from the earlier prototype and are kept for reference only.

## Limitations

- Single snapshot: drift is simulated, not observed.
- Assumed costs; small holdout (89 churners) means ~0.01 F1 differences are not meaningful.
- 22 conflicting-label groups limit accuracy; `Age` and `Age Group` are duplicates.
- No external signals (prices, competitors); calibration not validated.
- Robustness tested for the final SVM only; the default RF was not a tuning candidate.

## Authors

Ziena Hanani and Mayyasa Shakaa (~50% each). Each student can run, modify and explain every part of the code; commit history records individual contributions.

**AI disclosure:** Antigravity helped structure `src/run_experiments.py`, implement and check `src/knn_from_scratch.py`, generate the analysis notebook, fix bugs in `app.py` and `inspect_artifacts.py`, and draft the docs. Claude helped review and edit the report and this README. All scripts were run locally, outputs were checked against the saved tables, and the authors take full responsibility for every result.

## References

1. Iranian Churn Dataset (2020). UCI Machine Learning Repository, ID 563.
2. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
3. Platt (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
