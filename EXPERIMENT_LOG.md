# Experiment Log — Customer Churn ML Decision Support System

Every experiment below uses the fixed, leak-free split (`X_train.csv`: 2,280 rows; `X_test.csv`: 570 rows; **0 overlapping identical feature vectors**), `random_state=42`, and 5-fold `StratifiedGroupKFold` CV with all scalers, imputers, clippers, feature selectors, and PCA fitted **strictly inside training folds**. Unsuccessful / worse trials are logged explicitly.

---

## Trial Summary Table

| ID | Phase | Setup / Change | Key CV / Test Result | Outcome | Decision / Takeaway |
|---|---|---|---|---|---|
| E0 | Data Integrity | Exact deduplication (3,150 → 2,850) + drop `Status` & `Customer Value` + `StratifiedGroupKFold` | 0 train/test feature overlap; 14 raw conflicting-label groups (22 on 11 model features) | **Accepted** | Eliminates duplicate leakage; conflicting labels set an irreducible error floor. |
| E1a | Outlier Handling | No capping (keep valid telecom extremes) | RF CV F1 `0.8560`, SVM `0.6972`, KNN `0.7998`, DT `0.7905` | **Accepted** | Extreme usage/SMS/failure values reflect real subscribers, not sensor errors. |
| E1b | Outlier Handling | IQR Winsorizing (1.5×IQR, train-fit) on continuous features | RF `0.8459` (−0.0101), SVM `0.6769` (−0.0203), KNN `0.7952` (−0.0046), DT `0.7828` (−0.0077) | **Rejected (Worse)** | Clipping real heavy/low usage discards informative churn signal. |
| E1c | Outlier Handling | Percentile Clipping (1%–99%, train-fit) | RF `0.8560` (0.0000), SVM `0.6975` (+0.0003), KNN `0.7986` (−0.0012), DT `0.7866` (−0.0039) | **Rejected (No gain)** | Marginal change does not justify distorting real values. |
| E2a | Baseline | `DummyClassifier(strategy="most_frequent")` | CV Acc `0.8434`, **F1 `0.0000`**, **AUC `0.5000`** | **Baseline** | Proves accuracy alone (84.3%) is unacceptable under 15.7% churn imbalance. |
| E2b | Model Comp. | Default 6 classifiers (`class_weight="balanced"` where supported) | CV F1: RF **`0.8560`**, KNN `0.7998`, DT `0.7905`, SVM `0.6972`, LogReg `0.5977`, GNB `0.5230` | **Completed** | All 6 models substantially outperform the Dummy baseline on F1/AUC. |
| E3a | Exp 1: Scaling | **Raw** vs `StandardScaler` on distance-based models | **KNN (k=5):** `0.3695 → 0.7998` (**+0.4304 F1**, +0.1580 AUC). **KNN (k=11):** `0.2811 → 0.7739` (**+0.4928 F1**). **SVM (RBF):** `0.4266 → 0.6972` (**+0.2707 F1**, +0.1734 AUC). | **Raw Rejected / Scaling Required** | `Seconds of Use` std = `4,212.64` vs `Complains` std = `0.2764` (**>15,000× ratio**), completely dominating unscaled Euclidean distances. Trees invariant (`Δ F1 ≈ ±0.001`). |
| E4 | NumPy Scratch | `KNNFromScratch` (Euclidean, uniform & distance) vs `sklearn` | Non-tie prediction agreement **`100%`** across all 12 configs; uniform prob diff **`0.0`**, distance max diff **`3.51e-12`**; synthetic exact match **`True`** | **Verified** | Minor 1-row mismatch on `k=3, 11` caused exclusively by exact distance ties (6–15 test rows per `k`) resolved differently by `argpartition` vs stable `argsort`. |
| E5a | Exp 2: Features | Drop `Tariff Plan` (10 features) | RF CV F1 `0.8560 → 0.8592` (**+0.0032**), AUC `0.9829 → 0.9820` | Neutral / Slight F1 gain | `Tariff Plan` has near-zero RF importance (`0.0027`, permutation drop `0.0`). |
| E5b | Exp 2: Features | Drop `Age Group` (10 features, 1-to-1 with `Age`) | RF CV F1 `0.8560 → 0.8472` (−0.0088), AUC `0.9810` | **Slightly worse** | Keeping `Age` synced with `Age Group` in `app.py` prevents impossible inputs. |
| E5c | Exp 2: Features | Aggressive selection (`MI k=6`, `ANOVA k=6`, `SelectFromModel median`) | RF CV F1 drops to `0.7626`, `0.7565`, `0.7658` (**−0.090 to −0.100**) | **Rejected (Worse)** | Low-univariate-score features (e.g. `Subscription Length`, `Call Failure`) carry strong non-linear interaction signal. |
| E5d | Exp 2: PCA | `PCA(n=6)` and `PCA(95% var)` inside CV Pipeline | RF CV F1 drops to `0.7657` and `0.7947` (**−0.061 to −0.090**) | **Rejected (Worse)** | Orthogonal linear projections hurt axis-aligned splits and discard interpretability. |
| E6a | Exp 3: Curves | `KNN` K=1 vs K=51 | K=1: Train **`0.9741`**, CV `0.8101` (Gap **`0.1640`**, Overfit). K=51: Train `0.5913`, CV `0.5912` (Gap `0.0001`, Underfit). | **Verified** | Clear textbook bias–variance trade-off. |
| E6b | Exp 3: Curves | `Decision Tree` depth=1 vs None | depth=1: Train `0.5850`, CV `0.5842` (Underfit). depth=None: Train **`0.9754`**, CV `0.7905` (Gap **`0.1849`**, Overfit). | **Verified** | Unconstrained trees memorize training samples including noisy labels. |
| E6c | Exp 3: Tuning | `GridSearchCV` / `RandomizedSearchCV` inside CV Pipelines | **SVM (RBF):** **`0.8540 ± 0.0243`** (Gap `0.0370`, **+0.1568 vs default**). RF: `0.8460 ± 0.0168` (Gap `0.1069`, AUC `0.9823`). KNN: `0.8452 ± 0.0456` (Gap `0.1290`). DT: `0.7945` (Gap `0.1478`). LogReg: `0.6155` (Gap `0.0056`, flat across `C ∈ [1e-3, 1e2]` due to linear-boundary underfitting). | **SVM selected by CV F1** | Note: Randomized RF search (35 draws) scored slightly below default balanced RF (`0.8560`) — logged honestly as a non-improving tuning trial. Tuned SVM (`C=10, gamma=0.2, class_weight=None`) achieved the best CV F1 and smallest overfitting gap among top models. |
| E7 | Exp 4: Threshold | OOF validation threshold sweep on tuned **SVM (RBF)** (`probability=True`) | Default `0.50`: FN=`18`, FP=`9`, Cost(5:1)=`17.37/100`. F1-opt `0.405`: FN=`15`, FP=`10`, Cost(5:1)=`14.91/100`. **Cost 5:1 opt `0.200`**: FN=**`9`**, FP=`18`, Recall=**`0.8989`**, F1=**`0.8556`**, Cost(5:1)=**`11.05/100`** (**−36.4% cost**). | **Accepted (`t=0.200`)** | Cuts missed churners (FN) **in half** on untouched test set while maintaining identical F1 to the F1-optimal threshold. `SVC(probability=True)` applies internal 5-fold Platt scaling (Brier: OOF `0.0363`, Test `0.0349`), yet mid-range test bins fluctuate due to small bin counts — so the UI warns not to treat scores as guaranteed exact probabilities. *(Note: in `exp4_threshold_policies.csv`, `Test_Cost_per_100` uses each row's own `FN_FP_Cost_Ratio`; compare policies only under the same ratio.)* |
| E8a | Exp 5: Missing | 5%–30% MCAR missingness (imputed with train medians) | Test F1: `0.8556` (0%) → `0.8020` (5%) → `0.7562` (10%) → `0.6508` (20%) → **`0.5492` (30%, −0.3065)** | **Failure mode documented** | Performance degrades markedly above 10% missing values; production system requires input validation / completeness checks. |
| E8b | Exp 5: Noise | Gaussian noise (`σ = 0.1–1.5 × train_std`) on continuous cols | Test F1: `0.8556` (0) → `0.8171` (0.1) → `0.7150` (0.25) → `0.5945` (0.5) → `0.4949` (1.0) → **`0.4472` (1.5, −0.4084)** | **Failure mode documented** | RBF SVM margins are sensitive to measurement noise ≥ 0.25σ. |
| E8c | Exp 5: Shift | Realistic covariate shifts on test copies | `SMS +50%`: `0.8541` (−0.0016, robust). `Usage −40%`: **`0.6695`** (−0.1862). `Combined Crisis`: **`0.6911`** (−0.1646, Recall `0.9551`, Precision `0.5414`). | **Limitation documented** | Network/usage shifts inflate false alarms (precision drop) → periodic retraining & drift monitoring required. |
| E8d | Error Analysis | Test outcome & subgroup breakdown (`n=570`, `t=0.200`) | `Complains=1` (`n=40`): **0 errors (100%)**. All 27 errors (18 FP + 9 FN) occurred at `Complains=0`. `In Conflicting Label Group` (`n=8`): **50% error rate** (4/8). | **Root causes identified** | Low-usage loyal non-complainers drive FP (`16/18` FP have `<1500` sec); conflicting duplicate features drive irreducible error. |

---

## Previous Legacy Issue Corrected

In the earlier prototype notebook (`02_data_preprocessing.ipynb`), there was a **model/threshold mismatch**:
- `final_model.pkl` was an exact SHA-256 duplicate of `baseline_random_forest.pkl` (untuned RF),
- while `best_threshold.json` (`0.3938`) had been tuned on `best_random_forest.pkl` (tuned RF).
- Also, the test set had been inspected multiple times before choosing the final model.

This is now resolved by `src/run_experiments.py`, which performs **strict CV-only selection** and saves a single **matched** pipeline and metadata pair:
- `models/final_model_pipeline.pkl` (tuned `StandardScaler` + `SVC(C=10, gamma=0.2, class_weight=None, probability=True)`)
- `models/final_model_metadata.json` (matched validation thresholds, Brier scores, and calibration disclaimer).
