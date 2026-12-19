# Data Dictionary — Iranian Churn Dataset (UCI ID 563)

- **Source:** UCI Machine Learning Repository — Iranian Churn Dataset (ID: 563)
- **Stable Link:** https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
- **Original File:** `iranian_churn_raw.csv` (3,150 rows × 14 columns)
- **Cleaned Dataset Used for Modeling:** 2,850 rows × 11 input features + 1 binary target (`Churn`)
  - 300 exact duplicate rows were removed prior to splitting.
  - 2 columns (`Status`, `Customer Value`) were excluded (documented below).
- **Missing Values:** 0 across all columns in the raw dataset.
- **Target Imbalance:** `Churn = 0` (Stayed): 2,655 (84.29%) raw / `Churn = 1` (Churned): 495 (15.71%) raw. After deduplication and `StratifiedGroupKFold` split:
  - Training set (`X_train.csv`, `y_train.csv`): 2,280 rows (15.66% churn)
  - Untouched holdout test set (`X_test.csv`, `y_test.csv`): 570 rows (15.61% churn)
  - Overlapping identical feature vectors across train/test: **0**

---

## Feature Descriptions

| Column Name (exact) | Role | Type | Domain / Range | Description & Modeling Notes |
|---|---|---|---|---|
| `Call  Failure` | Input | Discrete count | `0` – `36` | Number of failed calls over the observation period. Note the **double space** in the original UCI header. |
| `Complains` | Input | Binary | `0` = No, `1` = Yes | Whether the customer submitted a complaint. Strongest positive correlation with churn (`r ≈ +0.53`). |
| `Subscription  Length` | Input | Discrete (months) | `3` – `47` | Total duration of the customer's subscription in months. Note the **double space** in the original header. |
| `Charge  Amount` | Input | Ordinal | `0` (lowest) – `10` (highest) | Categorical/ordinal spending level (charge tier). Note the **double space** in the original header. |
| `Seconds of Use` | Input | Continuous/count (seconds) | `0` – `17,090` | Total call duration in seconds. Very large scale compared to binary features (motivates scaling for distance-based models). |
| `Frequency of use` | Input | Discrete count | `0` – `255` | Total number of calls made. Strongly correlated with `Seconds of Use` and churn. |
| `Frequency of SMS` | Input | Discrete count | `0` – `522` | Total number of SMS messages sent. Right-skewed distribution (heavy-SMS users trigger IQR flags, but are valid customers). |
| `Distinct Called Numbers` | Input | Discrete count | `0` – `97` | Total number of unique phone numbers contacted. |
| `Age Group` | Input | Ordinal | `1` – `5` | Encoded age bracket. **Exact 1-to-1 redundant mapping with `Age`** (`1→15, 2→25, 3→30, 4→45, 5→55`). Tested in Experiment 2 (dropping `Age Group`). |
| `Tariff Plan` | Input | Binary (coded 1/2) | `1` = Pay as you go, `2` = Contractual | Customer's tariff plan type. Very low RF importance. Tested in Experiment 2. |
| `Age` | Input | Numeric (years) | `{15, 25, 30, 45, 55}` | Representative age mapped 1-to-1 from `Age Group`. Keep synced with `Age Group` in the Streamlit UI. |
| `Status` | **Dropped** | Binary (coded 1/2) | `1` = Active, `2` = Non-active | Excluded to avoid potential **post-hoc / target leakage** and proxy dependence: non-active status shows ~47.3% churn vs ~5.3% for active status (`r ≈ +0.50`) and may reflect account deactivation close to or after churn. |
| `Customer Value` | **Dropped** | Continuous | Derived | Excluded because it is a **derived/engineered summary feature** computed from usage/SMS/plan quantities (potential multicollinearity/leakage proxy). |
| `Churn` | **Target** | Binary | `0` = Stayed, `1` = Churned | Customer left the telecom service (positive class `1` is the minority class of interest). |

---

## Known Data Quality Caveats

1. **Double Spaces in Column Names:** `Call  Failure`, `Subscription  Length`, and `Charge  Amount` contain two consecutive spaces from the original UCI dataset. All code and `app.py` preserve exact column names to guarantee pipeline compatibility.
2. **Exact Duplicates:** 300 exact duplicate rows exist in `iranian_churn_raw.csv` (removed before splitting to avoid train/test memorization).
3. **Conflicting Labels:** Even after deduplicating exact rows, some records share identical input features but have opposite `Churn` labels (`14` conflicting groups on the 13 raw features). Because identical feature rows are grouped together in `StratifiedGroupKFold`, no identical feature vector is split across train and test, preventing optimistic leakage — and these ambiguous rows represent an irreducible Bayes error floor.
4. **Age / Age Group Coupling:** Every `Age Group` maps deterministically to a single `Age` value. In the Streamlit app, `Age` is derived automatically from `Age Group` so users cannot enter impossible combinations.
5. **Outliers:** IQR flags appear heavily on skewed usage counts (`Frequency of SMS`, `Seconds of Use`, `Charge  Amount`) and trivially on binary/ordinal indicators (`Complains`, `Tariff Plan`, `Age Group`). These represent legitimate telecom usage profiles (not sensor errors) — documented and tested via CV capping vs keeping in `results/tables/outlier_analysis.csv` and `results/tables/outlier_capping_comparison.csv`.
