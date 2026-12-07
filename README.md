# Credit Risk Prediction Across Income Groups

**Predicting serious financial delinquency while evaluating how model performance varies across borrower income levels.**

![Python](https://img.shields.io/badge/Python-Data%20Science-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-Classification-green)

## Overview

Credit-risk models can achieve strong aggregate performance while producing substantially different classification errors across borrower populations. This project investigates whether models predicting serious financial delinquency within two years perform consistently across income groups, with particular attention to lower-income borrowers.

Using the [Give Me Some Credit dataset](https://www.kaggle.com/c/GiveMeSomeCredit), we developed an end-to-end machine learning workflow covering exploratory analysis, data preparation, feature engineering, dimensionality reduction, model comparison, threshold optimization and subgroup evaluation.

## Key results

| Held-out ROC-AUC | Average precision | Optimized recall | Test observations |
|---:|---:|---:|---:|
| **0.8698** | **0.4015** | **51.92%** | **30,000** |

XGBoost achieved the strongest overall results among the models evaluated. Optimizing its classification threshold increased recall from **19.75% to 51.92%**. However, similar ROC-AUC values across reported-income quartiles did not translate into similar false positive rates or recall.

## Business problem

A credit-risk model must balance missed delinquency cases against incorrectly flagging borrowers. Aggregate metrics alone may conceal differences in these errors across income groups. Our analysis addresses three questions:

- How accurately can borrower characteristics predict serious delinquency?
- How does threshold selection change the trade-off between detecting delinquency and generating false positives?
- Does predictive performance remain consistent across income groups?

The project is a research prototype, not a production lending or automated credit approval system.

## Data

| Attribute | Description |
|---|---|
| Source | Kaggle — Give Me Some Credit |
| Original labeled observations | 150,000 |
| Cleaned observations | 149,999 |
| Target | `SeriousDlqin2yrs` (binary) |
| Positive class prevalence | 6.68% |
| Predictors after feature engineering | 10 numerical and 4 categorical/binary |
| Train / test | 119,999 / 30,000 |

Predictors include age, monthly income, debt ratio, revolving credit utilization, credit history and prior payment delinquency. The separate unlabeled competition test dataset is not used to calculate the reported held-out metrics.

## Methodology

1. **Exploratory analysis:** examined class imbalance, missingness, feature relationships and delinquency by income group.
2. **Data cleaning:** removed an invalid age-zero observation and the identifier; treated anomalous past-due counts (96 and 98) as missing while preserving an indicator.
3. **Feature engineering:** constructed age groups, income quartiles and missingness indicators. Missing income was retained as a separate subgroup.
4. **Preprocessing:** median imputation, categorical encoding, and selective log transformations and scaling for logistic regression. Learned preprocessing parameters were fitted within training pipelines.
5. **Validation:** stratified 80/20 train-test split and five-fold stratified cross-validation on training data.
6. **Modeling:** compared logistic regression, Random Forest and XGBoost; explored PCA as an unsupervised dimensionality reduction technique.
7. **Threshold selection:** maximized F1 using out-of-fold training predictions, then applied fixed model-specific thresholds to the held-out test set.
8. **Subgroup evaluation:** compared discrimination, recall, precision, false positive rates and Brier scores across income categories.

## Model performance

Held-out test results using thresholds selected on training data:

| Model | ROC-AUC | Average precision | Recall | Precision | F1 | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8424 | 0.3603 | 46.38% | 39.16% | 0.4247 | 0.0525 |
| Random Forest | 0.8685 | 0.3940 | 48.78% | **41.14%** | 0.4464 | 0.0491 |
| **XGBoost** | **0.8698** | **0.4015** | **51.92%** | 40.18% | **0.4530** | **0.0488** |

Average precision summarizes precision-recall performance and is particularly useful given the imbalanced target. XGBoost led on most metrics, although Random Forest was competitive and achieved higher precision. No formal statistical superiority is claimed.

### Threshold optimization

| XGBoost metric | Default (0.50) | Optimized (~0.1949) |
|---|---:|---:|
| Recall | 19.75% | 51.92% |
| Precision | 57.98% | 40.18% |
| True positives | 396 | 1,041 |
| False positives | 287 | 1,550 |
| F1 | 0.2946 | 0.4530 |

The optimized threshold detected 645 additional delinquency cases at the cost of 1,263 additional false positives. This illustrates why threshold selection should reflect operational costs and objectives rather than rely automatically on 0.50. F1 optimization here is an experimental objective, not a validated business cost function.

## Income-group analysis

![Observed delinquency by income group](figures/04_income_delinquency_rate.png)

XGBoost results on the held-out test set:

| Metric | Lowest income (Q1) | Highest income (Q4) |
|---|---:|---:|
| Observed delinquency | 9.24% | 4.45% |
| ROC-AUC | 0.8597 | 0.8589 |
| Recall | 56.79% | 39.77% |
| False positive rate | 7.67% | 3.30% |

Across the four reported-income quartiles, the maximum XGBoost ROC-AUC gap was approximately **0.11 percentage points**, while the recall gap was approximately **17 percentage points**. The lowest-income quartile also had a false positive rate more than twice that of the highest-income quartile.

**Key takeaway:** consistent ranking performance does not guarantee consistent classification outcomes. Subgroup evaluation provides information that aggregate model metrics cannot capture. These descriptive differences do not establish causation or unlawful discrimination.

## Unsupervised learning: PCA

![Cumulative explained variance](figures/03_pca_cumulative_variance.png)

Seven principal components retained 80.67% of numerical feature variance. The best PCA logistic regression configuration achieved cross-validation ROC-AUC of 0.8141, compared with 0.8138 without PCA. We retained the original features because the improvement was negligible and direct feature interpretability was preferable.

## Technology stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Jupyter Notebook · joblib · Git/GitHub

## Repository guide

| Location | Purpose |
|---|---|
| `data/raw/` | Original data and data dictionary |
| `data/cleaned/` | Cleaned data and shared split artifacts |
| `notebooks/EDA.ipynb` | Exploratory analysis and cleaning |
| `notebooks/Modeling.ipynb` | Training, validation, threshold selection and test evaluation |
| `notebooks/03_PCA.ipynb` | Dimensionality reduction experiments |
| `notebooks/04_Income_Analysis.ipynb` | Subgroup performance evaluation |
| `src/preprocessing.py` | Reusable feature engineering transformer |
| `results/` | Exported metrics, thresholds and predictions |
| `figures/` | Analytical visualizations |
| `models/` | Serialized model pipelines and metadata |
| `app.py` | Interactive prediction application entry point |
| `presentation/` | Project presentation materials |
| `AI_USAGE.md` | AI assistance and validation documentation |

## Reproduce the analysis

Clone the repository and install the dependencies from the repository root:

```bash
git clone https://github.com/Caleb-C123/ModelingFinalProj.git
cd ModelingFinalProj
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Obtain the original dataset from Kaggle if it is not included locally, subject to its data-use terms. Place the source files in `data/raw/`. Open the notebooks in Jupyter or VS Code and run EDA first, then the PCA and modeling notebooks using the shared split, followed by income analysis using the exported model predictions. Follow notebook path conventions and preserve the shared split for comparable results.

The application is intended to demonstrate the trained prediction pipeline and its decision threshold. Consult `app.py` and the installed dependencies for the appropriate launch command.

## Limitations and future work

- The historical competition dataset may not represent current borrowers or other lending populations.
- Results are based on a single held-out split; external and temporal validation remain necessary.
- Income-group differences are descriptive; uncertainty intervals and formal disparity tests would strengthen the analysis.
- Brier scores measure probabilistic error, but do not alone establish calibration.
- Future work could evaluate calibration, cost-sensitive thresholds, subgroup uncertainty, explainability and model monitoring.

## Contributors

- Ciarra Barnett
- Caleb Christian
- Kyle Vinod

Developed as a collaborative final project for **DS 6021 — Introduction to Predictive Modeling**, Group 3, December 2026.

## Acknowledgments

Data: [Give Me Some Credit — Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit). Dataset use remains subject to the original competition terms. See `AI_USAGE.md` for documentation of AI-assisted development.
