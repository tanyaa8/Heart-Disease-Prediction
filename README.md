# ❤️ Heart Disease Risk Prediction

An end-to-end machine learning project that predicts the likelihood of heart disease from 12 clinical measurements, with exploratory analysis, model comparison, a leakage-safe pipeline, and a deployed Streamlit app.

**🔗 Live demo:** [add your Streamlit link here]
**👩‍💻 Author:** Tanya | [GitHub](https://github.com/tanyaa8) | [LinkedIn](https://linkedin.com/in/tanya-jatav)

> **Disclaimer:** This is an educational project, not a medical device. Do not use it to make health decisions.

---

## 1. Problem

Heart disease is often detected late. This project asks: *can routine clinical measurements (age, chest pain type, blood pressure, cholesterol, ECG and exercise results) flag patients who should be followed up?*

Because this is a **screening** task, a missed patient (false negative) costs more than a false alarm. The project therefore prioritizes **recall** alongside ROC-AUC, and tunes the decision threshold accordingly.

## 2. Dataset

- **Source:** UCI Heart Disease dataset (Kaggle version), 920 patients from four hospitals: Cleveland (304), Hungary (293), VA Long Beach (200), Switzerland (123)
- **Target:** original column `num` (0 to 4) converted to binary: 0 = no disease, 1 = disease (509 disease / 411 no disease, 55% / 45%)
- **Features used (12):** age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression (oldpeak), ST slope, thalassemia test

## 3. Data cleaning decisions

| Issue found | Decision | Reason |
|---|---|---|
| `ca` column 66% missing | Dropped | Too sparse to impute reliably |
| `thal` (53%) and `slope` (34%) missing | Kept, missing set to an `unknown` category | Missingness itself may carry information |
| 172 cholesterol values equal to 0 (all from Switzerland and VA Long Beach) | Treated as missing | 0 mg/dl is physiologically impossible |
| 1 resting blood pressure of 0 | Treated as missing | Impossible value |
| Remaining missing values | Median (numeric) or most frequent (categorical), **inside the Pipeline** | Imputation learned from training data only, preventing leakage |
| `id` | Dropped | Row number, no information |
| `dataset` (hospital) | Used in EDA, **excluded from the model** | Disease rates range from 36% to 94% by hospital, so the model could predict from the site alone |

## 4. Key findings from EDA

- **Risk rises with age:** disease rate climbs from 33% (under 40) to 73% (60 to 69).
- **Asymptomatic chest pain is the strongest warning sign:** 79% disease rate, versus 14% for atypical angina.
- **Exercise-induced angina:** 84% disease rate with it, 39% without.
- **ST slope:** flat or downsloping slopes show about 77% disease rate; upsloping about 38%.
- **Max heart rate and ST depression:** patients with disease averaged 129 bpm (vs 148) and 1.2 ST depression (vs 0.4).
- **Cholesterol was a weak separator:** average 249 vs 240 (correlation 0.09).
- **Sex:** 63% of men vs 26% of women had disease, but the dataset contains only 194 women.

## 5. Modeling approach

1. Stratified 80/20 train/test split (736 / 184 patients)
2. All preprocessing (imputation, scaling, one-hot encoding) inside a scikit-learn `Pipeline`
3. Three models compared with 5-fold stratified cross-validation: Logistic Regression, Random Forest, XGBoost
4. Hyperparameters tuned with `GridSearchCV` optimizing ROC-AUC
5. Final model chosen by **cross-validated** score (not test score) to avoid tuning to the test set
6. Decision threshold chosen from cross-validated predictions on the training set only
7. Test set used once for final reporting

### Results on the held-out test set (184 patients)

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.880 | 0.815 | 0.815 | 0.863 | 0.838 | 0.900 |
| **Random Forest (selected)** | **0.882** | 0.821 | 0.811 | 0.882 | 0.845 | **0.918** |
| XGBoost | 0.874 | 0.837 | 0.827 | 0.892 | 0.858 | 0.917 |

The three models perform similarly, which suggests the dataset's signal is limited more by its size and quality than by model choice.

### Threshold selection for screening

The threshold was set to the highest value that kept cross-validated recall at or above 95% on the training data (**0.30**).

| Threshold | Recall | Precision | Patients missed | False alarms |
|---|---|---|---|---|
| 0.50 (default) | 88.2% | 81.1% | 12 | 21 |
| **0.30 (chosen)** | **98.0%** | 73.5% | 2 | 36 |

### What drives predictions (permutation importance)

Chest pain type is the dominant feature (importance 0.084), followed by sex (0.020), ST slope (0.016), exercise-induced angina (0.015), and ST depression (0.013).

## 6. Robustness check: does it generalize across hospitals?

| Setting | Test patients | Accuracy | Recall | ROC-AUC |
|---|---|---|---|---|
| All four hospitals (main model) | 184 | 0.821 | 0.882 | 0.918 |
| Cleveland + Hungary only (cleaner data) | 120 | 0.825 | 0.673 | 0.896 |
| Train on Cleveland + Hungary, test on VA Long Beach + Switzerland | 323 | 0.635 | 0.614 | 0.743 |

**The model does not transfer well to hospitals it has never seen.** Patient populations and data-recording practices likely differ by site (for example, every zero cholesterol value came from two hospitals), so a model like this would need local validation before any real-world use.

## 7. Limitations

- Small dataset (920 patients) and imbalanced by sex (79% male)
- Heavy missing data in some columns, and cholesterol is missing for 202 patients (22%), mostly from two hospitals
- Performance drops sharply on unseen hospitals (AUC 0.74)
- The 0.30 threshold trades precision for recall: roughly 1 in 4 flagged patients is a false alarm
- Not clinically validated

## 8. Run it locally

```bash
git clone https://github.com/tanyaa8/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
streamlit run app.py
```

To rerun the notebooks, also install Jupyter (`pip install jupyter matplotlib seaborn xgboost`) and keep the CSV files in the same folder as the notebooks.

## 9. Project structure

```
├── app.py                    # Streamlit app
├── requirements.txt
├── heart_disease_uci.csv     # raw data
├── heart_clean.csv           # cleaned data used for EDA charts
├── 02_eda.ipynb              # exploratory analysis
├── 03_modeling.ipynb         # modeling, evaluation, robustness checks
└── models/
    ├── heart_model.joblib    # trained Random Forest pipeline
    └── model_config.joblib   # feature columns and screening threshold
```

## 10. Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, Streamlit

## 11. Possible next steps

- Add SHAP explanations to the app for per-patient reasoning
- Calibrate predicted probabilities
- Compare against a model trained on a larger, single-source dataset
- Add a fairness check by sex and age group
