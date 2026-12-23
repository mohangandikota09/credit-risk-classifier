#  Clean Live Demo Link

🚀 **Live Demo:** [Launch CreditGuard AI on Streamlit](https://mohangandikota09-credit-risk-classifier-app-aecshc.streamlit.app/)



# 🏦 CreditGuard AI — Loan Default & Credit Risk Classifier

An end-to-end classical machine learning project that predicts the probability of loan default and provides explainable, per-applicant risk drivers through an interactive **Streamlit** underwriting dashboard.

---

## 📌 Project Overview

Financial institutions lose significant capital when high-risk loans default, while overly strict rules reject creditworthy borrowers. **CreditGuard AI** addresses this by:
* Engineering domain-specific financial ratios (Loan-to-Income, Estimated Interest Burden, Employment-to-Age Ratio).
* Handling class imbalance cleanly using balanced class weights and stratified data splitting.
* Benchmarking multiple classical ML models (**Logistic Regression**, **Random Forest**, and **XGBoost**) inside a Scikit-learn `Pipeline`.
* Delivering real-time default probabilities, risk tiers (**Low / Medium / High**), underwriting guidance, and visual feature-impact explanations via a web interface.

---

## 📊 Dataset

This project uses the **Loan Default Prediction Dataset** from Kaggle (`nikhil1e9/loan-default`), containing **255,347** loan records across 18 features including:
* **Borrower Profile:** Age, Education, Marital Status, Employment Type, Months Employed, Dependents
* **Financial & Credit Health:** Annual Income, Credit Score, DTI Ratio, Number of Credit Lines, Existing Mortgage
* **Loan Specifications:** Loan Amount, Interest Rate, Loan Term, Loan Purpose, Co-Signer
* **Target:** `Default` (`0` = Paid Back, `1` = Defaulted)

---

## 🏗️ Project Structure

```text
credit-risk-classifier/
├── data/
│   └── Loan_default.csv            # Raw dataset (not tracked in Git)
├── models/
│   ├── credit_risk_model.joblib    # Best trained Scikit-learn Pipeline
│   ├── test_data.joblib            # Holdout test split for evaluation
│   └── shap_summary.png            # Global SHAP feature impact plot
├── src/
│   ├── __init__.py
│   ├── preprocess.py               # Feature engineering & ColumnTransformer
│   ├── train.py                    # Model benchmarking & serialization
│   └── evaluate.py                 # ROC-AUC, PR-AUC, Gini, KS-Stat & SHAP
├── app.py                          # Interactive Streamlit underwriting dashboard
├── requirements.txt                # Project dependencies
└── README.md
```

---

## ⚙️ Tech Stack

* **Language:** Python 3.12
* **Data & ML:** Pandas, NumPy, Scikit-learn, XGBoost, Joblib
* **Explainability & Visualization:** SHAP, Matplotlib
* **Web Dashboard:** Streamlit

---

## 📈 Model Performance

All models were trained using an 80/20 stratified train-test split with automated preprocessing (median/mode imputation, standard scaling, and one-hot encoding).

* **Best Performing Model:** Logistic Regression (`class_weight="balanced"`)
* **Test ROC-AUC:** **0.7616**

Evaluation focuses on banking-standard credit risk metrics rather than raw accuracy:
* **ROC-AUC** — Ranking ability between defaulters and non-defaulters
* **PR-AUC** — Precision-Recall trade-off on the minority default class
* **Gini Coefficient** ($2 \times \text{ROC-AUC} - 1$)
* **KS Statistic** — Maximum separation between positive and negative score distributions

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/credit-risk-classifier.git
cd credit-risk-classifier
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add the Dataset
Download `Loan_default.csv` from Kaggle (`nikhil1e9/loan-default`) and place it inside the `data/` directory:
```text
data/Loan_default.csv
```

### 4. Train & Evaluate the Model
```bash
python src/train.py
python src/evaluate.py
```

### 5. Launch the Streamlit Dashboard
```bash
python -m streamlit run app.py
```
Open **`http://localhost:8501`** in your browser to test live predictions.

---

## 🖥️ Dashboard Features

* **3-Card Underwriting Form:** Cleanly organized inputs for Borrower Profile, Financial Health, and Loan Details.
* **Color-Coded Decision Banner:** Instant Low / Medium / High Risk classification with underwriting recommendations.
* **Financial KPIs:** Displays Default Probability, Risk Tier, Loan-to-Income Ratio, and Estimated Monthly Payment.
* **Explainable Risk Drivers:** Horizontal bar chart and breakdown table highlighting the top factors pushing the applicant's risk up or down.

---

## 🔮 Future Improvements

* Add hyperparameter tuning (Optuna / GridSearchCV) for XGBoost and LightGBM.
* Implement interactive decision-threshold tuning based on custom business cost matrices.
* Deploy the Streamlit app publicly on Streamlit Community Cloud.
