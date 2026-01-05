# Patient Readmission Risk Prediction Pipeline

This project implements a full machine learning pipeline to predict hospital readmission risk. By integrating patient demographics with encounter-level data, the project demonstrates advanced feature engineering, model optimization, and a specific focus on **probability calibration** and **model explainability**.

---

## 📊 Dataset & Distribution
The project processes **147,000 rows** of data merged from:
* **`patient.csv`**: Demographic attributes (Age, Gender, etc.).
* **`encounter.csv`**: Clinical visit data (Admissions, Diagnoses, Length of Stay).

**Target Variable:** The dataset is naturally well-distributed with a **60/40 class split**, ensuring the model learns effectively from both classes without the need for synthetic resampling.

---

## 🛠️ Machine Learning Pipeline

### 1. Data Ingestion & Cleaning
* Merged datasets on unique patient identifiers.
* Handled missing clinical values and verified integrity across 147k records.

### 2. Preprocessing & Feature Engineering
* **Log Scaling**: Applied to skewed numerical features (e.g., Length of Stay) to normalize input.
* **Standard Scaler**: Performed Z-score normalization on continuous variables.
* **One-Hot Encoding**: Transformed categorical variables into model-ready features.

### 3. Model Development
* **Baseline**: Logistic Regression.
* **Champion**: XGBoost (Extreme Gradient Boosting).

---

## 📈 Performance & Calibration Results

The XGBoost model significantly outperformed the baseline in both predictive power and clinical "trustworthiness" (calibration).

| Metric | Improvement (XGBoost vs. Baseline) |
| :--- | :--- |
| **F1-Score** | **+3.8%** |
| **AUC-ROC** | **+4.1%** |
| **Brier Score** | **17.3% Lower (Better)** |
| **Expected Calibration Error (ECE)** | **27.8% Lower (Better)** |



---

## 🔍 Model Explainability (XAI)

We prioritize transparency by employing two distinct explainability methods:

* **Logistic Regression**: Analyzed via **Feature Coefficients**, providing a global view of the linear relationships between predictors and readmission risk.
* **XGBoost**: Analyzed via **SHAP (SHapley Additive exPlanations)**. This provides a granular look at how specific features (e.g., number of medications or prior emergency visits) push a patient's risk probability up or down.



---

## 🧪 Experiment Tracking with MLflow

The entire lifecycle is tracked using **MLflow** for full auditability.

### **What is logged:**
* **Feature Inventory**: A complete list of the final features (post-encoding) is logged as an artifact to ensure schema consistency.
* **Model Signature**: Input/Output schemas are defined to prevent "Data Drift" issues.
* **Explainability Artifacts**: SHAP summary plots and Logistic Regression coefficient charts.
* **Metrics**: Automated logging of F1, AUC, Brier Score, and ECE.
* **Parameters**: Hyperparameters (learning rate, tree depth, etc.) and preprocessing constants.

---

## 🚀 Getting Started

### Installation
```bash
pip install -r requirements.txt
