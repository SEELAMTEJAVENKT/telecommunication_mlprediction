# Telecom Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to **churn** (leave the service). It performs exploratory data analysis, builds preprocessing and model pipelines with scikit-learn, compares three classifiers, and saves the best model for reuse.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Visualizations](#visualizations)
- [Using the Saved Model](#using-the-saved-model)
- [Future Improvements](#future-improvements)

---

## Overview

Customer churn is costly for telecom companies, since retaining an existing customer is usually cheaper than acquiring a new one. This project:

1. Explores the customer data and the churn distribution.
2. Cleans and preprocesses the data using a reusable scikit-learn pipeline.
3. Trains and evaluates **Logistic Regression**, **Decision Tree** and **Random Forest** classifiers.
4. Selects the best model by **F1 score** and saves it as a `.pkl` file.
5. Identifies the top factors that influence churn.

## Dataset

- **File:** `telecom.csv`
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (`Yes` / `No`): 1,869 churned (~26.5%) and 5,174 retained (~73.5%), so the classes are imbalanced.

| Group | Columns |
|-------|---------|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account info | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Identifier | `customerID` (dropped before training) |

> `TotalCharges` is stored as text in the raw file and contains 11 blank values. It is converted to numeric and the blanks are filled by median imputation in the pipeline.

## Project Structure

```
telecommuncation/
├── main.py                      # Full pipeline: EDA, training, evaluation, saving
├── requirements.txt             # Python dependencies
├── telecom.csv                  # Dataset
├── models/
│   └── customer_churn_model.pkl # Saved best model (full pipeline)
└── outputs/
    ├── model_comparison.csv     # Metrics for all models
    ├── feature_importance.csv   # Random Forest feature importances
    ├── churn_distribution.png
    ├── churn_by_contract.png
    ├── monthly_charges.png
    ├── tenure_vs_churn.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    └── feature_importance.png
```

## Tech Stack

- **Python 3.11**
- pandas, NumPy: data handling
- matplotlib, seaborn: visualization
- scikit-learn: preprocessing, modeling, metrics
- joblib: model persistence

## Installation

1. **Clone or download** the project and move into the folder:

   ```bash
   cd telecommuncation
   ```

2. **Create and activate a virtual environment** (recommended):

   ```bash
   python -m venv .venv

   # Windows
   .venv\Scripts\activate

   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the full pipeline:

```bash
python main.py
```

The script will:

- Print dataset summaries (head, tail, shape, info, missing values, duplicates, statistics)
- Save EDA plots to `outputs/`
- Train and evaluate all three models
- Save the comparison table, feature importances and confusion matrix to `outputs/`
- Save the best model to `models/customer_churn_model.pkl`
- Run a sample prediction on one test customer

> **Note:** `main.py` calls `plt.show()`, so plot windows will open during execution. Close each window to let the script continue.

## Methodology

### 1. Data Preparation
- `customerID` is dropped (no predictive value).
- `TotalCharges` is converted to numeric (invalid entries become `NaN`).
- `Churn` is mapped to `0` (No) / `1` (Yes).

### 2. Train/Test Split
- 80% training and 20% testing
- `random_state=42`, **stratified** on `Churn` to preserve the class ratio

### 3. Preprocessing (`ColumnTransformer`)

| Feature type | Steps |
|--------------|-------|
| Numerical | Median imputation, then `StandardScaler` |
| Categorical | Most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")` |

### 4. Models

All models use `class_weight="balanced"` to handle the class imbalance, and are wrapped in a single `Pipeline` together with the preprocessor, so the same transformations are applied at training and prediction time.

| Model | Key settings |
|-------|--------------|
| Logistic Regression | `max_iter=1000` |
| Decision Tree | `max_depth=5` |
| Random Forest | `n_estimators=200`, `max_depth=10` |

### 5. Evaluation
Accuracy, Precision, Recall, F1 Score and ROC AUC, plus a classification report and confusion matrix. The best model is chosen by **F1 score**, which balances precision and recall on the minority (churn) class.

## Results

Metrics on the 20% hold-out test set:

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|:--------:|:---------:|:------:|:--------:|:-------:|
| Logistic Regression | 0.7381 | 0.5043 | **0.7834** | 0.6136 | **0.8413** |
| Decision Tree | **0.7551** | **0.5269** | 0.7594 | **0.6221** | 0.8323 |
| Random Forest | 0.7544 | 0.5262 | 0.7513 | 0.6189 | 0.8379 |

**Best model by F1 score: Decision Tree** (F1 = 0.6221), which is the model saved to `models/customer_churn_model.pkl`.

The three models perform very similarly. Logistic Regression has the highest recall and ROC AUC, which may be preferable if catching as many churners as possible matters most.

### Top Factors Influencing Churn (Random Forest)

| Rank | Feature | Importance |
|:----:|---------|:----------:|
| 1 | Tenure | 0.1215 |
| 2 | Contract: Month-to-month | 0.1145 |
| 3 | Total Charges | 0.1079 |
| 4 | Monthly Charges | 0.0773 |
| 5 | Contract: Two year | 0.0576 |
| 6 | Online Security: No | 0.0557 |
| 7 | Tech Support: No | 0.0518 |
| 8 | Internet Service: Fiber optic | 0.0440 |
| 9 | Payment Method: Electronic check | 0.0368 |

Customer **tenure**, **contract type** and **charges** are the strongest drivers of churn. Customers without online security or tech support, and those on fiber optic or paying by electronic check, also stand out.

## Visualizations

All plots are generated into the `outputs/` folder.

### Churn Distribution
![Churn Distribution](outputs/churn_distribution.png)

### Churn by Contract Type
![Churn by Contract Type](outputs/churn_by_contract.png)

### Monthly Charges vs Churn
![Monthly Charges vs Churn](outputs/monthly_charges.png)

### Tenure vs Churn
![Tenure vs Churn](outputs/tenure_vs_churn.png)

### Model Comparison
![Model Comparison](outputs/model_comparison.png)

### Confusion Matrix (Best Model)
![Confusion Matrix](outputs/confusion_matrix.png)

### Top 15 Feature Importances
![Feature Importance](outputs/feature_importance.png)

## Using the Saved Model

The saved file is a complete pipeline (preprocessing + classifier), so you can pass it raw customer data directly:

```python
import joblib
import pandas as pd

model = joblib.load("models/customer_churn_model.pkl")

customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5,
    "TotalCharges": 380.0,
}])

prediction = model.predict(customer)[0]
probability = model.predict_proba(customer)[0][1]

print("Churn" if prediction == 1 else "Stay")
print(f"Churn probability: {probability:.2%}")
```

> The input must contain the same columns used in training (everything except `customerID` and `Churn`).

## Future Improvements

- Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV`
- Cross-validation for more reliable metric estimates
- Try gradient boosting models (XGBoost, LightGBM)
- Handle imbalance with SMOTE or threshold tuning
- Add SHAP explanations for individual predictions
- Deploy as a web app (Streamlit, Flask or FastAPI)

## License

This project is for educational purposes. Add a license of your choice (e.g. MIT) before publishing.
