import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("Libraries imported successfully!")

# 2. CREATE OUTPUT FOLDERS

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 3. LOAD DATASET

df = pd.read_csv("telecom.csv")

print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

print("\n========== LAST FIVE RECORDS ==========")
print(df.tail())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
df.info()

if "Churn" not in df.columns:
    raise ValueError("Dataset must contain a 'Churn' column.")

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== CATEGORICAL SUMMARY ==========")
print(df.describe(include="object"))

print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")
print(df["Churn"].value_counts(normalize=True) * 100)


# Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("outputs/churn_distribution.png")
plt.show()
if "Contract" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Churn by Contract Type")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("outputs/churn_by_contract.png")
    plt.show()

if "MonthlyCharges" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges vs Churn")
    plt.tight_layout()
    plt.savefig("outputs/monthly_charges.png")
    plt.show()

if "tenure" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="tenure")
    plt.title("Tenure vs Churn")
    plt.tight_layout()
    plt.savefig("outputs/tenure_vs_churn.png")
    plt.show()

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

print("\n========== MISSING TOTAL CHARGES ==========")

if "TotalCharges" in df.columns:
    print(df["TotalCharges"].isnull().sum())

if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

df = df.dropna(subset=["Churn"])


y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

if y.isnull().any():
    raise ValueError(
        "Churn column must contain only 'Yes' and 'No' values."
    )

X = df.drop("Churn", axis=1)

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)


num_cols = X.select_dtypes(
    include=np.number
).columns.tolist()

cat_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\n========== NUMERICAL COLUMNS ==========")
print(num_cols)

print("\n========== CATEGORICAL COLUMNS ==========")
print(cat_cols)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

print("\nPreprocessing pipeline created successfully!")


models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


trained_models = {}
results = {}

for name, classifier in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)

    trained_models[name] = model

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    }

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4))

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))


results_df = pd.DataFrame(results).T

print("\n========== MODEL COMPARISON ==========")
print(results_df.round(4))

results_df.to_csv("outputs/model_comparison.csv")


results_df.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png")
plt.show()

best_model_name = results_df["F1 Score"].idxmax()

best_model = trained_models[best_model_name]

print("\n========== BEST MODEL ==========")
print("Best Model:", best_model_name)

print(
    "Best F1 Score:",
    round(results_df.loc[best_model_name, "F1 Score"], 4)
)


best_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.title("Confusion Matrix - " + best_model_name)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.show()

rf_model = trained_models["Random Forest"]

rf_classifier = rf_model.named_steps["classifier"]

feature_names = (
    rf_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_classifier.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(importance_df.head(15))

importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features Influencing Churn")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.show()
new_customer = X_test.iloc[[0]]

prediction = best_model.predict(new_customer)[0]

probability = best_model.predict_proba(
    new_customer
)[0][1]

print("\n========== CUSTOMER CHURN PREDICTION ==========")

if prediction == 1:
    print("RESULT: Customer is predicted to CHURN")
else:
    print("RESULT: Customer is predicted to STAY")

print(
    "Churn Probability:",
    round(probability * 100, 2),
    "%"
)
joblib.dump(
    best_model,
    "models/customer_churn_model.pkl"
)
print("\nMODEL SAVED SUCCESSFULLY!")
print("\n========== PROJECT EXECUTION COMPLETED ==========")
print("Best Model:", best_model_name)
print("Model Location: models/customer_churn_model.pkl")
print("Results Location: outputs/")