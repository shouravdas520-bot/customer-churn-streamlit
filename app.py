import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

st.title("Customer Churn Prediction for SIM-Only Telecom Plans")
st.write("This app predicts customer churn using Logistic Regression, Decision Tree, and Random Forest models.")

# Load dataset
df = pd.read_csv("churn_dataset.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Clean churn column
df["Churn"] = df["Churn"].astype(str).str.strip()
df["Churn"] = df["Churn"].replace({"True.": "Yes", "True": "Yes", "False.": "No", "False": "No"})

# Encode categorical variables
for col in ["State", "International plan", "Voice mail plan"]:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# Encode target
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# Remove missing values
df = df.dropna()

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=123, stratify=y
)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=123),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=123)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob)
    else:
        auc = None

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1 Score": f1_score(y_test, pred),
        "AUC": auc
    })

results_df = pd.DataFrame(results)

st.subheader("Model Performance Comparison")
st.dataframe(results_df)

# Best model
rf_model = models["Random Forest"]

st.subheader("Random Forest Feature Importance")
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

st.dataframe(importance_df)

fig, ax = plt.subplots()
ax.barh(importance_df["Feature"].head(10), importance_df["Importance"].head(10))
ax.invert_yaxis()
ax.set_xlabel("Importance")
ax.set_title("Top 10 Important Features")
st.pyplot(fig)

# Churn probability
st.subheader("Customer Churn Risk Prediction")

df_results = df.copy()
df_results["Churn Probability"] = rf_model.predict_proba(X)[:, 1]
df_results["Predicted Churn"] = np.where(df_results["Churn Probability"] > 0.5, "Yes", "No")

st.dataframe(df_results.head(20))

high_risk = df_results[df_results["Churn Probability"] > 0.7]

st.subheader("High Risk Customers")
st.write("Customers with churn probability above 0.7")
st.dataframe(high_risk)