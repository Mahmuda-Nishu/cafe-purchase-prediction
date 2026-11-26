"""Predict whether a café customer buys a meal, using tree-based models.

Steps:
  1. Hold out the most recent 20% of transactions (a time-based split,
     like predicting next month from the past).
  2. Compare a baseline, a Decision Tree, a Random Forest and XGBoost.
  3. Retrain the best model (by F1 score) on all data, predict the
     test transactions, and plot the most important features.

Run:  pip install -r requirements.txt
      python predict.py
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

train = pd.read_csv("assignment2train.csv", parse_dates=["DateTime"]).sort_values("DateTime")
test = pd.read_csv("assignment2test.csv", parse_dates=["DateTime"])


def features(df):
    return df.drop(columns=["meal", "id", "DateTime"])


# 1. Time-based split: train on older transactions, validate on the newest 20%
cut = int(len(train) * 0.8)
fit_part, val_part = train.iloc[:cut], train.iloc[cut:]
X_fit, y_fit = features(fit_part), fit_part["meal"]
X_val, y_val = features(val_part), val_part["meal"]

print(f"Transactions: {len(train):,} | meal rate: {train['meal'].mean():.1%}")
print(f"Validation period: {val_part['DateTime'].min():%b %d} to {val_part['DateTime'].max():%b %d, %Y}\n")

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=100, max_depth=8, learning_rate=0.2,
                             random_state=42, eval_metric="logloss"),
}

# 2. Compare models (baseline = always predict "no meal")
rows = []
baseline = np.zeros(len(y_val), dtype=int)
rows.append(["Baseline (always 'no meal')", accuracy_score(y_val, baseline), 0.0, 0.0, 0.0, 0.5])

for name, model in models.items():
    model.fit(X_fit, y_fit)
    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]
    rows.append([name,
                 accuracy_score(y_val, pred),
                 precision_score(y_val, pred, zero_division=0),
                 recall_score(y_val, pred),
                 f1_score(y_val, pred),
                 roc_auc_score(y_val, prob)])

results = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"])
print(results.round(3).to_string(index=False))

# 3. Retrain the best model on all data and predict the test set
best_name = results.iloc[1:].sort_values("F1", ascending=False)["Model"].iloc[0]
best_model = models[best_name]
best_model.fit(features(train), train["meal"])
print(f"\nBest model by F1: {best_name}")

test_pred = best_model.predict(features(test))
pd.DataFrame({"id": test["id"], "meal_prediction": test_pred.astype(int)}).to_csv("predictions.csv", index=False)
joblib.dump(best_model, "modelFit.pkl", compress=3)  # compressed to fit GitHub's upload limit

# Chart: top 10 features
importance = pd.Series(best_model.feature_importances_, index=features(train).columns)
top = importance.sort_values().tail(10)
plt.figure(figsize=(8, 5))
plt.barh(top.index.str.replace("_", " "), top.values, color="#2b6cb0")
plt.title(f"Top 10 Features for Predicting a Meal Purchase ({best_name})", fontsize=12, fontweight="bold")
plt.xlabel("Feature importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
print("Saved: modelFit.pkl, predictions.csv, feature_importance.png")
