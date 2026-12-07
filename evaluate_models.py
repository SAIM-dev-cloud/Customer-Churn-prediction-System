
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

# ----------------------------------
# 1. Load testing data
# ----------------------------------

X_test = pd.read_csv("processed_data/X_test.csv")
y_test = pd.read_csv("processed_data/y_test.csv").squeeze()

print("Testing data loaded successfully!")
print("Testing shape:", X_test.shape)

# ----------------------------------
# 2. Load trained models
# ----------------------------------

models = {
    "Logistic Regression": joblib.load(
        "models/logistic_regression.joblib"
    ),

    "Decision Tree": joblib.load(
        "models/decision_tree.joblib"
    ),

    "Random Forest": joblib.load(
        "models/random_forest.joblib"
    )
}

os.makedirs("reports", exist_ok=True)

# ----------------------------------
# 3. Evaluate models
# ----------------------------------

results = {}

for name, model in models.items():

    print("\n==========", name, "==========")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    }

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

# ----------------------------------
# 4. Create comparison table
# ----------------------------------

comparison = pd.DataFrame(results).T

print("\n========== FINAL COMPARISON ==========")
print(comparison)

comparison.to_csv("reports/day5_model_evaluation.csv")

# ----------------------------------
# 5. Plot ROC curves
# ----------------------------------

plt.figure(figsize=(9, 6))

for name, model in models.items():

    probabilities = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_value = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_value:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()

plt.savefig("reports/roc_curve_comparison.png")
plt.show()

# ----------------------------------
# 6. Feature importance
# ----------------------------------

# Random Forest feature importance

rf_model = models["Random Forest"]

feature_importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(feature_importance.head(15).to_string(index=False))

feature_importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Plot top 15 features

top_features = feature_importance.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.title("Random Forest - Top 15 Features")

plt.tight_layout()

plt.savefig("reports/feature_importance.png")
plt.show()

print("\nDay 5 evaluation completed successfully!")
