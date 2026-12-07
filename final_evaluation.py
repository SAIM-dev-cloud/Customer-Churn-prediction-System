
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ----------------------------------
# 1. Load untouched test data
# ----------------------------------

X_test = pd.read_csv("processed_data/X_test.csv")

y_test = pd.read_csv(
    "processed_data/y_test.csv"
).squeeze()

print("Test data loaded successfully!")
print("Test features:", X_test.shape)
print("Test target:", y_test.shape)

# ----------------------------------
# 2. Load trained models
# ----------------------------------

models = {
    "Original Logistic Regression":
        joblib.load("models/logistic_regression.joblib"),

    "Original Random Forest":
        joblib.load("models/random_forest.joblib"),

    "Optimized Logistic Regression":
        joblib.load("models/optimized_logistic_regression.joblib"),

    "Optimized Random Forest":
        joblib.load("models/optimized_random_forest.joblib")
}

# ----------------------------------
# 3. Load optimized thresholds
# ----------------------------------

thresholds = joblib.load(
    "models/optimized_thresholds.joblib"
)

# Original models use threshold 0.5.
# Optimized models use Day 6 validation thresholds.

model_thresholds = {
    "Original Logistic Regression": 0.5,
    "Original Random Forest": 0.5,
    "Optimized Logistic Regression":
        thresholds["logistic_regression"],
    "Optimized Random Forest":
        thresholds["random_forest"]
}

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

results = []

# ----------------------------------
# 4. Evaluate all models
# ----------------------------------

for name, model in models.items():

    print("\n================================")
    print(name)
    print("================================")

    threshold = model_thresholds[name]

    # Predict probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Apply selected threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(
        y_test, probabilities
    )

    # Print results
    print("Threshold:", round(threshold, 3))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save results
    results.append({
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    display.plot()
    plt.title(name + " - Final Test Results")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"reports/{filename}_final_test.png"
    )

    plt.close()

# ----------------------------------
# 5. Compare all models
# ----------------------------------

results_df = pd.DataFrame(results)

print("\n========== FINAL TEST COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/day7_final_comparison.csv",
    index=False
)

# ----------------------------------
# 6. Select model using validation F1
# ----------------------------------

validation_results = pd.read_csv(
    "reports/day6_optimization_results.csv"
)

best_validation_row = validation_results.loc[
    validation_results["F1 Score"].idxmax()
]

selected_name = best_validation_row["Model"]

if selected_name == "Optimized Random Forest":
    selected_key = "Optimized Random Forest"
    selected_model = models[selected_key]
    selected_threshold = thresholds["random_forest"]

elif selected_name == "Optimized Logistic Regression":
    selected_key = "Optimized Logistic Regression"
    selected_model = models[selected_key]
    selected_threshold = thresholds["logistic_regression"]

else:
    raise ValueError("Unexpected model name in validation results.")

# ----------------------------------
# 7. Save final selected model
# ----------------------------------

final_package = {
    "model": selected_model,
    "threshold": selected_threshold,
    "model_name": selected_key
}

joblib.dump(
    final_package,
    "models/final_churn_model.joblib"
)

print("\n========== SELECTED FINAL MODEL ==========")
print("Model:", selected_key)
print("Validation F1:", best_validation_row["F1 Score"])
print("Selected threshold:", selected_threshold)

print("\nFinal model saved successfully!")

print("\nDay 7 completed!")
