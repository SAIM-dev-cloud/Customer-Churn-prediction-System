
import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# ----------------------------------
# 1. Load processed data
# ----------------------------------

X_train = pd.read_csv("processed_data/X_train.csv")
X_test = pd.read_csv("processed_data/X_test.csv")

y_train = pd.read_csv("processed_data/y_train.csv").squeeze()
y_test = pd.read_csv("processed_data/y_test.csv").squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ----------------------------------
# 2. Create machine learning models
# ----------------------------------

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
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# ----------------------------------
# 3. Train and evaluate models
# ----------------------------------

results = []

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

for name, model in models.items():

    print("\nTraining:", name)

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Get churn probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    # Print results
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    display.plot()
    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"reports/{filename}_confusion_matrix.png"
    )
    plt.close()

    # Save trained model
    joblib.dump(
        model,
        f"models/{filename}.joblib"
    )

    print("Model saved successfully!")

# ----------------------------------
# 4. Compare all models
# ----------------------------------

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# ----------------------------------
# 5. Display best model by F1 Score
# ----------------------------------

best_model = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\nBest model based on F1 Score:")
print(best_model)

print("\nAll models trained successfully!")
