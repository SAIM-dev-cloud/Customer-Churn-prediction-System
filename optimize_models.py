
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ----------------------------------
# 1. Load processed training data
# ----------------------------------

X_train = pd.read_csv("processed_data/X_train.csv")

y_train = pd.read_csv(
    "processed_data/y_train.csv"
).squeeze()

print("Training data loaded!")
print("Features:", X_train.shape)
print("Target:", y_train.shape)

# ----------------------------------
# 2. Create fitting and validation sets
# ----------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nModel fitting data:", X_fit.shape)
print("Validation data:", X_val.shape)

# ----------------------------------
# 3. Define cross-validation
# ----------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ----------------------------------
# 4. Optimize Random Forest
# ----------------------------------

print("\nOptimizing Random Forest...")

rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_params = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

rf_search = GridSearchCV(
    estimator=rf,
    param_grid=rf_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

rf_search.fit(X_fit, y_fit)

print("\nBest Random Forest parameters:")
print(rf_search.best_params_)

print("Best cross-validation F1:")
print(rf_search.best_score_)

# ----------------------------------
# 5. Optimize Logistic Regression
# ----------------------------------

print("\nOptimizing Logistic Regression...")

lr = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

lr_params = {
    "C": [0.01, 0.1, 1, 10],
    "solver": ["lbfgs"]
}

lr_search = GridSearchCV(
    estimator=lr,
    param_grid=lr_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

lr_search.fit(X_fit, y_fit)

print("\nBest Logistic Regression parameters:")
print(lr_search.best_params_)

print("Best cross-validation F1:")
print(lr_search.best_score_)

# ----------------------------------
# 6. Get validation probabilities
# ----------------------------------

rf_probabilities = rf_search.best_estimator_.predict_proba(
    X_val
)[:, 1]

lr_probabilities = lr_search.best_estimator_.predict_proba(
    X_val
)[:, 1]

# ----------------------------------
# 7. Find the best threshold
# ----------------------------------

def find_best_threshold(y_true, probabilities):

    best_threshold = 0.5
    best_f1 = 0

    for threshold in np.arange(0.20, 0.81, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold, best_f1


rf_threshold, rf_f1 = find_best_threshold(
    y_val,
    rf_probabilities
)

lr_threshold, lr_f1 = find_best_threshold(
    y_val,
    lr_probabilities
)

print("\nRandom Forest best threshold:", rf_threshold)
print("Random Forest validation F1:", rf_f1)

print("\nLogistic Regression best threshold:", lr_threshold)
print("Logistic Regression validation F1:", lr_f1)

# ----------------------------------
# 8. Compare validation performance
# ----------------------------------

def evaluate_validation(name, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_val, probabilities
        )
    }


results = [
    evaluate_validation(
        "Optimized Random Forest",
        rf_probabilities,
        rf_threshold
    ),

    evaluate_validation(
        "Optimized Logistic Regression",
        lr_probabilities,
        lr_threshold
    )
]

results_df = pd.DataFrame(results)

print("\n========== VALIDATION COMPARISON ==========")
print(results_df.to_string(index=False))

# ----------------------------------
# 9. Refit optimized models on all
#    original training data
# ----------------------------------

best_rf = RandomForestClassifier(
    **rf_search.best_params_,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

best_lr = LogisticRegression(
    **lr_search.best_params_,
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

best_rf.fit(X_train, y_train)
best_lr.fit(X_train, y_train)

# ----------------------------------
# 10. Save optimized models
# ----------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    best_rf,
    "models/optimized_random_forest.joblib"
)

joblib.dump(
    best_lr,
    "models/optimized_logistic_regression.joblib"
)

joblib.dump(
    {
        "random_forest": rf_threshold,
        "logistic_regression": lr_threshold
    },
    "models/optimized_thresholds.joblib"
)

results_df.to_csv(
    "reports/day6_optimization_results.csv",
    index=False
)

print("\nOptimized models saved successfully!")
print("Day 6 completed!")
