
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

import joblib
import os

# ----------------------------------
# 1. Load the dataset
# ----------------------------------

data = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Original dataset shape:", data.shape)

# ----------------------------------
# 2. Clean TotalCharges
# ----------------------------------

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

print("\nMissing values before cleaning:")
print(data.isnull().sum())

# ----------------------------------
# 3. Remove unnecessary column
# ----------------------------------

data.drop("customerID", axis=1, inplace=True)

# ----------------------------------
# 4. Convert target column
# ----------------------------------

data["Churn"] = data["Churn"].map({
    "Yes": 1,
    "No": 0
})

# ----------------------------------
# 5. Separate features and target
# ----------------------------------

X = data.drop("Churn", axis=1)
y = data["Churn"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# ----------------------------------
# 6. Identify column types
# ----------------------------------

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical features:", numerical_features)
print("\nCategorical features:", categorical_features)

# ----------------------------------
# 7. Split the dataset
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# ----------------------------------
# 8. Numerical preprocessing
# ----------------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# ----------------------------------
# 9. Categorical preprocessing
# ----------------------------------

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        drop="first",
        sparse_output=False
    ))
])

# ----------------------------------
# 10. Combine preprocessing
# ----------------------------------

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ----------------------------------
# 11. Fit on training data only
# ----------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

# ----------------------------------
# 12. Create output folders
# ----------------------------------

os.makedirs("processed_data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ----------------------------------
# 13. Get processed column names
# ----------------------------------

feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# ----------------------------------
# 14. Save processed data
# ----------------------------------

X_train_df.to_csv(
    "processed_data/X_train.csv", index=False
)

X_test_df.to_csv(
    "processed_data/X_test.csv", index=False
)

y_train.to_csv(
    "processed_data/y_train.csv", index=False
)

y_test.to_csv(
    "processed_data/y_test.csv", index=False
)

joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)

# ----------------------------------
# 15. Final information
# ----------------------------------

print("\nPreprocessing completed successfully!")

print("\nFinal training shape:", X_train_processed.shape)
print("Final testing shape:", X_test_processed.shape)

print("\nNumber of training customers:", len(y_train))
print("Number of testing customers:", len(y_test))

print("\nTarget distribution in training data:")
print(y_train.value_counts(normalize=True))

print("\nSaved processed data and preprocessing model.")
