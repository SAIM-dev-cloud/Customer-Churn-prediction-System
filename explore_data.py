
import pandas as pd

# Load dataset
data = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Display first five records
print("\nFIRST FIVE RECORDS")
print(data.head())

# Display dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Check data types
print("\nDATA TYPES")
print(data.dtypes)

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Check churn distribution
print("\nCHURN DISTRIBUTION")
print(data["Churn"].value_counts())

# Check statistical information
print("\nSTATISTICS")
print(data.describe())
