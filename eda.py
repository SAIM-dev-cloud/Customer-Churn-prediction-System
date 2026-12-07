
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Basic preparation for analysis
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# Create reports folder if it doesn't exist
import os
os.makedirs("reports", exist_ok=True)

# Count customers in each churn category
print("\nCUSTOMER CHURN COUNT")
print(data["Churn"].value_counts())

# Calculate percentages
print("\nCUSTOMER CHURN PERCENTAGE")
print(data["Churn"].value_counts(normalize=True) * 100)

# Create a count plot
plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")

plt.savefig("reports/churn_distribution.png")
plt.show()


# Analyze customer tenure

plt.figure(figsize=(9, 5))

sns.histplot(
    data=data,
    x="tenure",
    hue="Churn",
    bins=30,
    multiple="stack"
)

plt.title("Customer Tenure vs Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.savefig("reports/tenure_distribution.png")
plt.show()





# Analyze contract type and churn

plt.figure(figsize=(9, 5))

sns.countplot(
    data=data,
    x="Contract",
    hue="Churn"
)

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("reports/contract_churn.png")
plt.show()



# Analyze monthly charges and churn

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=data,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.savefig("reports/monthly_charges.png")
plt.show()


# Analyze internet service and churn

plt.figure(figsize=(9, 5))

sns.countplot(
    data=data,
    x="InternetService",
    hue="Churn"
)

plt.title("Internet Service vs Customer Churn")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.savefig("reports/internet_service.png")
plt.show()



# Select numerical columns
numerical_data = data[
    ["tenure", "MonthlyCharges", "TotalCharges"]
]

# Calculate correlation
correlation = numerical_data.corr()

# Display heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Numerical Features")

plt.savefig("reports/correlation_heatmap.png")
plt.show()



# Calculate churn rate by contract type

contract_churn = (
    data.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print("\nCHURN RATE BY CONTRACT TYPE")
print(contract_churn.sort_values(ascending=False))


# Calculate churn rate by internet service

internet_churn = (
    data.groupby("InternetService")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print("\nCHURN RATE BY INTERNET SERVICE")
print(internet_churn.sort_values(ascending=False))
