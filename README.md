# Customer Churn Prediction System

An end-to-end machine learning system that identifies customers at risk of leaving a service so businesses can take proactive retention action. Includes data preprocessing, model training and evaluation, artifact persistence (`joblib`), and an interactive **Streamlit** interface for real-time predictions.

## Key Features
- **Data Preprocessing & Feature Engineering:** Cleans missing values, encodes categorical variables, and scales numerical features cleanly without data leakage.
- **Exploratory Data Analysis (EDA):** Visualizes distributions, correlations, and key behavioral or billing drivers behind churn.
- **Model Training & Evaluation:** Compares classification models (such as Logistic Regression, Random Forest, and Gradient Boosting) using **Recall**, **Precision**, **F1-Score**, and **ROC-AUC**.
- **Model Persistence:** Exports trained models and preprocessors via `joblib` for reproducible inference.
- **Interactive App:** Provides a Streamlit UI to score individual customer profiles or batch inputs.

## Tech Stack
- **Language:** Python
- **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn`, `joblib`
- **Web Interface:** `streamlit`

## Project Structure
```text
customer-churn-prediction-system/
├── data/               # Raw and processed datasets
├── notebooks/          # EDA and experimentation notebooks
├── src/                # Preprocessing, training, and evaluation scripts
├── models/             # Saved model and scaler artifacts (.joblib)
├── app.py              # Streamlit prediction app
├── requirements.txt    # Python dependencies
└── README.md
