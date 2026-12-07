
import customtkinter as ctk
import pandas as pd
import joblib

from pathlib import Path
from tkinter import messagebox, filedialog
import sys

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))

COLORS = {
    "background": "#101827",
    "sidebar": "#0B1220",
    "card": "#1C293B",
    "card_hover": "#26364B",
    "primary": "#3B82F6",
    "accent": "#60A5FA",
    "text": "#F1F5F9",
    "secondary": "#94A3B8",
    "border": "#334155",
    "success": "#22C55E",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "chart_blue": "#3B82F6",
    "chart_green": "#22C55E",
    "chart_gray": "#475569"
}

FONT = "Segoe UI"


# =====================================================
# 2. LOAD PROJECT DATA
# =====================================================

def load_csv(filename):

    path = BASE_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return None


def load_project_data():

    data = {
        "model": None,
        "model_name": "Unavailable",
        "threshold": None,
        "total_customers": 0,
        "churn_rate": None,
        "churned": 0,
        "retained": 0,
        "comparison": None,
        "feature_importance": None
    }

    # Load final model
    model_path = BASE_DIR / "models" / "final_churn_model.joblib"

    if model_path.exists():

        try:
            bundle = joblib.load(model_path)

            data["model"] = bundle["model"]
            data["model_name"] = bundle["model_name"]
            data["threshold"] = bundle["threshold"]

        except Exception as error:
            print("Model loading error:", error)

    # Load training and testing targets
    y_train = load_csv("processed_data/y_train.csv")
    y_test = load_csv("processed_data/y_test.csv")

    if y_train is not None and y_test is not None:

        targets = pd.concat(
            [y_train.iloc[:, -1], y_test.iloc[:, -1]],
            ignore_index=True
        )

        data["total_customers"] = len(targets)

        data["churned"] = int(targets.sum())

        data["retained"] = int(len(targets) - targets.sum())

        if len(targets) > 0:
            data["churn_rate"] = (
                targets.mean() * 100
            )

    # Load model comparison report
    data["comparison"] = load_csv(
        "reports/day7_final_comparison.csv"
    )

    # Load feature importance report
    data["feature_importance"] = load_csv(
        "reports/feature_importance.csv"
    )

    return data



PROJECT_DATA = load_project_data()

PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.joblib"
try:
    PREPROCESSOR = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
except Exception as error:
    print("Preprocessor loading error:", error)
    PREPROCESSOR = None


def clean_saved_features(frame):
    if frame is None:
        return None
    return frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed:")]


X_TEST = clean_saved_features(load_csv("processed_data/X_test.csv"))
Y_TEST_FRAME = load_csv("processed_data/y_test.csv")
Y_TEST = (
    Y_TEST_FRAME.iloc[:, -1].astype(int)
    if Y_TEST_FRAME is not None and not Y_TEST_FRAME.empty
    else None
)


# Raw input schema used by the saved preprocessing pipeline.
RAW_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
BATCH_RESULTS = None
BATCH_SOURCE_NAME = None


def prepare_batch_input(uploaded_df):
    """Validate a raw customer CSV and return model-ready raw features."""
    if uploaded_df is None or uploaded_df.empty:
        raise ValueError("The CSV file is empty or contains no customer rows.")

    cleaned = uploaded_df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    cleaned = cleaned.loc[:, ~cleaned.columns.astype(str).str.startswith("Unnamed:")]
    if cleaned.columns.duplicated().any():
        duplicates = cleaned.columns[cleaned.columns.duplicated()].tolist()
        raise ValueError(
            "Your CSV contains duplicate column names after removing extra spaces: "
            + ", ".join(duplicates)
        )

    # Ignore common target columns during prediction, but preserve the original CSV
    # in the exported results.
    missing = [col for col in RAW_FEATURES if col not in cleaned.columns]
    if missing:
        raise ValueError(
            "Your CSV is missing required columns:\n\n"
            + ", ".join(missing)
            + "\n\nUse a dataset with the IBM Telco customer feature schema."
        )

    features = cleaned[RAW_FEATURES].copy()

    for col in NUMERIC_FEATURES:
        original = features[col]
        numeric = pd.to_numeric(original, errors="coerce")
        nonblank = original.astype(str).str.strip().ne("") & original.notna()
        invalid = nonblank & numeric.isna()
        if invalid.any():
            examples = original[invalid].astype(str).head(5).tolist()
            raise ValueError(
                f"Column '{col}' contains invalid numeric values. "
                f"Examples: {examples}"
            )
        features[col] = numeric

    if not features["SeniorCitizen"].dropna().isin([0, 1]).all():
        raise ValueError("SeniorCitizen must contain only 0 or 1 (or blank values).")

    tenure = features["tenure"].dropna()
    if ((tenure < 0) | (tenure > 72)).any():
        raise ValueError("Tenure values must be between 0 and 72 months.")

    for col in ["MonthlyCharges", "TotalCharges"]:
        if (features[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot contain negative values.")

    return cleaned, features


def predict_batch_dataframe(uploaded_df):
    """Return original customer rows plus model predictions and probabilities."""
    if PROJECT_DATA["model"] is None:
        raise RuntimeError("The saved final model is not available.")
    if PREPROCESSOR is None:
        raise RuntimeError("The saved preprocessing pipeline is not available.")
    if not hasattr(PROJECT_DATA["model"], "predict_proba"):
        raise RuntimeError("The saved model does not support probability prediction.")

    original, features = prepare_batch_input(uploaded_df)
    transformed = PREPROCESSOR.transform(features)
    probabilities = PROJECT_DATA["model"].predict_proba(transformed)[:, 1]
    threshold = float(PROJECT_DATA["threshold"] if PROJECT_DATA["threshold"] is not None else 0.5)
    predictions = (probabilities >= threshold).astype(int)

    results = original.copy()
    results["ChurnPrediction"] = [
        "Churn" if value == 1 else "Stay" for value in predictions
    ]
    results["ChurnProbability"] = probabilities.round(6)
    results["RiskLevel"] = [
        "High (predicted churn)" if prediction == 1 else "Low (predicted stay)"
        for prediction in predictions
    ]
    results["DecisionThreshold"] = threshold
    return results


# =====================================================
# 3. MAIN APPLICATION WINDOW
# =====================================================

app = ctk.CTk()

app.title("Churn Intelligence | Enterprise Analytics")

app.geometry("1440x900")
app.minsize(1150, 750)

app.configure(
    fg_color=COLORS["background"]
)


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def create_label(parent, text, size=13, color=None, weight="normal"):

    return ctk.CTkLabel(
        parent,
        text=text,
        font=(FONT, size, weight),
        text_color=color or COLORS["text"],
        anchor="w"
    )


def create_card(parent, title, value, description, accent=None):

    card = ctk.CTkFrame(
        parent,
        fg_color=COLORS["card"],
        corner_radius=12,
        border_width=1,
        border_color=COLORS["border"]
    )

    card.grid_columnconfigure(0, weight=1)

    create_label(
        card,
        title.upper(),
        11,
        COLORS["secondary"],
        "bold"
    ).grid(
        row=0,
        column=0,
        sticky="w",
        padx=20,
        pady=(18, 8)
    )

    create_label(
        card,
        value,
        27,
        accent or COLORS["text"],
        "bold"
    ).grid(
        row=1,
        column=0,
        sticky="w",
        padx=20,
        pady=2
    )

    create_label(
        card,
        description,
        11,
        COLORS["secondary"]
    ).grid(
        row=2,
        column=0,
        sticky="w",
        padx=20,
        pady=(5, 18)
    )

    return card


def clear_content():

    for widget in content_area.winfo_children():
        widget.destroy()


# =====================================================
# 5. SIDEBAR
# =====================================================

sidebar = ctk.CTkFrame(
    app,
    width=245,
    corner_radius=0,
    fg_color=COLORS["sidebar"]
)

sidebar.pack(
    side="left",
    fill="y"
)

sidebar.pack_propagate(False)


# BRAND SECTION

brand_frame = ctk.CTkFrame(
    sidebar,
    fg_color="transparent"
)

brand_frame.pack(
    fill="x",
    padx=22,
    pady=(30, 35)
)

create_label(
    brand_frame,
    "CHURN",
    24,
    COLORS["text"],
    "bold"
).pack(anchor="w")

create_label(
    brand_frame,
    "INTELLIGENCE",
    24,
    COLORS["accent"],
    "bold"
).pack(anchor="w")

create_label(
    brand_frame,
    "ENTERPRISE ANALYTICS",
    9,
    COLORS["secondary"],
    "bold"
).pack(anchor="w", pady=(8, 0))


# NAVIGATION SECTION

create_label(
    sidebar,
    "WORKSPACE",
    10,
    COLORS["secondary"],
    "bold"
).pack(
    anchor="w",
    padx=22,
    pady=(0, 12)
)


# =====================================================
# 6. MAIN CONTENT AREA
# =====================================================

main_area = ctk.CTkFrame(
    app,
    fg_color=COLORS["background"],
    corner_radius=0
)

main_area.pack(
    side="right",
    fill="both",
    expand=True
)


# TOP HEADER

header = ctk.CTkFrame(
    main_area,
    height=75,
    fg_color=COLORS["background"],
    corner_radius=0
)

header.pack(
    fill="x",
    padx=30,
    pady=(20, 10)
)

header.pack_propagate(False)

header_title = create_label(
    header,
    "Dashboard Overview",
    25,
    COLORS["text"],
    "bold"
)

header_title.pack(
    side="left",
    pady=15
)

status_text = (
    "●  MODEL ONLINE"
    if PROJECT_DATA["model"] is not None
    else "●  MODEL NOT FOUND"
)

status_color = (
    COLORS["success"]
    if PROJECT_DATA["model"] is not None
    else COLORS["danger"]
)

create_label(
    header,
    status_text,
    11,
    status_color,
    "bold"
).pack(
    side="right",
    pady=20
)


# SCROLLABLE CONTENT

content_area = ctk.CTkScrollableFrame(
    main_area,
    fg_color=COLORS["background"],
    corner_radius=0
)

content_area.pack(
    fill="both",
    expand=True,
    padx=30,
    pady=(0, 20)
)


# =====================================================
# 7. DASHBOARD PAGE
# =====================================================

def show_dashboard():

    clear_content()

    header_title.configure(
        text="Dashboard Overview"
    )

    # INTRODUCTION

    create_label(
        content_area,
        "Welcome to Churn Intelligence",
        19,
        COLORS["text"],
        "bold"
    ).pack(
        anchor="w",
        pady=(5, 5)
    )

    create_label(
        content_area,
        "Monitor customer behavior, analyze churn patterns "
        "and evaluate your machine learning model.",
        12,
        COLORS["secondary"]
    ).pack(
        anchor="w",
        pady=(0, 22)
    )

    # ---------------------------------------------
    # KPI CARDS
    # ---------------------------------------------

    kpi_frame = ctk.CTkFrame(
        content_area,
        fg_color="transparent"
    )

    kpi_frame.pack(
        fill="x",
        pady=(0, 20)
    )

    for column_index in range(4):
        kpi_frame.grid_columnconfigure(column_index, weight=1, uniform="kpi")

    total = PROJECT_DATA["total_customers"]

    churn_rate = PROJECT_DATA["churn_rate"]

    churned = PROJECT_DATA["churned"]

    retained = PROJECT_DATA["retained"]

    threshold = PROJECT_DATA["threshold"]

    kpis = [
        (
            "Total Customers",
            f"{total:,}" if total else "N/A",
            "Customers in saved dataset",
            COLORS["text"]
        ),
        (
            "Churned Customers",
            f"{churned:,}" if total else "N/A",
            "Customers who left",
            COLORS["danger"]
        ),
        (
            "Retention Rate",
            f"{100 - churn_rate:.1f}%"
            if churn_rate is not None else "N/A",
            "Customers retained",
            COLORS["success"]
        ),
        (
            "Churn Threshold",
            f"{threshold:.2f}"
            if threshold is not None else "N/A",
            "Optimized decision threshold",
            COLORS["accent"]
        )
    ]

    for index, (title, value, desc, accent) in enumerate(kpis):

        card = create_card(
            kpi_frame,
            title,
            value,
            desc,
            accent
        )

        card.grid(
            row=0,
            column=index,
            sticky="nsew",
            padx=6,
            pady=5
        )

    # ---------------------------------------------
    # CHARTS SECTION
    # ---------------------------------------------

    charts_frame = ctk.CTkFrame(
        content_area,
        fg_color="transparent"
    )

    charts_frame.pack(
        fill="x",
        pady=(0, 20)
    )

    for column_index in range(2):
        charts_frame.grid_columnconfigure(column_index, weight=1, uniform="charts")

    # CHURN DISTRIBUTION CARD

    churn_card = ctk.CTkFrame(
        charts_frame,
        fg_color=COLORS["card"],
        corner_radius=12,
        border_width=1,
        border_color=COLORS["border"]
    )

    churn_card.grid(
        row=0,
        column=0,
        sticky="nsew",
        padx=6,
        pady=5
    )

    create_label(
        churn_card,
        "Customer Churn Distribution",
        15,
        COLORS["text"],
        "bold"
    ).pack(
        anchor="w",
        padx=18,
        pady=(18, 0)
    )

    if total > 0:

        fig, ax = plt.subplots(
            figsize=(5, 3.1),
            dpi=100
        )

        fig.patch.set_facecolor(COLORS["card"])
        ax.set_facecolor(COLORS["card"])

        ax.pie(
            [churned, retained],
            colors=[
                COLORS["chart_blue"],
                COLORS["chart_gray"]
            ],
            startangle=90,
            counterclock=False,
            wedgeprops={
                "width": 0.35,
                "edgecolor": COLORS["card"],
                "linewidth": 3
            }
        )

        ax.text(
            0,
            0,
            f"{churn_rate:.1f}%\nChurn",
            ha="center",
            va="center",
            color=COLORS["text"],
            fontsize=15,
            fontweight="bold"
        )

        ax.legend(
            ["Churned", "Retained"],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
            frameon=False,
            labelcolor=COLORS["secondary"],
            fontsize=9
        )

        ax.axis("equal")

        fig.tight_layout(pad=1)

        canvas = FigureCanvasTkAgg(
            fig,
            master=churn_card
        )

        canvas.draw()

        canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=10,
            pady=5
        )

        plt.close(fig)

    else:

        create_label(
            churn_card,
            "Customer target files were not found.",
            12,
            COLORS["warning"]
        ).pack(padx=18, pady=40)

    # MODEL INFORMATION CARD

    model_card = ctk.CTkFrame(
        charts_frame,
        fg_color=COLORS["card"],
        corner_radius=12,
        border_width=1,
        border_color=COLORS["border"]
    )

    model_card.grid(
        row=0,
        column=1,
        sticky="nsew",
        padx=6,
        pady=5
    )

    create_label(
        model_card,
        "Active Machine Learning Model",
        15,
        COLORS["text"],
        "bold"
    ).pack(
        anchor="w",
        padx=20,
        pady=(20, 18)
    )

    model_details = [
        ("Selected Model", PROJECT_DATA["model_name"]),
        (
            "Model Status",
            "Loaded successfully"
            if PROJECT_DATA["model"] is not None
            else "Not available"
        ),
        (
            "Decision Threshold",
            f"{threshold:.3f}"
            if threshold is not None else "Unavailable"
        ),
        ("Application Mode", "Local Desktop"),
        ("Internet Required", "No")
    ]

    for label, value in model_details:

        row = ctk.CTkFrame(
            model_card,
            fg_color="transparent"
        )

        row.pack(
            fill="x",
            padx=20,
            pady=9
        )

        create_label(
            row,
            label,
            12,
            COLORS["secondary"]
        ).pack(side="left")

        create_label(
            row,
            str(value),
            12,
            COLORS["text"],
            "bold"
        ).pack(side="right")

        ctk.CTkFrame(
            model_card,
            height=1,
            fg_color=COLORS["border"]
        ).pack(
            fill="x",
            padx=20
        )

    # ---------------------------------------------
    # MODEL PERFORMANCE TABLE
    # ---------------------------------------------

    performance_card = ctk.CTkFrame(
        content_area,
        fg_color=COLORS["card"],
        corner_radius=12,
        border_width=1,
        border_color=COLORS["border"]
    )

    performance_card.pack(
        fill="x",
        padx=6,
        pady=(0, 20)
    )

    create_label(
        performance_card,
        "Model Performance Comparison",
        16,
        COLORS["text"],
        "bold"
    ).pack(
        anchor="w",
        padx=20,
        pady=(20, 5)
    )

    create_label(
        performance_card,
        "Results from your final Day 7 test evaluation.",
        11,
        COLORS["secondary"]
    ).pack(
        anchor="w",
        padx=20,
        pady=(0, 15)
    )

    comparison = PROJECT_DATA["comparison"]

    if comparison is not None and not comparison.empty:

        display_df = comparison.copy()

        table_frame = ctk.CTkFrame(
            performance_card,
            fg_color="transparent"
        )

        table_frame.pack(
            fill="x",
            padx=15,
            pady=(0, 18)
        )

        # Limit displayed columns to keep the table readable
        display_df = display_df.iloc[:, :7]

        for col_index, column in enumerate(display_df.columns):

            create_label(
                table_frame,
                str(column),
                11,
                COLORS["accent"],
                "bold"
            ).grid(
                row=0,
                column=col_index,
                sticky="w",
                padx=8,
                pady=10
            )

        for row_index, (_, row) in enumerate(
            display_df.iterrows(),
            start=1
        ):

            for col_index, value in enumerate(row):

                if isinstance(value, float):
                    value = f"{value:.4f}"

                create_label(
                    table_frame,
                    str(value),
                    11,
                    COLORS["text"]
                ).grid(
                    row=row_index,
                    column=col_index,
                    sticky="w",
                    padx=8,
                    pady=8
                )

            ctk.CTkFrame(
                table_frame,
                height=1,
                fg_color=COLORS["border"]
            ).grid(
                row=row_index + 1,
                column=0,
                columnspan=len(display_df.columns),
                sticky="ew"
            )

    else:

        create_label(
            performance_card,
            "Day 7 comparison report not found.",
            12,
            COLORS["warning"]
        ).pack(
            anchor="w",
            padx=20,
            pady=(5, 20)
        )

    # ---------------------------------------------
    # FEATURE IMPORTANCE
    # ---------------------------------------------

    feature_card = ctk.CTkFrame(
        content_area,
        fg_color=COLORS["card"],
        corner_radius=12,
        border_width=1,
        border_color=COLORS["border"]
    )

    feature_card.pack(
        fill="x",
        padx=6,
        pady=(0, 20)
    )

    create_label(
        feature_card,
        "Top Customer Churn Factors",
        16,
        COLORS["text"],
        "bold"
    ).pack(
        anchor="w",
        padx=20,
        pady=(20, 5)
    )

    create_label(
        feature_card,
        "Feature importance from your saved Random Forest analysis.",
        11,
        COLORS["secondary"]
    ).pack(
        anchor="w",
        padx=20,
        pady=(0, 10)
    )

    importance = PROJECT_DATA["feature_importance"]

    if importance is not None and not importance.empty:

        numeric_cols = importance.select_dtypes(
            include="number"
        ).columns.tolist()

        text_cols = importance.select_dtypes(
            exclude="number"
        ).columns.tolist()

        if numeric_cols and text_cols:

            importance_col = next(
                (
                    col for col in numeric_cols
                    if "importance" in col.lower()
                ),
                numeric_cols[0]
            )

            feature_col = text_cols[0]

            chart_data = importance[
                [feature_col, importance_col]
            ].copy()

            chart_data = chart_data.sort_values(
                importance_col,
                ascending=True
            ).tail(10)

            fig, ax = plt.subplots(
                figsize=(9, 3.8),
                dpi=100
            )

            fig.patch.set_facecolor(COLORS["card"])
            ax.set_facecolor(COLORS["card"])

            ax.barh(
                chart_data[feature_col].astype(str),
                chart_data[importance_col],
                color=COLORS["chart_blue"],
                height=0.65
            )

            ax.tick_params(
                colors=COLORS["secondary"],
                labelsize=9
            )

            ax.xaxis.label.set_color(COLORS["secondary"])

            ax.set_xlabel(
                "Feature Importance",
                fontsize=9
            )

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.grid(
                axis="x",
                color=COLORS["border"],
                alpha=0.5
            )

            ax.set_axisbelow(True)

            fig.tight_layout(pad=1.5)

            canvas = FigureCanvasTkAgg(
                fig,
                master=feature_card
            )

            canvas.draw()

            canvas.get_tk_widget().pack(
                fill="both",
                expand=True,
                padx=15,
                pady=(0, 15)
            )

            plt.close(fig)

        else:

            create_label(
                feature_card,
                "Could not identify feature and importance columns.",
                12,
                COLORS["warning"]
            ).pack(padx=20, pady=20)

    else:

        create_label(
            feature_card,
            "Feature importance report not found.",
            12,
            COLORS["warning"]
        ).pack(padx=20, pady=20)


# =====================================================
# 8. NAVIGATION BUTTONS
# =====================================================


def add_page_intro(title, subtitle):
    create_label(content_area, title, 22, COLORS["text"], "bold").pack(anchor="w", pady=(8, 5))
    create_label(content_area, subtitle, 12, COLORS["secondary"]).pack(anchor="w", pady=(0, 20))


def add_info_panel(parent, title, body):
    panel = ctk.CTkFrame(parent, fg_color=COLORS["card"], corner_radius=12,
                         border_width=1, border_color=COLORS["border"])
    panel.pack(fill="x", padx=5, pady=7)
    create_label(panel, title, 14, COLORS["accent"], "bold").pack(anchor="w", padx=18, pady=(16, 7))
    create_label(panel, body, 12, COLORS["text"]).pack(anchor="w", padx=18, pady=(0, 16))
    return panel


def show_predict_page():
    clear_content()
    header_title.configure(text="Predict Customer Churn")
    add_page_intro(
        "Customer Churn Prediction",
        "Enter a customer's details to estimate the likelihood that they will leave the service."
    )

    if PROJECT_DATA["model"] is None or PREPROCESSOR is None:
        add_info_panel(content_area, "Prediction components unavailable",
                       "The final model or preprocessing pipeline could not be loaded. "
                       "Check models/final_churn_model.joblib and models/preprocessor.joblib.")
        return

    form_card = ctk.CTkFrame(content_area, fg_color=COLORS["card"], corner_radius=12,
                             border_width=1, border_color=COLORS["border"])
    form_card.pack(fill="x", padx=5, pady=(0, 15))
    create_label(form_card, "Customer Information", 16, COLORS["text"], "bold").pack(
        anchor="w", padx=20, pady=(18, 4))
    create_label(form_card, "Provide the customer's service, account and billing details.",
                 11, COLORS["secondary"]).pack(anchor="w", padx=20, pady=(0, 15))

    fields = [
        ("gender", "Gender", ["Female", "Male"], "option"),
        ("SeniorCitizen", "Senior Citizen", ["0 - No", "1 - Yes"], "option"),
        ("Partner", "Has Partner", ["Yes", "No"], "option"),
        ("Dependents", "Has Dependents", ["Yes", "No"], "option"),
        ("tenure", "Tenure (months)", None, "number"),
        ("PhoneService", "Phone Service", ["Yes", "No"], "option"),
        ("MultipleLines", "Multiple Lines", ["No phone service", "No", "Yes"], "option"),
        ("InternetService", "Internet Service", ["DSL", "Fiber optic", "No"], "option"),
        ("OnlineSecurity", "Online Security", ["No internet service", "No", "Yes"], "option"),
        ("OnlineBackup", "Online Backup", ["No internet service", "No", "Yes"], "option"),
        ("DeviceProtection", "Device Protection", ["No internet service", "No", "Yes"], "option"),
        ("TechSupport", "Tech Support", ["No internet service", "No", "Yes"], "option"),
        ("StreamingTV", "Streaming TV", ["No internet service", "No", "Yes"], "option"),
        ("StreamingMovies", "Streaming Movies", ["No internet service", "No", "Yes"], "option"),
        ("Contract", "Contract", ["Month-to-month", "One year", "Two year"], "option"),
        ("PaperlessBilling", "Paperless Billing", ["Yes", "No"], "option"),
        ("PaymentMethod", "Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], "option"),
        ("MonthlyCharges", "Monthly Charges", None, "number"),
        ("TotalCharges", "Total Charges", None, "number"),
    ]
    defaults = {
        "gender": "Female", "SeniorCitizen": "0 - No", "Partner": "No",
        "Dependents": "No", "tenure": "12", "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": "70.00",
        "TotalCharges": "840.00"
    }

    form_grid = ctk.CTkFrame(form_card, fg_color="transparent")
    form_grid.pack(fill="x", padx=16, pady=(0, 12))
    for col in range(2):
        form_grid.grid_columnconfigure(col, weight=1, uniform="form")

    field_widgets = {}
    for index, (key, label, options, kind) in enumerate(fields):
        cell = ctk.CTkFrame(form_grid, fg_color="transparent")
        cell.grid(row=index // 2, column=index % 2, sticky="ew", padx=7, pady=7)
        create_label(cell, label, 11, COLORS["secondary"], "bold").pack(anchor="w", pady=(0, 5))

        if kind == "option":
            widget = ctk.CTkOptionMenu(
                cell, values=options, height=36, fg_color="#26364B",
                button_color=COLORS["primary"], button_hover_color="#2563EB",
                text_color=COLORS["text"], dropdown_fg_color=COLORS["card"],
                dropdown_text_color=COLORS["text"]
            )
            widget.set(defaults[key])
        else:
            widget = ctk.CTkEntry(
                cell, height=36, fg_color="#26364B", border_color=COLORS["border"],
                text_color=COLORS["text"], placeholder_text="Enter a number"
            )
            widget.insert(0, defaults[key])
        widget.pack(fill="x")
        field_widgets[key] = widget

    result_panel = ctk.CTkFrame(content_area, fg_color=COLORS["card"], corner_radius=12,
                                 border_width=1, border_color=COLORS["border"])
    result_panel.pack(fill="x", padx=5, pady=(0, 15))
    create_label(result_panel, "Prediction Result", 16, COLORS["text"], "bold").pack(
        anchor="w", padx=20, pady=(16, 5))
    result_value = create_label(result_panel, "Complete the form and select Predict Churn.",
                                14, COLORS["secondary"], "bold")
    result_value.pack(anchor="w", padx=20, pady=5)
    result_probability = create_label(result_panel, "", 12, COLORS["secondary"])
    result_probability.pack(anchor="w", padx=20, pady=(0, 5))
    result_explanation = create_label(result_panel, "", 11, COLORS["secondary"])
    result_explanation.pack(anchor="w", padx=20, pady=(0, 16))

    def run_prediction():
        try:
            customer = {}
            for key, label, options, kind in fields:
                raw_value = field_widgets[key].get().strip()
                if kind == "number":
                    if not raw_value:
                        raise ValueError(f"{label} is required.")
                    number = float(raw_value)
                    if number < 0:
                        raise ValueError(f"{label} cannot be negative.")
                    if key == "tenure":
                        if not number.is_integer() or number > 72:
                            raise ValueError("Tenure must be a whole number from 0 to 72.")
                        number = int(number)
                    customer[key] = number
                elif key == "SeniorCitizen":
                    customer[key] = int(raw_value[0])
                else:
                    customer[key] = raw_value

            feature_order = [
                "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
                "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
                "MonthlyCharges", "TotalCharges"
            ]
            customer_df = pd.DataFrame(
                [[customer[column] for column in feature_order]], columns=feature_order
            )
            transformed = PREPROCESSOR.transform(customer_df)
            model = PROJECT_DATA["model"]
            if not hasattr(model, "predict_proba"):
                raise RuntimeError("The selected model does not support probability predictions.")

            probability = float(model.predict_proba(transformed)[0][1])
            threshold = float(PROJECT_DATA["threshold"] or 0.5)
            prediction = int(probability >= threshold)

            if prediction == 1:
                result_value.configure(
                    text="HIGH CHURN RISK — Customer predicted to churn",
                    text_color=COLORS["danger"]
                )
                explanation = ("The estimated churn probability is at or above the model's "
                               "decision threshold. This is a prediction, not a certainty.")
            else:
                result_value.configure(
                    text="LOW CHURN RISK — Customer predicted to stay",
                    text_color=COLORS["success"]
                )
                explanation = ("The estimated churn probability is below the model's "
                               "decision threshold. This is a prediction, not a guarantee.")

            result_probability.configure(
                text=f"Estimated churn probability: {probability * 100:.2f}%   |   "
                     f"Decision threshold: {threshold:.3f}"
            )
            result_explanation.configure(text=explanation)

        except ValueError as error:
            messagebox.showerror("Invalid customer information", str(error))
        except Exception as error:
            messagebox.showerror("Prediction error",
                                 f"The prediction could not be completed.\n\nDetails: {error}")

    ctk.CTkButton(
        form_card, text="Predict Churn", height=42, width=180, corner_radius=8,
        fg_color=COLORS["primary"], hover_color="#2563EB",
        font=(FONT, 13, "bold"), command=run_prediction
    ).pack(anchor="w", padx=23, pady=(0, 20))

    add_info_panel(
        content_area, "How to interpret this result",
        "The model estimates churn probability from the information entered. It compares "
        "that probability with the optimized decision threshold saved during model "
        "development. A prediction is an estimate, not a guarantee."
    )


def show_model_analytics():
    clear_content()
    header_title.configure(text="Model Analytics")
    add_page_intro("Model Performance & Evaluation",
                   "Evaluate the final trained model using the held-out test dataset.")

    if PROJECT_DATA["model"] is None or PREPROCESSOR is None:
        add_info_panel(content_area, "Model unavailable",
                       "The final model or preprocessing pipeline could not be loaded.")
        return
    if X_TEST is None or Y_TEST is None:
        add_info_panel(content_area, "Test data unavailable",
                       "This page needs processed_data/X_test.csv and processed_data/y_test.csv.")
        return

    try:
        # X_TEST is already transformed and saved during preprocessing.
        # Do NOT run the preprocessor on it a second time.
        transformed_test = X_TEST.to_numpy()
        probabilities = PROJECT_DATA["model"].predict_proba(transformed_test)[:, 1]
        threshold = float(PROJECT_DATA["threshold"] or 0.5)
        predictions = (probabilities >= threshold).astype(int)
        actual = Y_TEST.astype(int)

        metrics = {
            "Accuracy": accuracy_score(actual, predictions),
            "Precision": precision_score(actual, predictions, zero_division=0),
            "Recall": recall_score(actual, predictions, zero_division=0),
            "F1 Score": f1_score(actual, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(actual, probabilities)
        }
        tn, fp, fn, tp = confusion_matrix(actual, predictions, labels=[0, 1]).ravel()

        metric_frame = ctk.CTkFrame(content_area, fg_color="transparent")
        metric_frame.pack(fill="x", pady=(0, 18))
        for col in range(5):
            metric_frame.grid_columnconfigure(col, weight=1, uniform="metric")
        for index, (name, value) in enumerate(metrics.items()):
            card = create_card(metric_frame, name, f"{value:.3f}",
                               "Held-out test set",
                               COLORS["success"] if value >= 0.70 else COLORS["accent"])
            card.grid(row=0, column=index, sticky="nsew", padx=5, pady=5)

        charts = ctk.CTkFrame(content_area, fg_color="transparent")
        charts.pack(fill="x", pady=(0, 18))
        for col in range(2):
            charts.grid_columnconfigure(col, weight=1, uniform="analytics")

        cm_card = ctk.CTkFrame(charts, fg_color=COLORS["card"], corner_radius=12,
                               border_width=1, border_color=COLORS["border"])
        cm_card.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        create_label(cm_card, "Confusion Matrix", 15, COLORS["text"], "bold").pack(
            anchor="w", padx=17, pady=(15, 0))

        cm = confusion_matrix(actual, predictions, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(4.5, 3.4), dpi=100)
        fig.patch.set_facecolor(COLORS["card"])
        ax.set_facecolor(COLORS["card"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Predicted Stay", "Predicted Churn"])
        ax.set_yticks([0, 1], labels=["Actual Stay", "Actual Churn"])
        ax.tick_params(colors=COLORS["secondary"], labelsize=8)
        ax.set_title("Actual vs Predicted", color=COLORS["text"], fontsize=10)
        import numpy as np
        for (row, col), value in np.ndenumerate(cm):
            ax.text(col, row, str(value), ha="center", va="center",
                    color="white", fontsize=13, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=cm_card)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        plt.close(fig)

        roc_card = ctk.CTkFrame(charts, fg_color=COLORS["card"], corner_radius=12,
                                border_width=1, border_color=COLORS["border"])
        roc_card.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        create_label(roc_card, "ROC Curve", 15, COLORS["text"], "bold").pack(
            anchor="w", padx=17, pady=(15, 0))

        fpr, tpr, _ = roc_curve(actual, probabilities)
        fig, ax = plt.subplots(figsize=(4.5, 3.4), dpi=100)
        fig.patch.set_facecolor(COLORS["card"])
        ax.set_facecolor(COLORS["card"])
        ax.plot(fpr, tpr, color=COLORS["chart_blue"], linewidth=2,
                label=f"ROC-AUC = {metrics['ROC-AUC']:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--",
                color=COLORS["secondary"], linewidth=1)
        ax.set_xlabel("False Positive Rate", color=COLORS["secondary"])
        ax.set_ylabel("True Positive Rate", color=COLORS["secondary"])
        ax.tick_params(colors=COLORS["secondary"], labelsize=8)
        ax.legend(frameon=False, labelcolor=COLORS["text"], fontsize=9)
        ax.grid(alpha=0.2, color=COLORS["border"])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=roc_card)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        plt.close(fig)

        add_info_panel(
            content_area, "How to understand these metrics",
            "Accuracy = the fraction of all customers classified correctly. Precision = when "
            "the model predicts churn, how often that prediction is correct. Recall = how many "
            "of the customers who truly churned the model successfully detects. F1-score = a "
            "balance between precision and recall. ROC-AUC = how well the model ranks churners "
            "above non-churners across many possible thresholds. For a churn business, recall "
            "can matter because missing a customer who is about to leave may mean losing them."
        )
        add_info_panel(
            content_area, "Confusion Matrix — the four outcomes",
            f"True Negatives (TN): {tn:,} customers correctly predicted to stay.\n"
            f"False Positives (FP): {fp:,} customers predicted to churn but actually stayed.\n"
            f"False Negatives (FN): {fn:,} customers predicted to stay but actually churned.\n"
            f"True Positives (TP): {tp:,} customers correctly predicted to churn.\n\n"
            "The most costly error depends on the business. False negatives may mean a lost "
            "customer; false positives may mean spending retention resources on someone who "
            "would have stayed anyway."
        )
        add_info_panel(
            content_area, "Evaluation note",
            f"These results are calculated from the saved test split using the final model "
            f"and its saved decision threshold ({threshold:.3f}). The test split should "
            "remain separate from model training and tuning."
        )
    except Exception as error:
        add_info_panel(content_area, "Could not calculate analytics",
                       f"Check that the saved model and processed test files have matching feature columns and row counts.\n{error}")



def show_batch_predictions_page():
    global BATCH_RESULTS, BATCH_SOURCE_NAME

    clear_content()
    header_title.configure(text="Batch Predictions")
    add_page_intro(
        "Upload Dataset & Predict Churn",
        "Upload a CSV containing customer records, run predictions in bulk, and export the results."
    )

    if PROJECT_DATA["model"] is None or PREPROCESSOR is None:
        add_info_panel(
            content_area, "Prediction components unavailable",
            "The final model or preprocessing pipeline could not be loaded. "
            "Check the models folder before running batch predictions."
        )
        return

    upload_card = ctk.CTkFrame(
        content_area, fg_color=COLORS["card"], corner_radius=12,
        border_width=1, border_color=COLORS["border"]
    )
    upload_card.pack(fill="x", padx=5, pady=(0, 14))

    create_label(upload_card, "Dataset Selection", 16, COLORS["text"], "bold").pack(
        anchor="w", padx=18, pady=(17, 5)
    )
    create_label(
        upload_card,
        "CSV must contain the 19 customer input columns used during training. "
        "customerID and Churn are optional extra columns and are not model inputs.",
        11, COLORS["secondary"]
    ).pack(anchor="w", padx=18, pady=(0, 13))

    selected_file_label = create_label(upload_card, "No CSV selected.", 12, COLORS["secondary"])
    selected_file_label.pack(anchor="w", padx=18, pady=(0, 12))

    button_row = ctk.CTkFrame(upload_card, fg_color="transparent")
    button_row.pack(fill="x", padx=18, pady=(0, 18))

    preview_card = ctk.CTkFrame(
        content_area, fg_color=COLORS["card"], corner_radius=12,
        border_width=1, border_color=COLORS["border"]
    )
    preview_card.pack(fill="both", expand=True, padx=5, pady=(0, 14))

    create_label(preview_card, "Batch Results", 16, COLORS["text"], "bold").pack(
        anchor="w", padx=18, pady=(16, 5)
    )
    results_summary = create_label(
        preview_card, "Select a CSV file, then click Run Predictions.",
        12, COLORS["secondary"]
    )
    results_summary.pack(anchor="w", padx=18, pady=(0, 10))

    table_text = ctk.CTkTextbox(
        preview_card, height=260, fg_color="#101827",
        text_color=COLORS["text"], border_color=COLORS["border"],
        border_width=1, font=(FONT, 11)
    )
    table_text.pack(fill="both", expand=True, padx=15, pady=(0, 15))
    table_text.insert("1.0", "Your results preview will appear here.")
    table_text.configure(state="disabled")

    selected_path = {"path": None, "data": None}

    def choose_csv():
        global BATCH_RESULTS, BATCH_SOURCE_NAME
        path = filedialog.askopenfilename(
            title="Select customer CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            frame = pd.read_csv(path)
            # Basic structural check now; full validation occurs on prediction.
            if frame.empty:
                raise ValueError("The selected CSV contains no data rows.")
            selected_path["path"] = path
            selected_path["data"] = frame
            selected_file_label.configure(
                text=f"Selected: {Path(path).name}  |  {len(frame):,} rows  |  {len(frame.columns)} columns",
                text_color=COLORS["accent"]
            )
            results_summary.configure(
                text="CSV loaded. Click Run Predictions to process all customer rows."
            )
            table_text.configure(state="normal")
            table_text.delete("1.0", "end")
            table_text.insert("1.0", frame.head(8).to_string(index=False))
            table_text.configure(state="disabled")
            # Clear previous results so an old dataset cannot be exported by mistake.
            BATCH_RESULTS = None
            BATCH_SOURCE_NAME = Path(path).name
        except Exception as error:
            messagebox.showerror("Could not load CSV", str(error))

    def run_batch():
        global BATCH_RESULTS, BATCH_SOURCE_NAME
        if selected_path["data"] is None:
            messagebox.showwarning("No dataset selected", "Select a CSV file first.")
            return
        try:
            results = predict_batch_dataframe(selected_path["data"])
            BATCH_RESULTS = results
            BATCH_SOURCE_NAME = Path(selected_path["path"]).name
            churn_count = int((results["ChurnPrediction"] == "Churn").sum())
            stay_count = int((results["ChurnPrediction"] == "Stay").sum())
            high_risk_count = int(results["ChurnPrediction"].eq("Churn").sum())
            mean_probability = float(results["ChurnProbability"].mean()) * 100

            results_summary.configure(
                text=(
                    f"Processed {len(results):,} customers  |  Predicted churn: {churn_count:,}  |  "
                    f"Predicted stay: {stay_count:,}  |  High-risk: {high_risk_count:,}  |  "
                    f"Average churn probability: {mean_probability:.1f}%"
                ),
                text_color=COLORS["text"]
            )

            table_text.configure(state="normal")
            table_text.delete("1.0", "end")
            table_text.insert("1.0", results.head(30).to_string(index=False))
            table_text.configure(state="disabled")

            messagebox.showinfo(
                "Batch prediction complete",
                f"Successfully predicted {len(results):,} customer records.\n\n"
                f"Predicted churn: {churn_count:,}\nPredicted stay: {stay_count:,}\n"
                f"High-risk records: {high_risk_count:,}"
            )
        except Exception as error:
            messagebox.showerror("Batch prediction failed", str(error))

    def export_csv():
        if BATCH_RESULTS is None or BATCH_RESULTS.empty:
            messagebox.showwarning("No results to export", "Run batch predictions before exporting.")
            return
        default_name = "churn_predictions.csv"
        if BATCH_SOURCE_NAME:
            default_name = f"{Path(BATCH_SOURCE_NAME).stem}_predictions.csv"
        path = filedialog.asksaveasfilename(
            title="Export prediction results",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV files", "*.csv")]
        )
        if not path:
            return
        try:
            BATCH_RESULTS.to_csv(path, index=False)
            messagebox.showinfo(
                "Export successful",
                f"Saved {len(BATCH_RESULTS):,} prediction rows to:\n{path}"
            )
        except Exception as error:
            messagebox.showerror("Export failed", str(error))

    ctk.CTkButton(
        button_row, text="Choose CSV", height=38, width=150,
        fg_color=COLORS["primary"], hover_color="#2563EB",
        command=choose_csv
    ).pack(side="left", padx=(0, 8))

    ctk.CTkButton(
        button_row, text="Run Predictions", height=38, width=160,
        fg_color=COLORS["success"], hover_color="#16A34A",
        command=run_batch
    ).pack(side="left", padx=8)

    ctk.CTkButton(
        button_row, text="Export Results CSV", height=38, width=175,
        fg_color="#475569", hover_color="#334155",
        command=export_csv
    ).pack(side="left", padx=8)

    add_info_panel(
        content_area, "Required dataset columns",
        "gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, "
        "InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, "
        "StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, "
        "MonthlyCharges, TotalCharges. Extra columns such as customerID or Churn are kept "
        "in the export but are not used as model inputs."
    )

def show_about_project():
    clear_content()
    header_title.configure(text="About Project")
    add_page_intro(
        "Customer Churn Prediction System",
        "A supervised machine-learning project that estimates which subscription customers may leave."
    )

    add_info_panel(
        content_area, "1. Problem and purpose",
        "Customer churn means a customer stops using a company's service. Businesses want "
        "to identify customers who may leave early enough to offer support or retention "
        "services. This project learns patterns from historical customer records and predicts "
        "whether a customer is likely to churn. It supports decisions; it does not guarantee "
        "that a customer will leave."
    )
    add_info_panel(
        content_area, "2. Machine-learning problem",
        "This is supervised binary classification. The input (features) contains customer "
        "attributes such as tenure, contract type, service subscriptions and charges. The "
        "target is Churn: 1 means Yes (customer churned), and 0 means No (customer stayed). "
        "The model learns from labelled historical examples."
    )
    add_info_panel(
        content_area, "3. End-to-end workflow",
        "Step 1 — Data understanding: inspect dataset size, columns, data types and target.\n"
        "Step 2 — Exploratory Data Analysis (EDA): examine churn distribution and patterns.\n"
        "Step 3 — Preprocessing: handle missing values, encode categorical columns and scale "
        "numeric columns where required.\n"
        "Step 4 — Split: keep training data for learning and a stratified test set for final "
        "evaluation.\n"
        "Step 5 — Train and compare: evaluate candidate classifiers.\n"
        "Step 6 — Optimize: tune model hyperparameters and choose a decision threshold using "
        "training/validation procedures.\n"
        "Step 7 — Final test: evaluate the chosen model on held-out test data.\n"
        "Step 8 — Deployment: save the model and preprocessing objects and use them in this "
        "desktop application."
    )
    add_info_panel(
        content_area, "4. Why preprocessing matters",
        "Machine-learning models need consistent input formats. Missing numeric values are "
        "filled using the chosen numeric strategy; missing categorical values are filled "
        "using the chosen categorical strategy. One-hot encoding converts categories into "
        "numeric columns. Scaling puts numeric features on comparable scales for models "
        "that are sensitive to feature magnitude. The same fitted preprocessing object must "
        "be reused for new customers—never fitted again on prediction data."
    )
    add_info_panel(
        content_area, "5. Models considered",
        "Logistic Regression is a comparatively simple classification model that estimates "
        "class probabilities and provides a useful baseline. Decision Tree learns "
        "rule-like splits and can model nonlinear relationships. Random Forest combines "
        "multiple decision trees to reduce reliance on one tree and often improve "
        "generalization. The project compares model performance rather than assuming one "
        "algorithm is best."
    )
    add_info_panel(
        content_area, "6. How a prediction is made",
        "The user enters a customer's details. The application creates a row with the same "
        "feature names and order expected by the saved preprocessing pipeline. The pipeline "
        "transforms that row, the trained model returns a churn probability, and the "
        "probability is compared with the saved threshold. The page displays the predicted "
        "class and estimated probability."
    )
    add_info_panel(
        content_area, "7. Evaluation and business meaning",
        "Accuracy measures overall correctness. Precision measures the correctness of churn "
        "alerts. Recall measures how many actual churners are detected. F1 balances "
        "precision and recall. ROC-AUC measures ranking/separation ability over thresholds. "
        "The confusion matrix counts true/false positives and true/false negatives. A "
        "business may choose a threshold based on the cost of missed churners versus "
        "unnecessary retention offers."
    )
    add_info_panel(
        content_area, "8. Technologies and deployment",
        "Python • Pandas • Scikit-learn • Joblib • Matplotlib • CustomTkinter.\n"
        "The current application runs locally as a desktop GUI. It can be packaged as a "
        "Windows executable after the project files and dependencies are bundled and tested."
    )
    add_info_panel(
        content_area, "9. Limitations and future improvements",
        "Predictions depend on the quality and representativeness of the training data. "
        "Customer behaviour can change over time, so the model may need monitoring and "
        "retraining. The system currently provides risk estimates, not explanations of "
        "individual predictions or automatic retention actions. Future work could add "
        "customer-level explanations, data upload and validation, model monitoring, and "
        "a retraining workflow."
    )


def create_navigation_button(name):
    def navigate():
        if name == "Dashboard":
            show_dashboard()
        elif name == "Predict Churn":
            show_predict_page()
        elif name == "Model Analytics":
            show_model_analytics()
        elif name == "Batch Predictions":
            show_batch_predictions_page()
        elif name == "About Project":
            show_about_project()

        for page, nav_button in navigation_buttons.items():
            nav_button.configure(
                fg_color=COLORS["primary"] if page == name else "transparent",
                text_color=COLORS["text"] if page == name else COLORS["secondary"]
            )

    button = ctk.CTkButton(
        sidebar, text=name, height=43, corner_radius=8, anchor="w",
        fg_color="transparent", hover_color=COLORS["card"],
        text_color=COLORS["secondary"], font=(FONT, 13), command=navigate
    )
    button.pack(fill="x", padx=12, pady=4)
    return button


navigation_buttons = {}

for page_name in [
    "Dashboard",
    "Predict Churn",
    "Model Analytics",
    "Batch Predictions",
    "About Project"
]:

    navigation_buttons[page_name] = create_navigation_button(
        page_name
    )


# SIDEBAR FOOTER

ctk.CTkFrame(
    sidebar,
    height=1,
    fg_color=COLORS["border"]
).pack(
    side="bottom",
    fill="x",
    padx=18,
    pady=(10, 15)
)

footer = ctk.CTkFrame(
    sidebar,
    fg_color="transparent"
)

footer.pack(
    side="bottom",
    fill="x",
    padx=20,
    pady=(0, 25)
)

create_label(
    footer,
    "LOCAL DESKTOP EDITION",
    10,
    COLORS["accent"],
    "bold"
).pack(anchor="w")

create_label(
    footer,
    "Customer Analytics System",
    10,
    COLORS["secondary"]
).pack(
    anchor="w",
    pady=(5, 0)
)


# =====================================================
# 9. START APPLICATION
# =====================================================

show_dashboard()
for page, nav_button in navigation_buttons.items():
    nav_button.configure(
        fg_color=COLORS["primary"] if page == "Dashboard" else "transparent",
        text_color=COLORS["text"] if page == "Dashboard" else COLORS["secondary"]
    )

app.mainloop()
