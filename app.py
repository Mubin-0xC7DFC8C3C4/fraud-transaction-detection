
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

PREDICTIONS_FILE = (
    PROJECT_DIR / "reports" / "raw_transaction_predictions.csv"
)

METRICS_FILE = (
    PROJECT_DIR / "reports" / "final_engine_test_metrics.json"
)

SUMMARY_FILE = (
    PROJECT_DIR / "reports" / "raw_transaction_prediction_summary.csv"
)

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_name(name):
    """Normalize a column name for flexible matching."""
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_column(df, candidates):
    """Find the first matching column from a list of aliases."""
    normalized = {
        normalize_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    return None



def load_json(path):
    path = Path(path)

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        st.warning(f"Could not load JSON file: {error}")
        return {}


def flatten_dict(data, prefix=""):
    """Flatten nested JSON dictionaries."""
    result = {}

    if not isinstance(data, dict):
        return result

    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)

        if isinstance(value, dict):
            result.update(flatten_dict(value, full_key))
        else:
            result[full_key] = value

    return result


def find_metric(metrics, aliases):
    """Find a metric from possible JSON key names."""
    flat = flatten_dict(metrics)

    normalized = {
        normalize_name(key.split(".")[-1]): value
        for key, value in flat.items()
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in normalized:
            value = normalized[key]

            try:
                return float(value)
            except (TypeError, ValueError):
                continue

    return None


def format_metric(value):
    if value is None:
        return "N/A"

    if 0 <= value <= 1:
        return f"{value * 100:.2f}%"

    return f"{value:.4f}"


def normalize_prediction(value):
    """Convert prediction values into readable FRAUD / NORMAL labels."""
    if pd.isna(value):
        return "UNKNOWN"

    if isinstance(value, (bool, np.bool_)):
        return "FRAUD" if value else "NORMAL"

    if isinstance(value, (int, float, np.integer, np.floating)):
        return "FRAUD" if float(value) >= 1 else "NORMAL"

    text = str(value).strip().upper()

    if text in {"1", "TRUE", "FRAUD", "YES", "ANOMALY"}:
        return "FRAUD"

    if text in {"0", "FALSE", "NORMAL", "NO", "LEGITIMATE"}:
        return "NORMAL"

    return "UNKNOWN"


# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data(show_spinner="Loading prediction results...")
def load_predictions(path, modified_time):
    df = pd.read_csv(path)
    return df


@st.cache_data(show_spinner="Loading model metrics...")
def load_metrics(path, modified_time):
    return load_json(path)


if not PREDICTIONS_FILE.exists():
    st.error(
        "Prediction file not found:\n"
        f"{PREDICTIONS_FILE}"
    )
    st.info(
        "Please make sure reports/raw_transaction_predictions.csv "
        "exists in your project."
    )
    st.stop()


predictions = load_predictions(
    str(PREDICTIONS_FILE),
    PREDICTIONS_FILE.stat().st_mtime,
)

metrics = load_metrics(
    str(METRICS_FILE),
    METRICS_FILE.stat().st_mtime if METRICS_FILE.exists() else 0,
)


if predictions.empty:
    st.error("Prediction CSV is empty.")
    st.stop()


# ============================================================
# 4. DETECT IMPORTANT COLUMNS
# ============================================================

prediction_col = find_column(
    predictions,
    [
        "prediction",
        "predicted_label",
        "predicted_class",
        "predicted_fraud",
        "fraud_prediction",
        "final_prediction",
        "classification",
    ],
)

score_col = find_column(
    predictions,
    [
        "fraud_score",
        "raw_score",
        "model_score",
        "prediction_score",
        "decision_score",
        "score",
    ],
)

amount_col = find_column(
    predictions,
    ["amount"],
)

type_col = find_column(
    predictions,
    ["type", "transaction_type"],
)

step_col = find_column(
    predictions,
    ["step", "transaction_step"],
)

sender_col = find_column(
    predictions,
    ["nameOrig", "name_orig", "sender_id"],
)

receiver_col = find_column(
    predictions,
    ["nameDest", "name_dest", "receiver_id"],
)


if prediction_col is None:
    st.error(
        "Could not identify the prediction column in your CSV."
    )
    st.write("Available columns:", predictions.columns.tolist())
    st.stop()


# Work on a copy. Do not modify the original CSV.
df = predictions.copy()

df["dashboard_prediction"] = (
    df[prediction_col].apply(normalize_prediction)
)

# Numeric versions for charts and calculations.
if amount_col:
    df["dashboard_amount"] = pd.to_numeric(
        df[amount_col],
        errors="coerce",
    )

if score_col:
    df["dashboard_score"] = pd.to_numeric(
        df[score_col],
        errors="coerce",
    )

if step_col:
    df["dashboard_step"] = pd.to_numeric(
        df[step_col],
        errors="coerce",
    )


# ============================================================
# 5. GLOBAL SUMMARY
# ============================================================

total_transactions = len(df)

fraud_count = int(
    (df["dashboard_prediction"] == "FRAUD").sum()
)

normal_count = int(
    (df["dashboard_prediction"] == "NORMAL").sum()
)

unknown_count = int(
    (df["dashboard_prediction"] == "UNKNOWN").sum()
)

fraud_rate = (
    fraud_count / total_transactions * 100
    if total_transactions else 0
)


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.title("🛡️ Fraud Detection")
st.sidebar.caption("PaySim Transaction Monitoring")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Transaction Explorer",
        "Fraud Analytics",
        "Model Performance",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")
st.sidebar.write("Model: LightGBM")
st.sidebar.write("Input features: 19")
st.sidebar.write("Prediction source: Saved inference results")

threshold = metrics.get("threshold")

if threshold is None:
    config = load_json(PROJECT_DIR / "reports" / "final_engine_config.json")
    threshold = config.get("threshold")

if threshold is not None:
    st.sidebar.metric(
        "Decision Threshold",
        f"{float(threshold):.4f}",
    )

st.sidebar.divider()

st.sidebar.caption(
    "This dashboard displays model predictions. "
    "Predicted fraud alerts are not confirmed fraud cases."
)


# ============================================================
# 7. PAGE: OVERVIEW
# ============================================================

if page == "Overview":

    st.title("🛡️ Fraud Detection Dashboard")
    st.write(
        "An overview of transaction classifications generated "
        "by the final LightGBM fraud detection engine."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}",
    )

    col2.metric(
        "Predicted Fraud Alerts",
        f"{fraud_count:,}",
    )

    col3.metric(
        "Predicted Normal",
        f"{normal_count:,}",
    )

    col4.metric(
        "Fraud Alert Rate",
        f"{fraud_rate:.2f}%",
    )

    if unknown_count:
        st.warning(
            f"{unknown_count:,} rows have an unrecognized prediction label."
        )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Prediction Distribution")

        distribution = pd.DataFrame({
            "Prediction": ["NORMAL", "FRAUD"],
            "Transactions": [normal_count, fraud_count],
        })

        fig = px.pie(
            distribution,
            names="Prediction",
            values="Transactions",
            hole=0.55,
            title="Normal vs Fraud Predictions",
        )

        fig.update_traces(
            textposition="inside",
            textinfo="label+percent",
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Prediction Counts")

        fig = px.bar(
            distribution,
            x="Prediction",
            y="Transactions",
            color="Prediction",
            text="Transactions",
            title="Transaction Classification",
        )

        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Recent Predicted Fraud Alerts")

    fraud_rows = df[
        df["dashboard_prediction"] == "FRAUD"
    ].copy()

    if step_col and "dashboard_step" in fraud_rows.columns:
        fraud_rows = fraud_rows.sort_values(
            "dashboard_step",
            ascending=False,
        )

    display_cols = [
        col for col in [
            step_col,
            type_col,
            amount_col,
            sender_col,
            receiver_col,
            score_col,
            prediction_col,
        ]
        if col is not None
    ]

    if not fraud_rows.empty:
        st.dataframe(
            fraud_rows[display_cols].head(10),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No predicted fraud alerts found.")


# ============================================================
# 8. PAGE: TRANSACTION EXPLORER
# ============================================================

elif page == "Transaction Explorer":

    st.title("🔎 Transaction Explorer")

    st.write(
        "Search and filter transactions using their prediction labels, "
        "transaction type, amount, and model score."
    )

    filtered = df.copy()

    col1, col2 = st.columns(2)

    with col1:
        selected_prediction = st.selectbox(
            "Prediction Status",
            ["ALL", "FRAUD", "NORMAL", "UNKNOWN"],
        )

    with col2:
        if type_col:
            transaction_types = (
                ["ALL"]
                + sorted(
                    df[type_col]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            selected_type = st.selectbox(
                "Transaction Type",
                transaction_types,
            )
        else:
            selected_type = "ALL"

    if selected_prediction != "ALL":
        filtered = filtered[
            filtered["dashboard_prediction"] == selected_prediction
        ]

    if type_col and selected_type != "ALL":
        filtered = filtered[
            filtered[type_col].astype(str) == selected_type
        ]

    if "dashboard_amount" in filtered.columns:
        amount_values = filtered["dashboard_amount"].dropna()

        if not amount_values.empty:
            min_amount = float(amount_values.min())
            max_amount = float(amount_values.max())

            if min_amount < max_amount:
                amount_range = st.slider(
                    "Amount Range",
                    min_value=min_amount,
                    max_value=max_amount,
                    value=(min_amount, max_amount),
                )

                filtered = filtered[
                    filtered["dashboard_amount"].between(
                        amount_range[0],
                        amount_range[1],
                    )
                ]

    if "dashboard_score" in filtered.columns:
        score_values = filtered["dashboard_score"].dropna()

        if not score_values.empty:
            min_score = float(score_values.min())
            max_score = float(score_values.max())

            if min_score < max_score:
                score_range = st.slider(
                    "Model Score Range",
                    min_value=min_score,
                    max_value=max_score,
                    value=(min_score, max_score),
                )

                filtered = filtered[
                    filtered["dashboard_score"].between(
                        score_range[0],
                        score_range[1],
                    )
                ]

    search_text = st.text_input(
        "Search Sender / Receiver ID",
        placeholder="Enter transaction account ID...",
    )

    if search_text:
        searchable_cols = [
            col for col in [sender_col, receiver_col]
            if col is not None
        ]

        if searchable_cols:
            mask = pd.Series(
                False,
                index=filtered.index,
            )

            for col in searchable_cols:
                mask |= (
                    filtered[col]
                    .astype(str)
                    .str.contains(
                        search_text,
                        case=False,
                        na=False,
                        regex=False,
                    )
                )

            filtered = filtered[mask]

    st.divider()

    st.metric(
        "Filtered Transactions",
        f"{len(filtered):,}",
    )

    display_cols = [
        col for col in [
            step_col,
            type_col,
            amount_col,
            sender_col,
            receiver_col,
            score_col,
            prediction_col,
        ]
        if col is not None
    ]

    display_cols = list(dict.fromkeys(display_cols))

    st.dataframe(
        filtered[display_cols].head(5000),
        use_container_width=True,
        hide_index=True,
    )

    if len(filtered) > 5000:
        st.caption(
            "Showing the first 5,000 matching rows. "
            "The CSV export below contains all filtered rows."
        )

    csv_data = filtered.drop(
        columns=[
            "dashboard_prediction",
            "dashboard_amount",
            "dashboard_score",
            "dashboard_step",
        ],
        errors="ignore",
    ).to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered Transactions",
        data=csv_data,
        file_name="filtered_transaction_predictions.csv",
        mime="text/csv",
    )


# ============================================================
# 9. PAGE: FRAUD ANALYTICS
# ============================================================

elif page == "Fraud Analytics":

    st.title("📊 Fraud Analytics")

    st.write(
        "Explore patterns among transactions classified as fraud "
        "by the model."
    )

    fraud_df = df[
        df["dashboard_prediction"] == "FRAUD"
    ].copy()

    if fraud_df.empty:
        st.info("No predicted fraud alerts available for analysis.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Fraud Alerts",
            f"{len(fraud_df):,}",
        )

    with col2:
        if "dashboard_amount" in fraud_df.columns:
            st.metric(
                "Average Alert Amount",
                f"{fraud_df['dashboard_amount'].mean():,.2f}",
            )

    st.divider()

    if type_col:
        st.subheader("Predicted Fraud Alerts by Transaction Type")

        type_counts = (
            fraud_df[type_col]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
            .rename_axis("Transaction Type")
            .reset_index(name="Alert Count")
        )

        fig = px.bar(
            type_counts,
            x="Transaction Type",
            y="Alert Count",
            color="Transaction Type",
            text="Alert Count",
        )

        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    if "dashboard_amount" in fraud_df.columns:
        st.subheader("Transaction Amount Distribution")

        fig = px.histogram(
            fraud_df,
            x="dashboard_amount",
            nbins=50,
            title="Amount Distribution of Predicted Fraud Alerts",
            labels={
                "dashboard_amount": "Transaction Amount",
            },
        )

        st.plotly_chart(fig, use_container_width=True)

    if "dashboard_score" in fraud_df.columns:
        st.subheader("Fraud Score Distribution")

        fig = px.histogram(
            fraud_df,
            x="dashboard_score",
            nbins=50,
            title="Model Score Distribution of Predicted Fraud Alerts",
            labels={
                "dashboard_score": "Model Raw Score",
            },
        )

        st.plotly_chart(fig, use_container_width=True)

    if "dashboard_step" in fraud_df.columns:
        st.subheader("Predicted Fraud Alerts Over Time")

        step_counts = (
            fraud_df
            .groupby("dashboard_step")
            .size()
            .reset_index(name="Alert Count")
        )

        fig = px.line(
            step_counts,
            x="dashboard_step",
            y="Alert Count",
            markers=True,
            title="Fraud Alerts by Transaction Step",
            labels={
                "dashboard_step": "Transaction Step",
            },
        )

        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 10. PAGE: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("🎯 Model Performance")

    st.write(
        "Evaluation metrics from the final model test results."
    )

    if not metrics:
        st.warning(
            "The final metrics JSON file was not found or could not be read."
        )
        st.info(
            "Expected file: reports/final_engine_test_metrics.json"
        )
    else:
        precision = find_metric(
            metrics,
            ["precision", "test_precision"],
        )

        recall = find_metric(
            metrics,
            ["recall", "test_recall"],
        )

        f1 = find_metric(
            metrics,
            ["f1", "f1_score", "test_f1"],
        )

        average_precision = find_metric(
            metrics,
            [
                "average_precision",
                "average_precision_score",
                "pr_auc",
                "ap",
            ],
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Precision",
            format_metric(precision),
        )

        col2.metric(
            "Recall",
            format_metric(recall),
        )

        col3.metric(
            "F1 Score",
            format_metric(f1),
        )

        col4.metric(
            "Average Precision",
            format_metric(average_precision),
        )

        st.divider()

        st.subheader("Confusion Matrix")

        flat_metrics = flatten_dict(metrics)

        confusion_matrix = None

        for key, value in flat_metrics.items():
            normalized_key = normalize_name(
                key.split(".")[-1]
            )

            if normalized_key in {
                "confusion_matrix",
                "confusionmatrix",
                "cm",
            }:
                confusion_matrix = value
                break

        if confusion_matrix is not None:
            try:
                cm = np.asarray(
                    confusion_matrix,
                    dtype=float,
                )

                if cm.shape == (2, 2):
                    fig = go.Figure(
                        data=go.Heatmap(
                            z=cm,
                            x=["Predicted Normal", "Predicted Fraud"],
                            y=["Actual Normal", "Actual Fraud"],
                            text=cm.astype(int),
                            texttemplate="%{text}",
                            colorscale="Blues",
                        )
                    )

                    fig.update_layout(
                        title="Test Set Confusion Matrix",
                        xaxis_title="Predicted Label",
                        yaxis_title="Actual Label",
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )
                else:
                    st.info(
                        "A 2x2 confusion matrix was not found."
                    )

            except (ValueError, TypeError):
                st.info(
                    "The confusion matrix format could not be displayed."
                )
        else:
            st.info(
                "Confusion matrix was not included in the metrics JSON."
            )

        st.divider()

        st.subheader("Saved Evaluation Details")
        st.json(metrics)

    st.divider()

    st.subheader("Final Engine Configuration")

    config_path = (
        PROJECT_DIR / "reports" / "final_engine_config.json"
    )

    if config_path.exists():
        config = load_json(config_path)
        st.json(config)
    else:
        st.info("Final engine configuration file not found.")


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.caption(
    "PaySim Fraud Transaction Detection | "
    "LightGBM Final Engine | "
    "Dashboard for academic demonstration"
)
