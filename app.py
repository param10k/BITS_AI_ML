"""Streamlit app: QSAR Biodegradation classification."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from config import CLASS_MAP, FEATURE_COLUMNS, MODEL_DIR, TARGET_COLUMN

SHORT_LABELS = {0: "NRB", 1: "RB"}

MODEL_OPTIONS = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "kNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest.joblib",
}


@st.cache_resource
def load_model(model_file: str):
    return joblib.load(MODEL_DIR / model_file)


def parse_target_column(series: pd.Series) -> pd.Series:
    if series.dtype == object or str(series.dtype) == "string":
        normalized = series.astype(str).str.strip().str.upper()
        mapped = normalized.map(CLASS_MAP)
        if mapped.isnull().any():
            bad = sorted(normalized[mapped.isnull()].unique())
            raise ValueError(
                f"Unknown class labels: {bad}. Expected NRB/RB or 0/1."
            )
        return mapped.astype(int)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isnull().any():
        raise ValueError("Class column must contain only 0/1 or NRB/RB values.")
    if not numeric.isin([0, 1]).all():
        raise ValueError("Class column must contain only 0 (NRB) or 1 (RB).")
    return numeric.astype(int)


def validate_features(df: pd.DataFrame) -> list[str] | None:
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if not missing:
        return None

    upload_cols = [c for c in df.columns if c != TARGET_COLUMN]
    has_attr = any(str(c).startswith("Attr_") for c in upload_cols)
    has_feature = any(str(c).startswith("Feature_") for c in upload_cols)

    message = (
        f"Expected {len(FEATURE_COLUMNS)} feature columns "
        f"(`Feature_1` … `Feature_{len(FEATURE_COLUMNS)}`). "
        f"Missing {len(missing)} column(s), e.g. `{missing[0]}`."
    )
    if has_attr and not has_feature:
        message += (
            " Your file uses `Attr_*` columns (old Landsat dataset). "
            "Please upload the QSAR `test_data.csv` from this project."
        )
    elif has_feature and not has_attr:
        message += " Try clicking **Clear cache & reload** in the sidebar, then re-upload."
    st.error(message)
    with st.expander("Columns found in uploaded file"):
        st.write(upload_cols[:10])
        if len(upload_cols) > 10:
            st.caption(f"... and {len(upload_cols) - 10} more")
    return missing


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    accuracy = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)
    return {
        "Accuracy": round(accuracy, 4),
        "AUC": round(auc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "MCC": round(mcc, 4),
    }


def metrics_to_dataframe(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame([metrics])


def classification_report_dataframe(y_true, y_pred) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        target_names=[SHORT_LABELS[0], SHORT_LABELS[1]],
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label in [SHORT_LABELS[0], SHORT_LABELS[1], "accuracy", "macro avg", "weighted avg"]:
        if label not in report:
            continue
        value = report[label]
        if isinstance(value, dict):
            rows.append({"Class": label, **value})
        else:
            rows.append(
                {
                    "Class": label,
                    "precision": None,
                    "recall": None,
                    "f1-score": round(value, 4),
                    "support": None,
                }
            )
    return pd.DataFrame(rows).round(4)


def class_balance_table(y_true: pd.Series) -> pd.DataFrame:
    counts = y_true.value_counts().sort_index()
    total = len(y_true)
    return pd.DataFrame(
        {
            "Class": counts.index,
            "Label": [SHORT_LABELS[i] for i in counts.index],
            "Count": counts.values,
            "Percentage": (counts.values / total * 100).round(1),
        }
    )


def plot_confusion_matrix(y_true, y_pred):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tick_labels = [f"{SHORT_LABELS[label]}\n({label})" for label in labels]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="QSAR Biodegradation Classifier",
        page_icon="🧪",
        layout="wide",
    )

    st.title("QSAR Biodegradation Classifier")
    st.markdown(
        "Predict whether a chemical compound is **readily biodegradable (RB)** or "
        "**not readily biodegradable (NRB)** using QSAR molecular descriptors."
    )

    with st.sidebar:
        st.header("Controls")
        uploaded_file = st.file_uploader("Upload test CSV", type=["csv"])
        selected_model = st.selectbox("Select ML Model", list(MODEL_OPTIONS.keys()))
        show_report = st.checkbox("Show classification report", value=True)

        if st.button("Clear cache & reload"):
            st.cache_resource.clear()
            st.rerun()

        st.divider()
        st.subheader("Expected file format")
        st.markdown(
            f"- **Features:** `Feature_1` … `Feature_{len(FEATURE_COLUMNS)}`\n"
            f"- **Target:** `{TARGET_COLUMN}` as `0`/`1` or `NRB`/`RB`\n"
            "- **File:** `test_data.csv` from project root"
        )
        st.markdown("**Steps:**\n1. Upload CSV\n2. Select model\n3. View metrics")

    if uploaded_file is None:
        st.info("Upload `test_data.csv` from the sidebar to begin evaluation.")
        return

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return

    if validate_features(df):
        return

    if TARGET_COLUMN not in df.columns:
        st.error(f"Uploaded file must include a `{TARGET_COLUMN}` column.")
        return

    try:
        y_true = parse_target_column(df[TARGET_COLUMN])
    except ValueError as exc:
        st.error(str(exc))
        return

    X = df[FEATURE_COLUMNS]
    model = load_model(MODEL_OPTIONS[selected_model])
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    metrics = compute_metrics(y_true, y_pred, y_proba)

    st.success(
        f"**{uploaded_file.name}** loaded successfully — "
        f"{len(df)} rows, {len(FEATURE_COLUMNS)} features."
    )

    st.divider()

    with st.container(border=True):
        st.subheader("Dataset overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows uploaded", len(df))
        c2.metric("Features", len(FEATURE_COLUMNS))
        c3.metric("Target column", TARGET_COLUMN)
        st.markdown("**Class distribution**")
        st.dataframe(class_balance_table(y_true), use_container_width=True, hide_index=True)

    st.divider()

    with st.container(border=True):
        st.subheader(f"Model performance — {selected_model}")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
        m2.metric("AUC", f"{metrics['AUC']:.4f}")
        m3.metric("Precision", f"{metrics['Precision']:.4f}")
        m4.metric("Recall", f"{metrics['Recall']:.4f}")
        m5.metric("F1", f"{metrics['F1']:.4f}")
        m6.metric("MCC", f"{metrics['MCC']:.4f}")
        st.caption("Positive class: RB (readily biodegradable)")
        st.markdown("**Metrics summary**")
        st.dataframe(metrics_to_dataframe(metrics), use_container_width=True, hide_index=True)

    st.divider()

    with st.container(border=True):
        st.subheader("Confusion matrix")
        st.pyplot(plot_confusion_matrix(y_true, y_pred))

    if show_report:
        st.divider()
        with st.container(border=True):
            st.subheader("Classification report")
            st.dataframe(
                classification_report_dataframe(y_true, y_pred),
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    with st.expander("Prediction preview (first 10 rows)"):
        preview = pd.DataFrame(
            {
                "Row": range(1, 11),
                "Actual": [SHORT_LABELS[v] for v in y_true.head(10).values],
                "Predicted": [SHORT_LABELS[v] for v in y_pred[:10]],
                "Match": [
                    "Yes" if a == p else "No"
                    for a, p in zip(y_true.head(10).values, y_pred[:10])
                ],
            }
        )
        st.dataframe(preview, use_container_width=True, hide_index=True)

    with st.expander("View sample uploaded data (Class + first 5 features)"):
        sample_cols = [TARGET_COLUMN] + FEATURE_COLUMNS[:5]
        display_df = df[sample_cols].head(10).copy()
        display_df[TARGET_COLUMN] = [
            SHORT_LABELS.get(int(v), v) for v in display_df[TARGET_COLUMN]
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
