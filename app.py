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
    message = (
        f"Expected {len(FEATURE_COLUMNS)} feature columns "
        f"(`Feature_1` … `Feature_{len(FEATURE_COLUMNS)}`). "
        f"Missing {len(missing)} column(s), e.g. `{missing[0]}`."
    )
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
            rows.append(
                {
                    "Class": label,
                    "precision": f"{value['precision']:.4f}",
                    "recall": f"{value['recall']:.4f}",
                    "f1-score": f"{value['f1-score']:.4f}",
                    "support": int(value["support"]),
                }
            )
        else:
            rows.append(
                {
                    "Class": label,
                    "precision": "-",
                    "recall": "-",
                    "f1-score": f"{float(value):.4f}",
                    "support": len(y_true),
                }
            )
    return pd.DataFrame(rows)


def plot_confusion_matrix(y_true, y_pred):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tick_labels = [f"{SHORT_LABELS[label]}\n({label})" for label in labels]

    fig, ax = plt.subplots(figsize=(5, 4))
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
        cbar=False,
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
        uploaded_file = st.file_uploader(
            "Upload test_data.csv",
            type=["csv"],
            help="Upload the test_data.csv file from the project repository.",
        )
        selected_model = st.selectbox("Select ML Model", list(MODEL_OPTIONS.keys()))

        st.divider()
        st.subheader("Expected file format")
        st.markdown(
            f"""
| Column | Description |
| --- | --- |
| `Feature_1` … `Feature_{len(FEATURE_COLUMNS)}` | {len(FEATURE_COLUMNS)} numeric QSAR molecular descriptors |
| `{TARGET_COLUMN}` | Target label: `0` = NRB, `1` = RB (or `NRB` / `RB`) |

**File name:** `test_data.csv` (test set only)
"""
        )

    if uploaded_file is None:
        st.info(
            "Upload **test_data.csv** from the project repository using the sidebar "
            "to evaluate the selected model."
        )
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
        c1, c2, c3, c4 = st.columns(4)
        counts = y_true.value_counts().sort_index()
        total = len(y_true)
        c1.metric("Rows", len(df))
        c2.metric("Features", len(FEATURE_COLUMNS))
        c3.metric("NRB (0)", int(counts.get(0, 0)))
        c4.metric("RB (1)", int(counts.get(1, 0)))
        st.caption(
            f"Target column: `{TARGET_COLUMN}` · "
            f"Class split: NRB {counts.get(0, 0) / total:.1%}, "
            f"RB {counts.get(1, 0) / total:.1%}"
        )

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

    st.divider()

    with st.container(border=True):
        col_cm, col_report = st.columns([2, 3])

        with col_cm:
            st.subheader("Confusion matrix")
            st.pyplot(plot_confusion_matrix(y_true, y_pred), use_container_width=True)

        with col_report:
            st.subheader("Classification report")
            st.dataframe(
                classification_report_dataframe(y_true, y_pred),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
