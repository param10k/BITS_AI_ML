"""Download data, split train/test, train 5 classifiers, evaluate and save models."""

from urllib.request import urlretrieve

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import (
    CLASS_LABELS,
    CLASS_MAP,
    DATA_DIR,
    FEATURE_COLUMNS,
    METRICS_CSV,
    MODEL_DIR,
    PROCESSED_CSV,
    RANDOM_STATE,
    RAW_URL,
    TARGET_COLUMN,
    TEST_CSV,
    TEST_SIZE,
    TRAIN_CSV,
)


def download_and_prepare() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv = DATA_DIR / "biodeg.csv"

    print(f"Downloading {RAW_URL} ...")
    urlretrieve(RAW_URL, raw_csv)

    df = pd.read_csv(raw_csv, sep=";", header=None)
    if df.shape[1] != 42:
        raise ValueError(f"Expected 42 columns, got {df.shape[1]}")

    df.columns = FEATURE_COLUMNS + ["experimental_class"]
    df[TARGET_COLUMN] = df["experimental_class"].map(CLASS_MAP)
    if df[TARGET_COLUMN].isnull().any():
        raise ValueError("Unexpected class labels found in dataset")

    df = df.drop(columns=["experimental_class"])
    df.to_csv(PROCESSED_CSV, index=False)

    print(f"Saved: {PROCESSED_CSV}")
    print(f"Rows: {len(df)}  |  Features: {len(FEATURE_COLUMNS)}")
    return df


def split_train_test(df: pd.DataFrame) -> None:
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    print(f"Train rows: {len(train_df)} -> {TRAIN_CSV}")
    print(f"Test rows:  {len(test_df)} -> {TEST_CSV}")


def load_xy(csv_path):
    df = pd.read_csv(csv_path)
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", pos_label=1, zero_division=0
    )
    mcc = matthews_corrcoef(y_test, y_pred)

    return {
        "Accuracy": round(accuracy, 4),
        "AUC": round(auc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "MCC": round(mcc, 4),
    }


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "kNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
    }


def train_and_evaluate() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_xy(TRAIN_CSV)
    X_test, y_test = load_xy(TEST_CSV)

    joblib.dump(FEATURE_COLUMNS, MODEL_DIR / "feature_columns.joblib")

    models = build_models()
    results = []

    print("=" * 72)
    print("QSAR Biodegradation - Training and Evaluation")
    print("=" * 72)

    for display_name, estimator in models.items():
        print(f"\nTraining: {display_name} ...")
        estimator.fit(X_train, y_train)
        file_stem = display_name.lower().replace(" ", "_")
        joblib.dump(estimator, MODEL_DIR / f"{file_stem}.joblib")
        metrics = evaluate_model(estimator, X_test, y_test)
        metrics["Model"] = display_name
        results.append(metrics)
        print(
            f"  Acc={metrics['Accuracy']:.4f}  AUC={metrics['AUC']:.4f}  "
            f"F1={metrics['F1']:.4f}  MCC={metrics['MCC']:.4f}"
        )

    metrics_df = pd.DataFrame(results)[
        ["Model", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    ]
    metrics_df.to_csv(METRICS_CSV, index=False)

    print("\n" + "=" * 72)
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics: {METRICS_CSV}")


def main() -> None:
    df = download_and_prepare()
    print("\nClass distribution:")
    for label, count in df[TARGET_COLUMN].value_counts().sort_index().items():
        print(f"  {label} ({CLASS_LABELS[label]}): {count}")

    print("\n" + "=" * 72)
    print("Train/Test Split")
    print("=" * 72)
    split_train_test(df)

    train_and_evaluate()


if __name__ == "__main__":
    main()
