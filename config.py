"""Shared constants for QSAR Biodegradation classification."""

from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

RAW_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00254/biodeg.csv"
PROCESSED_CSV = DATA_DIR / "qsar_biodegradation.csv"
TRAIN_CSV = DATA_DIR / "train_data.csv"
TEST_CSV = BASE_DIR / "test_data.csv"
METRICS_CSV = BASE_DIR / "model_metrics.csv"

FEATURE_COLUMNS = [f"Feature_{i}" for i in range(1, 42)]
TARGET_COLUMN = "Class"

CLASS_MAP = {"NRB": 0, "RB": 1}
CLASS_LABELS = {0: "Not ready biodegradable (NRB)", 1: "Ready biodegradable (RB)"}

TEST_SIZE = 0.2
RANDOM_STATE = 42
