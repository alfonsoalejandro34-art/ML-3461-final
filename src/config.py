"""Project-wide settings: paths, column groups, and random seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "online_shoppers_intention.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"
EXAMPLES_DIR = ROOT / "examples"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "Revenue"

# Page-count / duration / Google-Analytics-style numeric features
NUMERIC_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]

# Integer-coded or string categories -> one-hot encoded
CATEGORICAL_COLS = [
    "Month", "OperatingSystems", "Browser", "Region",
    "TrafficType", "VisitorType",
]

BINARY_COLS = ["Weekend"]

# Features added by src.features.add_engineered_features
ENGINEERED_COLS = [
    "TotalPages", "TotalDuration", "AvgTimePerPage",
    "ProductPageShare", "HasPageValue",
]

EXPECTED_COLS = NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS + [TARGET]
