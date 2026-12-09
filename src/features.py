"""Feature engineering and preprocessing pipelines."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config


CAP_COLS = ["Administrative", "Administrative_Duration", "Informational",
            "Informational_Duration", "ProductRelated", "ProductRelated_Duration"]
CAP_QUANTILE = 0.995
RARE_MIN_FREQUENCY = 0.01


def standardize_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless row fixes, repeated inside the pipeline so raw rows can be scored directly
    (same rules as data.clean_data): 'June' -> 'Jun', BounceRates capped at ExitRates,
    durations zeroed when no pages of that type were viewed."""
    X = X.copy()
    X["Month"] = X["Month"].astype(str).str.strip().replace({"June": "Jun"})
    X["BounceRates"] = np.minimum(X["BounceRates"], X["ExitRates"])
    for count, dur in [("Administrative", "Administrative_Duration"),
                       ("Informational", "Informational_Duration"),
                       ("ProductRelated", "ProductRelated_Duration")]:
        X.loc[X[count] == 0, dur] = 0
    if not pd.api.types.is_integer_dtype(X["Weekend"]):
        X["Weekend"] = X["Weekend"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0}).astype(int)
    return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Caps selected columns at an upper quantile learned from the training data."""

    def __init__(self, cols=CAP_COLS, quantile=CAP_QUANTILE):
        self.cols = cols
        self.quantile = quantile

    def fit(self, X, y=None):
        self.caps_ = X[list(self.cols)].quantile(self.quantile).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for c, cap in self.caps_.items():
            X[c] = np.minimum(X[c], cap)
        return X


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Session-level aggregate features derived from the raw page counts and durations."""
    X = X.copy()
    X["TotalPages"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]
    X["TotalDuration"] = (X["Administrative_Duration"] + X["Informational_Duration"]
                          + X["ProductRelated_Duration"])
    X["AvgTimePerPage"] = X["TotalDuration"] / X["TotalPages"].replace(0, np.nan)
    X["AvgTimePerPage"] = X["AvgTimePerPage"].fillna(0)
    X["ProductPageShare"] = X["ProductRelated"] / X["TotalPages"].replace(0, np.nan)
    X["ProductPageShare"] = X["ProductPageShare"].fillna(0)
    X["HasPageValue"] = (X["PageValues"] > 0).astype(int)
    return X


def _log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def build_preprocessor(engineered=False, scale=True, exclude=()):
    """Column transformer: (log + scale) numerics, one-hot categoricals, pass-through binaries.

    engineered: add the ENGINEERED_COLS created by add_engineered_features.
    scale:      log1p + standardize numerics (needed for logistic regression; harmless for trees).
    exclude:    feature names to drop (used for the PageValues ablation).
    """
    numeric = [c for c in config.NUMERIC_COLS if c not in exclude]
    if engineered:
        numeric += [c for c in config.ENGINEERED_COLS
                    if c not in exclude and not (c == "HasPageValue" and "PageValues" in exclude)]
    categorical = [c for c in config.CATEGORICAL_COLS if c not in exclude]

    if scale:
        num_tf = _scaled_numeric()
    else:
        num_tf = "passthrough"

    pre = ColumnTransformer(
        transformers=[
            ("num", num_tf, numeric),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_MIN_FREQUENCY,
                                  sparse_output=False), categorical),
            ("bin", "passthrough", config.BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre


def _scaled_numeric():
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("log1p", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])


def cleaning_steps():
    """Pipeline steps that clean raw rows (stateless fixes + training-fold outlier caps)."""
    return [("standardize", FunctionTransformer(standardize_inputs, validate=False)),
            ("winsorize", Winsorizer())]


def engineer_step():
    """Pipeline step that adds engineered features (keeps the model self-contained for predict.py)."""
    return FunctionTransformer(add_engineered_features, validate=False)
