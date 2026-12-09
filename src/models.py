"""Model definitions, evaluation helpers, and threshold tuning."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .features import build_preprocessor, cleaning_steps, engineer_step

RS = config.RANDOM_STATE
CV = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=RS)
SCORING = {
    "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc",
    "precision": "precision", "recall": "recall", "accuracy": "accuracy",
}

# Linear models need scaled inputs; tree models use raw values.
NEEDS_SCALING = {"Majority class": True, "Logistic Regression": True,
                 "Decision Tree": False, "Random Forest": False, "Gradient Boosting": False}


def make_estimator(name, balanced=False, **params):
    cw = "balanced" if balanced else None
    if name == "Majority class":
        return DummyClassifier(strategy="most_frequent")
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=cw, **params)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RS, class_weight=cw, **params)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1,
                                      class_weight=cw, **params)
    if name == "Gradient Boosting":
        # scikit-learn's histogram gradient boosting (LightGBM-style algorithm)
        return HistGradientBoostingClassifier(random_state=RS, class_weight=cw, **params)
    raise ValueError(name)


def make_pipeline(name, balanced=False, engineered=False, exclude=(), **params):
    steps = list(cleaning_steps())
    if engineered:
        steps.append(("engineer", engineer_step()))
    steps.append(("prep", build_preprocessor(engineered=engineered,
                                             scale=NEEDS_SCALING[name], exclude=exclude)))
    steps.append(("model", make_estimator(name, balanced=balanced, **params)))
    return Pipeline(steps)


def metrics_at(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
    }


def cv_scores(pipe, X, y):
    """5-fold stratified CV on the training set (mean of each metric)."""
    res = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=1)
    return {k: float(np.mean(res[f"test_{k}"])) for k in SCORING}


def oof_proba(pipe, X, y):
    """Out-of-fold predicted probabilities on the training set (used for threshold tuning)."""
    return cross_val_predict(pipe, X, y, cv=CV, method="predict_proba")[:, 1]


def best_f1_threshold(y_true, proba):
    """Threshold maximizing F1 on out-of-fold predictions (never uses the test set)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])
