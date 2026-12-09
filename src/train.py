"""End-to-end experiment runner.

    python -m src.train            # full run (~2-5 min on a laptop)
    python -m src.train --fast     # smaller hyperparameter search, for a quick check

Stages
  1. Baselines           majority class, default logistic regression
  2. Model comparison    LR / Decision Tree / Random Forest / Gradient Boosting (defaults)
  3. Iterations          (a) class weighting  (b) engineered features
                         (c) hyperparameter search  (d) decision-threshold tuning
  4. Final evaluation    held-out test set, figures, permutation importance
  5. Ablation            final model without PageValues

All selection decisions use 5-fold CV on the training set only; the test set is
scored for reporting, never for choosing.
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             precision_recall_curve)
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint, uniform

from . import config
from .data import load_data, read_raw, save_cleaning_log, split_data
from .models import (CV, best_f1_threshold, cv_scores, make_pipeline, metrics_at,
                     oof_proba)

PALETTE = {"base": "#9AA0A6", "main": "#1A73E8", "accent": "#E8710A", "good": "#188038"}
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Tracker:
    """Collects one row per experiment: CV (train) metrics + test metrics at threshold 0.5."""

    def __init__(self, X_tr, y_tr, X_te, y_te):
        self.X_tr, self.y_tr, self.X_te, self.y_te = X_tr, y_tr, X_te, y_te
        self.rows, self.fitted = [], {}

    def run(self, stage, label, pipe, change=""):
        t = time.time()
        cv = cv_scores(pipe, self.X_tr, self.y_tr)
        pipe.fit(self.X_tr, self.y_tr)
        te = metrics_at(self.y_te, pipe.predict_proba(self.X_te)[:, 1])
        row = {"stage": stage, "experiment": label, "change": change}
        row.update({f"cv_{k}": v for k, v in cv.items()})
        row.update({f"test_{k}": v for k, v in te.items()})
        self.rows.append(row)
        self.fitted[label] = pipe
        log(f"{stage:<11} {label:<38} CV F1={cv['f1']:.3f} PR-AUC={cv['pr_auc']:.3f} "
            f"| test F1={te['f1']:.3f}  ({time.time() - t:.0f}s)")
        return pipe, cv

    def table(self):
        return pd.DataFrame(self.rows)


# ----------------------------------------------------------------------------- EDA
def eda_figures(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    counts = df[config.TARGET].value_counts().sort_index()
    axes[0].bar(["No purchase", "Purchase"], counts.values,
                color=[PALETTE["base"], PALETTE["main"]])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
    axes[0].set_title("Class balance")
    axes[0].set_ylim(0, counts.max() * 1.25)

    order = ["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    order = [m for m in order if m in df["Month"].unique()]
    by_month = df.groupby("Month")[config.TARGET].agg(["mean", "size"]).reindex(order)
    axes[1].bar(by_month.index, by_month["mean"], color=PALETTE["main"])
    axes[1].set_title("Purchase rate by month")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].tick_params(axis="x", rotation=45)

    has_pv = np.where(df["PageValues"] > 0, "PageValues > 0", "PageValues = 0")
    pv = df.groupby(has_pv)[config.TARGET].agg(["mean", "size"])
    axes[2].bar(pv.index, pv["mean"], color=[PALETTE["base"], PALETTE["accent"]])
    for i, (m, n) in enumerate(zip(pv["mean"], pv["size"])):
        axes[2].text(i, m, f"{m:.1%}\n(n={n:,})", ha="center", va="bottom")
    axes[2].set_title("Purchase rate by PageValues")
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[2].set_ylim(0, pv["mean"].max() * 1.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig1_eda.png", bbox_inches="tight")
    plt.close(fig)

    eda = {
        "n_rows": int(len(df)),
        "purchase_rate": float(df[config.TARGET].mean()),
        "purchase_rate_by_month": by_month["mean"].round(4).to_dict(),
        "sessions_by_month": by_month["size"].astype(int).to_dict(),
        "purchase_rate_pagevalues_pos": float(pv.loc["PageValues > 0", "mean"]),
        "purchase_rate_pagevalues_zero": float(pv.loc["PageValues = 0", "mean"]),
        "share_pagevalues_pos": float((df["PageValues"] > 0).mean()),
        "purchase_rate_by_visitor": df.groupby("VisitorType")[config.TARGET].mean().round(4).to_dict(),
    }
    return eda


# ----------------------------------------------------------------------------- main
def main(fast=False):
    from sklearn.exceptions import UndefinedMetricWarning
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)  # majority-class baseline predicts no positives
    for d in (config.RESULTS_DIR, config.FIGURES_DIR, config.MODELS_DIR, config.EXAMPLES_DIR):
        d.mkdir(exist_ok=True)

    n_raw = len(read_raw())
    df, clean_log = load_data(return_log=True)
    save_cleaning_log(clean_log, n_raw, len(df))
    eda = eda_figures(df)
    X_tr, X_te, y_tr, y_te = split_data(df)
    log(f"Train {len(X_tr):,} rows / test {len(X_te):,} rows (stratified, seed {config.RANDOM_STATE})")
    T = Tracker(X_tr, y_tr, X_te, y_te)
    families = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]

    # 1. Baselines
    T.run("1-Baseline", "Majority class", make_pipeline("Majority class"),
          "Always predicts 'no purchase'")
    T.run("1-Baseline", "Logistic Regression (default)", make_pipeline("Logistic Regression"),
          "Raw features, default settings")

    # 2. Model comparison (defaults)
    for f in families[1:]:
        T.run("2-Compare", f"{f} (default)", make_pipeline(f), "Raw features, default settings")

    # 3a. Class weighting -> addresses low recall on the 15% minority class
    for f in families:
        T.run("3a-Weights", f"{f} + balanced", make_pipeline(f, balanced=True),
              "class_weight='balanced'")

    # 3b. Engineered features on top of balanced models
    for f in families:
        T.run("3b-Features", f"{f} + balanced + features",
              make_pipeline(f, balanced=True, engineered=True),
              "+ TotalPages, TotalDuration, AvgTimePerPage, ProductPageShare, HasPageValue")

    tab = T.table()
    # Did engineered features help (per family, by CV PR-AUC)? Keep them where they did.
    use_feats = {}
    for f in families:
        a = tab.loc[tab.experiment == f"{f} + balanced", "cv_pr_auc"].item()
        b = tab.loc[tab.experiment == f"{f} + balanced + features", "cv_pr_auc"].item()
        use_feats[f] = bool(b > a)

    # 3c. Hyperparameter search on the two strongest families (by CV PR-AUC in 3b)
    n_iter = 8 if fast else 30
    stage3b = tab[tab.stage == "3b-Features"].copy()
    stage3b["family"] = stage3b.experiment.str.split(" \\+").str[0]
    top2 = stage3b.sort_values("cv_pr_auc", ascending=False).family.head(2).tolist()
    spaces = {
        "Gradient Boosting": {
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_iter": randint(100, 500),
            "model__max_leaf_nodes": randint(8, 48),
            "model__min_samples_leaf": randint(10, 80),
            "model__l2_regularization": loguniform(1e-3, 10),
        },
        "Random Forest": {
            "model__max_depth": [6, 8, 10, 14, 20, None],
            "model__min_samples_leaf": randint(1, 20),
            "model__max_features": ["sqrt", 0.3, 0.5],
        },
        "Logistic Regression": {"model__C": loguniform(1e-3, 1e2)},
        "Decision Tree": {
            "model__max_depth": randint(3, 15),
            "model__min_samples_leaf": randint(5, 100),
        },
    }
    search_results = {}
    for f in top2:
        log(f"Hyperparameter search: {f} ({n_iter} candidates x {config.CV_FOLDS} folds)")
        search = RandomizedSearchCV(
            make_pipeline(f, balanced=True, engineered=use_feats[f]), spaces[f],
            n_iter=n_iter, scoring="average_precision", cv=CV,
            random_state=config.RANDOM_STATE, n_jobs=-1)
        search.fit(X_tr, y_tr)
        params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        search_results[f] = params
        T.run("3c-Tuned", f"{f} tuned",
              make_pipeline(f, balanced=True, engineered=use_feats[f], **params),
              "RandomizedSearchCV on PR-AUC: " + ", ".join(
                  f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items()))

    # Final model = best CV PR-AUC among all non-baseline experiments
    tab = T.table()
    cand = tab[tab.stage != "1-Baseline"].sort_values("cv_pr_auc", ascending=False)
    best_label = cand.experiment.iloc[0]
    best_family = next(f for f in families if best_label.startswith(f))
    log(f"Selected by CV PR-AUC: {best_label}")
    final_pipe = T.fitted[best_label]
    best_row = cand.iloc[0]
    params = search_results.get(best_family, {}) if "tuned" in best_label else {}
    engineered = ("features" in best_label) or ("tuned" in best_label and use_feats[best_family])

    balanced = not best_label.endswith("(default)")

    def rebuild(exclude=()):
        return make_pipeline(best_family, balanced=balanced, engineered=engineered,
                             exclude=exclude, **params)

    # 3d. Threshold tuning on out-of-fold training predictions
    log("Threshold tuning on out-of-fold predictions")
    oof = oof_proba(rebuild(), X_tr, y_tr)
    thr, oof_f1 = best_f1_threshold(y_tr, oof)
    proba_te = final_pipe.predict_proba(X_te)[:, 1]
    test_tuned = metrics_at(y_te, proba_te, thr)
    oof_at = {"0.5": metrics_at(y_tr, oof, 0.5), "tuned": metrics_at(y_tr, oof, thr)}
    row = {"stage": "3d-Threshold", "experiment": f"{best_label} @ threshold {thr:.2f}",
           "change": f"Decision threshold {thr:.2f} (max F1 on out-of-fold train predictions)"}
    row.update({f"cv_{k}": v for k, v in oof_at["tuned"].items()})
    row.update({f"test_{k}": v for k, v in test_tuned.items()})
    T.rows.append(row)
    log(f"Threshold {thr:.3f}: OOF F1 {oof_f1:.3f} | test F1 {test_tuned['f1']:.3f}")

    # 5. Ablation: same final config without PageValues (and features built from it)
    log("Ablation without PageValues")
    abl = rebuild(exclude=("PageValues",))
    abl_oof = oof_proba(abl, X_tr, y_tr)
    abl_thr, _ = best_f1_threshold(y_tr, abl_oof)
    abl.fit(X_tr, y_tr)
    abl_test = metrics_at(y_te, abl.predict_proba(X_te)[:, 1], abl_thr)
    row = {"stage": "5-Ablation", "experiment": f"{best_family} without PageValues",
           "change": f"PageValues removed; own tuned threshold {abl_thr:.2f}"}
    row.update({f"cv_{k}": v for k, v in metrics_at(y_tr, abl_oof, abl_thr).items()})
    row.update({f"test_{k}": v for k, v in abl_test.items()})
    T.rows.append(row)

    tab = T.table()
    tab.to_csv(config.RESULTS_DIR / "experiments.csv", index=False)

    # 4. Final evaluation + figures --------------------------------------------------
    baseline_lr = T.fitted["Logistic Regression (default)"]
    proba_lr = baseline_lr.predict_proba(X_te)[:, 1]
    test_default = metrics_at(y_te, proba_te, 0.5)
    cm_05 = confusion_matrix(y_te, (proba_te >= 0.5).astype(int))
    cm_t = confusion_matrix(y_te, (proba_te >= thr).astype(int))
    cm_lr = confusion_matrix(y_te, (proba_lr >= 0.5).astype(int))

    # Fig 2: model comparison (CV F1 and PR-AUC) for the main experiments
    show = tab[tab.stage.isin(["1-Baseline", "2-Compare", "3a-Weights", "3b-Features", "3c-Tuned",
                               "3d-Threshold"])].copy()
    show = show[show.experiment != "Majority class"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(show))
    ax.barh(y - 0.2, show.cv_pr_auc, 0.4, label="PR-AUC", color=PALETTE["main"])
    ax.barh(y + 0.2, show.cv_f1, 0.4, label="F1 (purchase class)", color=PALETTE["accent"])
    ax.set_yticks(y, show.experiment)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("5-fold CV on training set")
    for yi, a, b in zip(y, show.cv_pr_auc, show.cv_f1):
        ax.text(a + 0.005, yi - 0.2, f"{a:.3f}", va="center", fontsize=7)
        ax.text(b + 0.005, yi + 0.2, f"{b:.3f}", va="center", fontsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
    ax.set_title("Model comparison and iterations (higher is better)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig2_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: test PR curves
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    curves = [("Logistic Regression (default)", proba_lr, PALETTE["base"])]
    rf_def = T.fitted.get("Random Forest (default)")
    if rf_def is not None:
        curves.append(("Random Forest (default)", rf_def.predict_proba(X_te)[:, 1], PALETTE["accent"]))
    curves.append((f"Final: {best_label}", proba_te, PALETTE["main"]))
    from sklearn.metrics import average_precision_score
    for name, p, c in curves:
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax.plot(rc, pr, color=c, lw=2, label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
    ax.axhline(y_te.mean(), ls="--", color="k", lw=1, label=f"Chance ({y_te.mean():.3f})")
    ax.scatter([test_tuned["recall"]], [test_tuned["precision"]], color="k", zorder=5,
               label=f"Chosen threshold {thr:.2f}")
    ax.set_xlabel("Recall (purchases found)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall on held-out test set")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig3_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: threshold curve (OOF)
    grid = np.linspace(0.05, 0.95, 91)
    m = [metrics_at(y_tr, oof, g) for g in grid]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(grid, [x["f1"] for x in m], color=PALETTE["main"], lw=2, label="F1")
    ax.plot(grid, [x["precision"] for x in m], color=PALETTE["accent"], label="Precision")
    ax.plot(grid, [x["recall"] for x in m], color=PALETTE["good"], label="Recall")
    ax.axvline(0.5, color="k", ls=":", lw=1)
    ax.axvline(thr, color=PALETTE["main"], ls="--", lw=1)
    tr = ax.get_xaxis_transform()  # x in data units, y in axes units
    ax.text(thr, 1.01, f"tuned {thr:.2f}", color=PALETTE["main"], transform=tr, ha="center", va="bottom")
    ax.text(0.5, 1.01, "default 0.5", color="k", transform=tr, ha="center", va="bottom")
    ax.set_xlabel("Decision threshold")
    ax.set_title("Threshold tuning (out-of-fold, training set)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig4_threshold.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, cm, title in [(axes[0], cm_lr, "Baseline LR @ 0.50"),
                          (axes[1], cm_05, "Final model @ 0.50"),
                          (axes[2], cm_t, f"Final model @ {thr:.2f}")]:
        ConfusionMatrixDisplay(cm, display_labels=["No buy", "Buy"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig5_confusion.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: permutation importance (raw input columns, test set, PR-AUC drop)
    log("Permutation importance")
    pi = permutation_importance(final_pipe, X_te, y_te, scoring="average_precision",
                                n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_te.columns, "mean": pi.importances_mean,
                         "std": pi.importances_std})
           .sort_values("mean", ascending=False))
    imp.to_csv(config.RESULTS_DIR / "permutation_importance.csv", index=False)
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top.feature, top["mean"], xerr=top["std"], color=PALETTE["main"])
    ax.set_xlabel("Drop in test PR-AUC when shuffled")
    ax.set_title("Permutation importance (final model)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig6_importance.png", bbox_inches="tight")
    plt.close(fig)

    # Save model + metrics + demo examples -------------------------------------------
    joblib.dump({"pipeline": final_pipe, "threshold": thr, "label": best_label,
                 "feature_columns": list(X_tr.columns)}, config.MODELS_DIR / "final_model.joblib")

    rng = np.random.RandomState(config.RANDOM_STATE)
    pos = X_te[y_te == 1].sample(3, random_state=rng)
    neg = X_te[y_te == 0].sample(3, random_state=rng)
    ex = pd.concat([pos, neg])
    ex.insert(0, "session_id", [f"S{i + 1}" for i in range(len(ex))])
    ex[config.TARGET] = y_te.loc[ex.index].map({1: True, 0: False}).values
    ex.to_csv(config.EXAMPLES_DIR / "sample_sessions.csv", index=False)

    tn, fp, fn, tp = cm_t.ravel()
    lr_te = tab.loc[tab.experiment == "Logistic Regression (default)"].iloc[0]
    summary = {
        "cleaning": {"raw_rows": n_raw, "clean_rows": int(len(df)), "steps": clean_log},
        "eda": eda,
        "split": {"train": int(len(X_tr)), "test": int(len(X_te)),
                  "test_positives": int(y_te.sum())},
        "selected_model": best_label,
        "selected_family": best_family,
        "engineered_features_helped": use_feats,
        "tuned_params": search_results,
        "threshold": thr,
        "final_cv_pr_auc": float(best_row.cv_pr_auc),
        "final_test_at_0.5": test_default,
        "final_test_at_threshold": test_tuned,
        "oof_train_at_0.5": oof_at["0.5"],
        "oof_train_at_threshold": oof_at["tuned"],
        "baseline_lr_test": {k.replace("test_", ""): float(lr_te[k]) for k in lr_te.index
                             if k.startswith("test_")},
        "confusion_final_tuned": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "confusion_final_0.5": dict(zip(["tn", "fp", "fn", "tp"], map(int, cm_05.ravel()))),
        "confusion_baseline_lr": dict(zip(["tn", "fp", "fn", "tp"], map(int, cm_lr.ravel()))),
        "ablation_no_pagevalues_test": abl_test,
        "ablation_threshold": abl_thr,
        "top_features": imp.head(8).round(4).to_dict(orient="records"),
    }
    with open(config.RESULTS_DIR / "final_metrics.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    cols = ["stage", "experiment", "cv_f1", "cv_pr_auc", "cv_roc_auc", "test_f1", "test_pr_auc",
            "test_precision", "test_recall"]
    print("\n" + tab[cols].round(3).to_string(index=False))
    log(f"Final: {best_label} @ threshold {thr:.2f} -> test F1 {test_tuned['f1']:.3f}, "
        f"precision {test_tuned['precision']:.3f}, recall {test_tuned['recall']:.3f}, "
        f"PR-AUC {test_tuned['pr_auc']:.3f}")
    return summary


if __name__ == "__main__":
    matplotlib.use("Agg")  # scripts only save figures; notebooks keep their inline backend
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="smaller hyperparameter search")
    main(fast=ap.parse_args().fast)
