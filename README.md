# Predicting Online Purchase Intent

**DATA 4380 Final Project:** binary classification on the UCI *Online Shoppers Purchasing Intention* dataset.
Given one e-commerce browsing session, predict whether it ends in a purchase (`Revenue`).

Team: Alejandro Alfonso and Tejkumar Govindu

## Results at a glance

Held-out test set: 2,440 sessions, 382 purchases (after cleaning).

| Model | F1 (buy) | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|
| Majority class ("never buys") | 0.000 | 0.157 | 0.500 | – | 0.000 |
| **Baseline:** Logistic Regression (default) | 0.638 | 0.685 | 0.919 | 0.693 | 0.592 |
| Random Forest (default) | 0.653 | 0.724 | 0.926 | 0.753 | 0.576 |
| **Final:** tuned, class-weighted Random Forest + engineered features, threshold 0.74 | **0.672** | **0.727** | **0.934** | 0.641 | **0.707** |

The final model finds **71% of buyers** (baseline: 59%). Most of the gain comes from handling class imbalance (class weights plus a
tuned decision threshold). `PageValues` dominates: removing it drops test PR-AUC from 0.727 to 0.372.
All model choices were made with 5-fold CV on the training set. The test set was used only for reporting.

## Repository layout

```
├── data/
│   ├── online_shoppers_intention.csv   # UCI dataset (CC BY 4.0), see data/README.md
│   └── README.md                       # source, license, download instructions
├── notebooks/
│   └── online_shoppers_ml.ipynb        # main walkthrough (EDA → models → results → demo)
├── src/
│   ├── config.py      # paths, column groups, seed
│   ├── data.py        # load, audit + clean (see cleaning table below), stratified split
│   ├── features.py    # in-pipeline cleaning (outlier caps, rare levels), features, preprocessing
│   ├── models.py      # model factory, CV metrics, threshold tuning
│   ├── train.py       # runs every experiment, saves results/figures/model
│   └── predict.py     # demo: score sessions with the saved model
├── results/           # cleaning_log.csv, experiments.csv, final_metrics.json, permutation_importance.csv
├── figures/           # fig1–fig6 used in the report and slides
├── models/            # final_model.joblib (pipeline + tuned threshold)
├── examples/          # sample_sessions.csv for the demo
└── requirements.txt
```

## Setup

Python 3.10+.

```bash
git clone https://github.com/alfonsoalejandro34-art/DATA-4380-final.git
cd DATA-4380-final
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

**1. Reproduce all results** (about 5–7 minutes; rewrites `results/`, `figures/`, `models/`):

```bash
python -m src.train
python -m src.train --fast   # quicker check with a smaller hyperparameter search
```

**2. Notebook walkthrough** (the same pipeline, with explanations and plots):

```bash
jupyter notebook notebooks/online_shoppers_ml.ipynb
```

Run all cells top to bottom. The notebook calls `src.train.main()`, so it also reproduces every result.

**3. Demo: score sessions with the trained model**

```bash
python -m src.predict                             # 6 example sessions from the test set
python -m src.predict --csv path/to/sessions.csv  # any CSV with the 17 input columns
python -m src.predict --threshold 0.5             # override the tuned threshold
```

## Method summary

| Stage | Experiment | Purpose |
|---|---|---|
| 1 | Majority class, default Logistic Regression | Baselines |
| 2 | Decision Tree, Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`) | Model comparison |
| 3a | `class_weight="balanced"` | Fix low recall on the 15.6% minority class |
| 3b | + TotalPages, TotalDuration, AvgTimePerPage, ProductPageShare, HasPageValue | Feature engineering |
| 3c | `RandomizedSearchCV` (30 candidates × 5 folds, PR-AUC) on top-2 families | Tuning |
| 3d | Threshold maximizing F1 on out-of-fold training predictions | Decision rule |
| 5 | Final model without `PageValues` | Ablation / dependence check |

## Data cleaning

Every column was audited (`results/cleaning_log.csv`). 12,330 raw rows become 12,199 clean rows.

| Check | Rows | Action |
|---|---|---|
| Missing values | 0 | None found |
| Out-of-range values (negative counts/durations, rates outside [0, 1]) | 0 | None found |
| Month label `June` vs 3-letter abbreviations | 288 | Renamed to `Jun` |
| Empty sessions (0 pages of any type) | 6 | Dropped |
| Time recorded on a page type with 0 pages | 0 | None found |
| Pages viewed but 0 seconds recorded | 1,069 | Kept (Google Analytics records no time for the last page) |
| `BounceRates > ExitRates` (impossible: every bounce is an exit) | 175 | BounceRates capped at ExitRates |
| Exact duplicate rows | 125 | Dropped |
| Outliers: counts/durations above the 99.5th percentile (e.g. a 17.8-hour session) | 258 | Capped in the pipeline, fit on training folds |
| Rare category levels (< 1% of rows) in OS / Browser / TrafficType / VisitorType | 577 values | Grouped into one level in the pipeline |

The learned steps (outlier caps, rare-level grouping) sit inside the scikit-learn `Pipeline`, so they're fit on training data only.
They had almost no effect on the final model's accuracy (CV PR-AUC 0.757 with or without them). They make the inputs valid and the
model safer on new data. After cleaning, numeric features are log1p-transformed and standardized for logistic regression
(tree models use raw values), and categoricals are one-hot encoded. The saved model cleans raw rows itself, so `predict.py` works on unprocessed data.

Seeds are fixed (`random_state=42`), so reruns produce the same numbers.

## Data

Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository.
https://doi.org/10.24432/C5F88Q (CC BY 4.0)
