"""Loading, cleaning, and splitting the UCI Online Shoppers Purchasing Intention data.

Row-level cleaning here is deterministic (it learns nothing from the data), so it is safe
to apply before the train/test split. Cleaning that *learns* thresholds from the data
(outlier caps, rare-category grouping) lives inside the model pipeline in features.py and
is fit on training folds only.
"""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

PAGE_PAIRS = [("Administrative", "Administrative_Duration"),
              ("Informational", "Informational_Duration"),
              ("ProductRelated", "ProductRelated_Duration")]


def read_raw(path=config.DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset (see data/README.md) and place "
            "online_shoppers_intention.csv in the data/ folder.")
    df = pd.read_csv(path)
    missing = set(config.EXPECTED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return df


def clean_data(df):
    """Apply every row-level cleaning step and return (clean_df, cleaning_log).

    The log is a list of dicts: step, check, rows_affected, action.
    """
    df = df.copy()
    log = []

    def add(step, check, n, action):
        log.append({"step": step, "check": check, "rows_affected": int(n), "action": action})

    # 1. Types: booleans stored as text -> 0/1
    for col in [config.TARGET] + config.BINARY_COLS:
        df[col] = df[col].astype(str).str.strip().str.upper().map({"TRUE": 1, "FALSE": 0})
    bad_bool = int(df[[config.TARGET] + config.BINARY_COLS].isna().any(axis=1).sum())
    add("Types", "Revenue / Weekend stored as TRUE/FALSE text", len(df),
        "Converted to 0/1 integers" + (f"; {bad_bool} unparseable rows dropped" if bad_bool else ""))
    df = df.dropna(subset=[config.TARGET] + config.BINARY_COLS)
    df[[config.TARGET] + config.BINARY_COLS] = df[[config.TARGET] + config.BINARY_COLS].astype(int)

    # 2. Missing values
    n_missing = int(df.isna().any(axis=1).sum())
    add("Missing values", "Any null in any column", n_missing,
        "None found; nothing imputed" if n_missing == 0 else "Rows dropped")
    df = df.dropna()

    # 3. Label consistency: 'June' is the only month not written as a 3-letter abbreviation
    n_june = int((df["Month"] == "June").sum())
    df["Month"] = df["Month"].astype(str).str.strip().replace({"June": "Jun"})
    add("Label consistency", "Month 'June' vs 3-letter abbreviations", n_june, "Renamed to 'Jun'")

    # 4. Valid ranges: counts/durations >= 0, rates in [0, 1], SpecialDay in [0, 1]
    count_dur = [c for pair in PAGE_PAIRS for c in pair]
    bad_range = ((df[count_dur] < 0).any(axis=1)
                 | (df[["BounceRates", "ExitRates", "SpecialDay"]] < 0).any(axis=1)
                 | (df[["BounceRates", "ExitRates", "SpecialDay"]] > 1).any(axis=1)
                 | (df["PageValues"] < 0))
    add("Valid ranges", "Negative counts/durations; rates or SpecialDay outside [0, 1]",
        bad_range.sum(), "None found" if bad_range.sum() == 0 else "Rows dropped")
    df = df[~bad_range]

    # 5. Empty sessions: no pages of any type were viewed (not a real browsing session)
    total_pages = df[[p for p, _ in PAGE_PAIRS]].sum(axis=1)
    empty = total_pages == 0
    add("Empty sessions", "0 administrative + 0 informational + 0 product pages", empty.sum(),
        "Rows dropped (no browsing to learn from)")
    df = df[~empty]

    # 6. Count/duration consistency
    dur_without_pages = pd.Series(False, index=df.index)
    for count, dur in PAGE_PAIRS:
        dur_without_pages |= (df[count] == 0) & (df[dur] > 0)
    add("Count vs. duration", "Time recorded on a page type with 0 pages viewed",
        dur_without_pages.sum(), "None found" if dur_without_pages.sum() == 0 else "Duration set to 0")
    for count, dur in PAGE_PAIRS:
        df.loc[df[count] == 0, dur] = 0
    pages_no_time = pd.Series(False, index=df.index)
    for count, dur in PAGE_PAIRS:
        pages_no_time |= (df[count] > 0) & (df[dur] == 0)
    add("Count vs. duration", "Pages viewed but 0 seconds recorded", pages_no_time.sum(),
        "Kept: Google Analytics records no time for the last page of a session")

    # 7. Bounce rate cannot exceed exit rate (every bounce is also an exit)
    bounce_gt_exit = df["BounceRates"] > df["ExitRates"]
    add("Logical consistency", "BounceRates > ExitRates", bounce_gt_exit.sum(),
        "BounceRates capped at ExitRates")
    df.loc[bounce_gt_exit, "BounceRates"] = df.loc[bounce_gt_exit, "ExitRates"]

    # 8. Exact duplicates (after the fixes above, so fixed rows are compared fairly)
    dups = df.duplicated()
    add("Duplicates", "Exact duplicate rows (all 18 columns)", dups.sum(),
        "Dropped; keeps identical sessions out of both train and test")
    df = df[~dups]

    # Learned steps, documented here, applied in the model pipeline (features.py).
    # Counts below use the full clean data for illustration; the pipeline learns its
    # caps and rare levels from training folds only.
    from .features import CAP_COLS, CAP_QUANTILE, RARE_MIN_FREQUENCY
    caps = df[CAP_COLS].quantile(CAP_QUANTILE)
    n_out = int((df[CAP_COLS] > caps).any(axis=1).sum())
    add("Outliers (in pipeline)",
        f"Page counts/durations above the 99.5th percentile (max session: "
        f"{df['ProductRelated_Duration'].max() / 3600:.1f} h on product pages)",
        n_out, "Capped (winsorized) at the training 99.5th percentile; rows kept")
    n_rare = 0
    rare_desc = []
    for c in ["OperatingSystems", "Browser", "TrafficType", "VisitorType"]:
        freq = df[c].value_counts(normalize=True)
        rare = freq[freq < RARE_MIN_FREQUENCY].index
        n_rare += int(df[c].isin(rare).sum())
        rare_desc.append(f"{c} {len(rare)}")
    add("Rare categories (in pipeline)",
        "Category levels under 1% of rows (" + ", ".join(rare_desc) + " levels)",
        n_rare, "Grouped into one 'infrequent' level before one-hot encoding")

    for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        df[c] = df[c].astype(int)
    return df.reset_index(drop=True), log


def load_data(path=config.DATA_PATH, verbose=True, return_log=False):
    """Read, validate and clean the dataset."""
    raw = read_raw(path)
    df, log = clean_data(raw)
    if verbose:
        print(f"Raw rows: {len(raw):,}  ->  clean rows: {len(df):,}  "
              f"(removed {len(raw) - len(df)})")
        for e in log:
            print(f"  - {e['step']:<28} {e['rows_affected']:>6}  {e['action']}")
        print(f"Purchase rate: {df[config.TARGET].mean():.3%}")
    return (df, log) if return_log else df


def save_cleaning_log(log, n_raw, n_clean):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(log).to_csv(config.RESULTS_DIR / "cleaning_log.csv", index=False)
    with open(config.RESULTS_DIR / "cleaning_summary.json", "w") as f:
        json.dump({"raw_rows": n_raw, "clean_rows": n_clean, "steps": log}, f, indent=2)


def split_data(df):
    """Stratified 80/20 train/test split (test set is held out until final evaluation)."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
