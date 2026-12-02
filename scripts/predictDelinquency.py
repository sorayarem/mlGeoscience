"""Predict which debt bin a known Nairobi Water customer will be in three calendar months later."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import matplotlib


def _running_in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"


if not _running_in_notebook():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from numba import njit
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb


# Billing window, three-month horizon, and the 23 opening-balance bins.
WINDOW_START = pd.Period("2021-08", freq="M")
WINDOW_END = pd.Period("2023-08", freq="M")
LAST_MONTH_IDX = (WINDOW_END - WINDOW_START).n  # 24

DEFAULT_BILLING = Path(r"C:\Users\soray\Downloads\aug21may24.csv")
DEFAULT_OUT = Path(r"C:\Users\soray\Documents\waterSupply\output\debtBin")
FONT_PATH = Path(r"C:\Users\soray\Documents\waterSupply\assets\cmunrm.otf")

HORIZON = 3
MIN_HISTORY = 3
# A customer is delinquent when the opening balance is at least this many KSH.
DELINQUENCY_KSH = 5_000.0
# Same customer-weighted bins as the debt-bin figures.
BIN_EDGES = np.array([
    -100_000, -20_000, -10_000, -5_000, -2_000, -1_000, -500, -100,
    0, 100, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 35_000, 50_000,
    75_000, 100_000, 200_000, 500_000,
], dtype=np.float64)
SHORT_WINDOW = 3
LONG_WINDOW = 12
ALL_HISTORY = 10_000

USECOLS = [
    "date",
    "uid",
    "consumption",
    "opening_balance",
    "bill_amnt",
    "bill_total_amnt",
]

OPENING_BALANCE_FEATURES = (
    "opening_balance",
    "avg_opening_balance_3",
    "avg_opening_balance_12",
)
BILL_TOTAL_FEATURES = (
    "avg_bill_total_amnt_3",
    "avg_bill_total_amnt_12",
)

# Predictors. Payment features are lagged one observed bill.
NUMERIC_FEATURES = [
    "opening_balance",
    "months_seen",
    "avg_consumption_3",
    "avg_consumption_12",
    "avg_bill_total_amnt_3",
    "avg_bill_total_amnt_12",
    "avg_opening_balance_3",
    "avg_opening_balance_12",
    "avg_estimated_payment_3",
    "avg_estimated_payment_12",
    "payany_rate",
    "payfull_rate",
    "avg_pct_billed_amount_paid",
    "payment_slope_3",
    "payment_slope_12",
]

GMM_FEATURES = [
    "months_seen",
    "gmm_avg_consumption",
    "gmm_avg_bill_total_amnt",
    "gmm_avg_opening_balance",
    "gmm_avg_estimated_payment",
    "payany_rate",
    "payfull_rate",
    "avg_pct_billed_amount_paid",
    "gmm_payment_slope",
    "gmm_consumption_slope",
    "gmm_bill_total_slope",
    "gmm_opening_balance_slope",
]

GMM_LOG_COLS = {
    "months_seen",
    "gmm_avg_consumption",
    "gmm_avg_bill_total_amnt",
    "gmm_avg_opening_balance",
    "gmm_avg_estimated_payment",
    "avg_pct_billed_amount_paid",
}

FEATURE_NOTES = {
    "opening_balance": "Opening balance on the bill in month t, in KSH.",
    "months_seen": "Observed bills from the start of the window through month t.",
    "avg_consumption_3": "Mean consumption over the last 3 observed bills, including month t.",
    "avg_consumption_12": "Mean consumption over the last 12 observed bills, including month t.",
    "avg_bill_total_amnt_3": "Mean bill total over the last 3 observed bills.",
    "avg_bill_total_amnt_12": "Mean bill total over the last 12 observed bills.",
    "avg_opening_balance_3": "Mean opening balance over the last 3 observed bills.",
    "avg_opening_balance_12": "Mean opening balance over the last 12 observed bills.",
    "avg_estimated_payment_3": "Mean estimated payment known by month t, over the last 3 observed bills. The payment on bill t is not yet known.",
    "avg_estimated_payment_12": "Mean estimated payment known by month t, over the last 12 observed bills.",
    "payany_rate": "Share of measurable earlier bills with a positive estimated payment.",
    "payfull_rate": "Share of earlier positive bills whose estimated payment covered bill_amnt.",
    "avg_pct_billed_amount_paid": "Mean estimated payment as a percent of bill_amnt, on earlier positive bills.",
    "payment_slope_3": "KSH-per-month trend in estimated payment over the last 3 observed bills.",
    "payment_slope_12": "KSH-per-month trend in estimated payment over the last 12 observed bills.",
}


def month_label(month_idx: int) -> str:
    return str(WINDOW_START + int(month_idx))


def idx_to_timestamp(month_idx: int) -> pd.Timestamp:
    return (WINDOW_START + int(month_idx)).to_timestamp()


def bin_index(balances: np.ndarray, edges: np.ndarray = BIN_EDGES) -> np.ndarray:
    """Map balances to bins."""
    values = np.asarray(balances, dtype=np.float64)
    n_interior = len(edges) - 1
    out = np.full(len(values), -1, dtype=np.int64)
    finite = np.isfinite(values)
    below = finite & (values < edges[0])
    above = finite & (values > edges[-1])
    inside = finite & ~below & ~above
    out[below] = 0
    out[above] = n_interior + 1
    if bool(inside.any()):
        interior = np.searchsorted(edges, values[inside], side="right") - 1
        interior = np.clip(interior, 0, n_interior - 1)
        out[inside] = interior + 1
    return out


def delinquency_cutoff(edges: np.ndarray = BIN_EDGES) -> int:
    """First bin index whose balances are at least DELINQUENCY_KSH."""
    return int(bin_index(np.array([DELINQUENCY_KSH]), edges)[0])


def delinquency_correct(true_bins: np.ndarray, predicted_bins: np.ndarray) -> np.ndarray:
    """1 when the true and predicted bins agree on being at least 5,000 KSH."""
    cutoff = delinquency_cutoff()
    true_flag = np.asarray(true_bins, dtype=np.int64) >= cutoff
    pred_flag = np.asarray(predicted_bins, dtype=np.int64) >= cutoff
    return (true_flag == pred_flag).astype(np.int64)


def bin_names(edges: np.ndarray = BIN_EDGES) -> list[str]:
    labels = [f"below_{edges[0]:.0f}"]
    for left, right in zip(edges[:-1], edges[1:]):
        labels.append(f"{left:.0f}_to_{right:.0f}")
    labels.append(f"above_{edges[-1]:.0f}")
    return labels


def compact_ksh(value: float) -> str:
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if magnitude >= 1_000 and magnitude % 1_000 == 0:
        return f"{sign}{magnitude / 1_000:.0f}k"
    return f"{sign}{magnitude:.0f}"


def bin_axis_label(index: int, edges: np.ndarray = BIN_EDGES) -> str:
    if index <= 0:
        return f"Below {compact_ksh(float(edges[0]))}"
    if index >= len(edges):
        return f"Above {compact_ksh(float(edges[-1]))}"
    return f"{compact_ksh(float(edges[index - 1]))} to {compact_ksh(float(edges[index]))}"


def short_bin_label(index: int, edges: np.ndarray = BIN_EDGES) -> str:
    if index <= 0:
        return f"<{compact_ksh(float(edges[0]))}"
    if index >= len(edges):
        return f">{compact_ksh(float(edges[-1]))}"
    return compact_ksh(float(edges[index - 1]))


def restrict_current_balance(
    df: pd.DataFrame,
    opening_min: float | None,
    opening_max: float | None,
) -> pd.DataFrame:
    """Keep labeled months whose current opening balance is in [min, max)."""
    if opening_min is None and opening_max is None:
        return df
    balance = df["opening_balance"].to_numpy(dtype=np.float64)
    keep = np.isfinite(balance)
    if opening_min is not None:
        keep &= balance >= float(opening_min)
    if opening_max is not None:
        keep &= balance < float(opening_max)
    kept = df.loc[keep].copy()
    low = "-inf" if opening_min is None else f"{float(opening_min):,.0f}"
    high = "inf" if opening_max is None else f"{float(opening_max):,.0f}"
    print(
        f"Current opening balance in [{low}, {high}) KSH: "
        f"{len(kept):,} of {len(df):,} labeled customer-months."
    )
    if kept.empty:
        raise RuntimeError("No labeled customer-months fall in the requested opening-balance range.")
    return kept


def encode_known_classes(y_train: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    classes = np.sort(np.unique(y_train))
    mapping = {int(label): index for index, label in enumerate(classes)}
    return classes, mapping


def apply_class_map(y: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    return np.array([mapping.get(int(value), -1) for value in y], dtype=np.int32)


def as_float(series: pd.Series) -> np.ndarray:
    values = np.array(pd.to_numeric(series, errors="coerce"), dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def group_bounds(uid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(uid)
    if n == 0:
        empty = np.array([], dtype=np.int64)
        return empty, empty
    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    change[1:] = uid[1:] != uid[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n
    return starts, ends


@njit
def grouped_rolling_mean(values, starts, ends, window):
    n = values.shape[0]
    out = np.empty(n, dtype=np.float64)
    for g in range(starts.shape[0]):
        s = starts[g]
        e = ends[g]
        for i in range(s, e):
            a = i - window + 1
            if a < s:
                a = s
            total = 0.0
            count = 0
            for j in range(a, i + 1):
                v = values[j]
                if not np.isnan(v):
                    total += v
                    count += 1
            if count == 0:
                out[i] = np.nan
            else:
                out[i] = total / count
    return out


@njit
def grouped_rolling_slope(values, months, starts, ends, window):
    n = values.shape[0]
    out = np.empty(n, dtype=np.float64)
    for g in range(starts.shape[0]):
        s = starts[g]
        e = ends[g]
        for i in range(s, e):
            a = i - window + 1
            if a < s:
                a = s
            count = 0
            sum_x = 0.0
            sum_y = 0.0
            sum_xx = 0.0
            sum_xy = 0.0
            for j in range(a, i + 1):
                v = values[j]
                if np.isnan(v):
                    continue
                x = float(months[j])
                count += 1
                sum_x += x
                sum_y += v
                sum_xx += x * x
                sum_xy += x * v
            if count < 2:
                out[i] = np.nan
                continue
            var_x = count * sum_xx - sum_x * sum_x
            if var_x == 0.0:
                out[i] = np.nan
            else:
                out[i] = (count * sum_xy - sum_x * sum_y) / var_x
    return out


def setup_font() -> None:
    if not FONT_PATH.exists():
        return
    font_manager.fontManager.addfont(str(FONT_PATH))
    font_name = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["font.serif"] = [font_name]
    plt.rcParams["axes.unicode_minus"] = False


def apply_style() -> None:
    plt.rcParams.update({
        "axes.facecolor": "#fafafa",
        "figure.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })


# Read the billing file in chunks and keep rows from August 2021 onward.
def load_billing(
    path: Path,
    max_rows: int | None,
    max_uids: int | None,
    seed: int,
    window_end: pd.Period | None = WINDOW_END,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Billing file not found: {path}")

    start = WINDOW_START.to_timestamp()
    end = None if window_end is None else (window_end + 1).to_timestamp()
    parts: list[pd.DataFrame] = []
    kept = 0
    seen = 0
    if end is None:
        print(f"Reading {path} from {WINDOW_START} through the last month in the file")
    else:
        print(f"Reading {path} from {WINDOW_START} through {window_end}")
    for chunk in pd.read_csv(path, usecols=USECOLS, chunksize=1_000_000):
        seen += len(chunk)
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk.dropna(subset=["uid", "date", "opening_balance", "bill_amnt", "bill_total_amnt"])
        chunk = chunk[chunk["date"] >= start]
        if end is not None:
            chunk = chunk[chunk["date"] < end]
        chunk = chunk[pd.to_numeric(chunk["bill_amnt"], errors="coerce") >= 0]
        if chunk.empty:
            continue
        parts.append(chunk)
        kept += len(chunk)
        print(f"  scanned {seen:,} raw rows, kept {kept:,} in-window rows")
        if max_rows is not None and kept >= max_rows:
            print("  stopped early because --max-rows was set")
            break

    if not parts:
        raise RuntimeError("No billing rows remained after the post-COVID window filter.")

    df = pd.concat(parts, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
    if max_uids is not None:
        rng = np.random.default_rng(seed)
        uids = df["uid"].dropna().unique()
        take = min(max_uids, len(uids))
        chosen = rng.choice(uids, size=take, replace=False)
        df = df[df["uid"].isin(chosen)].copy()
        print(f"Sampled {take:,} customers")
    print(f"In-window rows before monthly collapse: {len(df):,}")
    return df


# One row per customer-month. Later duplicate bills in the same month are kept.
def finalize_monthly(df: pd.DataFrame, last_month_idx: int | None = LAST_MONTH_IDX) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in ["consumption", "opening_balance", "bill_amnt", "bill_total_amnt"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["uid", "date", "opening_balance", "bill_amnt", "bill_total_amnt"])
    out = out[out["bill_amnt"] >= 0]
    out = out[np.isfinite(out["uid"]) & np.isfinite(out["opening_balance"])]
    uid_rounded = np.rint(out["uid"].to_numpy(dtype=np.float64))
    if np.nanmax(np.abs(out["uid"].to_numpy(dtype=np.float64) - uid_rounded)) > 1e-6:
        raise ValueError("UID values are not whole numbers.")
    out["uid"] = uid_rounded.astype(np.int64)
    out["month_idx"] = (
        (out["date"].dt.year - int(WINDOW_START.year)) * 12
        + (out["date"].dt.month - int(WINDOW_START.month))
    ).astype(np.int64)
    out = out[out["month_idx"] >= 0]
    if last_month_idx is not None:
        out = out[out["month_idx"] <= last_month_idx]
    out = out.sort_values(["uid", "month_idx", "date"])
    out = out.drop_duplicates(["uid", "month_idx"], keep="last")
    out = out.reset_index(drop=True)
    if out.empty:
        raise RuntimeError("No monthly billing rows remained after cleanup.")
    return out


def add_payment_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lag payment proxies so month t does not use the next opening balance."""
    out = df.copy()
    grouped = out.groupby("uid", sort=False)
    next_opening = grouped["opening_balance"].shift(-1)
    measurable = next_opening.notna()
    estimated = (out["bill_total_amnt"] - next_opening).where(measurable)
    positive_bill = measurable & out["bill_amnt"].gt(0)
    out["_est"] = estimated
    out["_payany"] = (estimated > 0).astype(np.float64).where(measurable)
    out["_payfull"] = (estimated >= out["bill_amnt"]).astype(np.float64).where(positive_bill)
    out["_pct"] = (estimated / out["bill_amnt"] * 100.0).where(positive_bill)
    grouped = out.groupby("uid", sort=False)
    out["payment_known"] = grouped["_est"].shift(1)
    out["payany_known"] = grouped["_payany"].shift(1)
    out["payfull_known"] = grouped["_payfull"].shift(1)
    out["pct_known"] = grouped["_pct"].shift(1)
    return out.drop(columns=["_est", "_payany", "_payfull", "_pct"])


# Rolling means and payment slopes use only bills known at month t.
def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["uid", "month_idx"]).reset_index(drop=True)
    if not out["uid"].is_monotonic_increasing:
        raise RuntimeError("Billing rows must be sorted by customer.")
    month_gap = out.groupby("uid", sort=False)["month_idx"].diff()
    if (month_gap.dropna() <= 0).any():
        raise RuntimeError("A customer has two rows in the same month.")

    uid = out["uid"].to_numpy()
    starts, ends = group_bounds(uid)
    months = out["month_idx"].to_numpy(dtype=np.int64)
    out["months_seen"] = out.groupby("uid", sort=False).cumcount() + 1

    def roll_mean(values: np.ndarray, window: int) -> np.ndarray:
        return grouped_rolling_mean(values, starts, ends, window)

    def roll_slope(values: np.ndarray, window: int) -> np.ndarray:
        return grouped_rolling_slope(values, months, starts, ends, window)

    sources = [
        ("consumption", "avg_consumption"),
        ("bill_total_amnt", "avg_bill_total_amnt"),
        ("opening_balance", "avg_opening_balance"),
        ("payment_known", "avg_estimated_payment"),
    ]
    for source, name in sources:
        values = as_float(out[source])
        out[f"{name}_3"] = roll_mean(values, SHORT_WINDOW)
        out[f"{name}_12"] = roll_mean(values, LONG_WINDOW)
        out[f"gmm_{name}"] = roll_mean(values, ALL_HISTORY)

    out["payany_rate"] = roll_mean(as_float(out["payany_known"]), ALL_HISTORY)
    out["payfull_rate"] = roll_mean(as_float(out["payfull_known"]), ALL_HISTORY)
    out["avg_pct_billed_amount_paid"] = roll_mean(as_float(out["pct_known"]), ALL_HISTORY)
    payment = as_float(out["payment_known"])
    out["payment_slope_3"] = roll_slope(payment, SHORT_WINDOW)
    out["payment_slope_12"] = roll_slope(payment, LONG_WINDOW)
    out["gmm_payment_slope"] = roll_slope(payment, ALL_HISTORY)
    out["gmm_consumption_slope"] = roll_slope(as_float(out["consumption"]), ALL_HISTORY)
    out["gmm_bill_total_slope"] = roll_slope(as_float(out["bill_total_amnt"]), ALL_HISTORY)
    out["gmm_opening_balance_slope"] = roll_slope(as_float(out["opening_balance"]), ALL_HISTORY)
    return out


def build_labels(df: pd.DataFrame, horizon: int, threshold: float) -> pd.DataFrame:
    """Label each as-of month with the debt bin of the balance `horizon` months later."""
    del threshold
    wide = df.pivot(index="uid", columns="month_idx", values="opening_balance")
    wide.columns = wide.columns.astype(int)
    columns = set(wide.columns.astype(int))
    pieces: list[pd.DataFrame] = []
    last = max(columns)
    for month in range(0, last - horizon + 1):
        future = [month + step for step in range(1, horizon + 1)]
        if month not in columns or any(col not in columns for col in future):
            continue
        block = wide[future]
        valid = block.notna().all(axis=1) & wide[month].notna()
        if not bool(valid.any()):
            continue
        future_max = block.loc[valid].max(axis=1)
        future_balance = block.loc[valid, future[-1]]
        pieces.append(pd.DataFrame({
            "uid": future_balance.index.to_numpy(),
            "month_idx": np.int64(month),
            "future_opening_balance": future_balance.to_numpy(dtype=np.float64),
            "future_max_opening_balance": future_max.to_numpy(dtype=np.float64),
        }))
    if not pieces:
        raise RuntimeError("No as-of month has a complete future horizon.")
    labels = pd.concat(pieces, ignore_index=True)
    labels["y"] = bin_index(labels["future_opening_balance"].to_numpy(dtype=np.float64))
    return labels


# Train, validation, and test are later blocks of months, separated by the horizon.
def build_split(
    horizon: int,
    n_val: int,
    n_test: int,
    min_history: int,
    embargo_before_test: bool,
    last_month_idx: int,
) -> dict | None:
    first = min_history - 1
    last_asof = last_month_idx - horizon
    test_end = last_asof
    test_start = test_end - n_test + 1
    cursor = test_start
    embargo: list[tuple[int, int]] = []
    if embargo_before_test:
        embargo.append((cursor - horizon, cursor - 1))
        cursor = cursor - horizon
    val_end = cursor - 1
    val_start = val_end - n_val + 1
    embargo.append((val_start - horizon, val_start - 1))
    train_end = val_start - horizon - 1
    spans = {
        "train": (first, train_end),
        "val": (val_start, val_end),
        "test": (test_start, test_end),
    }

    def covered(span: tuple[int, int]) -> set[int]:
        return set(range(span[0], span[1] + 1))

    if any(start > end or start < 0 for start, end in list(spans.values()) + embargo):
        return None
    blocks = [covered(spans[name]) for name in ("train", "val", "test")]
    blocks.extend(covered(span) for span in embargo)
    if len(set().union(*blocks)) != sum(len(block) for block in blocks):
        return None
    return {
        "train": spans["train"],
        "val": spans["val"],
        "test": spans["test"],
        "embargo": embargo,
        "gmm_asof": spans["train"][1],
        "horizon": horizon,
        "embargo_before_test": embargo_before_test,
    }


def resolve_split(
    horizon: int,
    n_val: int,
    n_test: int,
    min_history: int,
    last_month_idx: int = LAST_MONTH_IDX,
) -> dict:
    split = build_split(
        horizon, n_val, n_test, min_history,
        embargo_before_test=True, last_month_idx=last_month_idx,
    )
    relaxed = False
    if split is None:
        split = build_split(
            horizon, n_val, n_test, min_history,
            embargo_before_test=False, last_month_idx=last_month_idx,
        )
        relaxed = True
    if split is None:
        raise RuntimeError(
            "The horizon does not leave enough months for a train, validation, "
            "and test block. Shorten --horizon or reduce --val-months and --test-months."
        )
    split["relaxed"] = relaxed
    return split


def assign_split(month_idx: np.ndarray, split: dict) -> np.ndarray:
    labels = np.full(len(month_idx), "excluded", dtype=object)
    for name in ("train", "val", "test"):
        start, end = split[name]
        labels[(month_idx >= start) & (month_idx <= end)] = name
    for start, end in split["embargo"]:
        labels[(month_idx >= start) & (month_idx <= end)] = "embargo"
    return labels


def describe_split(split: dict) -> None:
    print("\nChronological split")
    for name in ("train", "val", "test"):
        start, end = split[name]
        print(f"  {name:8} {month_label(start)} through {month_label(end)}")
    for start, end in sorted(split["embargo"]):
        print(f"  embargo  {month_label(start)} through {month_label(end)}")
    if split["relaxed"]:
        print(
            "  The horizon did not leave room for an embargo before the test months. "
            "Validation labels can fall in a test as-of month. Training labels do not."
        )


def load_typology(path: Path) -> pd.DataFrame:
    """Load the saved mixture labels and number them 1-5 when they start at 0."""
    if not path.exists():
        raise FileNotFoundError(
            f"Payment typology file not found: {path}. Expected columns uid and gmm_cluster."
        )
    labels = pd.read_csv(path, usecols=["uid", "gmm_cluster"])
    labels = labels.dropna(subset=["uid", "gmm_cluster"])
    labels["uid"] = np.rint(labels["uid"].astype(float)).astype(np.int64)
    codes = labels["gmm_cluster"].astype(int)
    if int(codes.min()) == 0:
        labels["payment_cluster"] = codes + 1
        print("Typology numbers are the saved mixture codes plus one. Typology 5 is mixture code 4.")
    else:
        labels["payment_cluster"] = codes
        print("Using the typology numbers already stored in gmm_cluster.")
    labels = labels.drop_duplicates("uid")[["uid", "payment_cluster"]]
    print("Saved payment typologies")
    counts = labels["payment_cluster"].value_counts().sort_index()
    for typology, n_customers in counts.items():
        print(f"  typology {int(typology)}: {int(n_customers):,} customers")
    return labels


def safe_ap(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(average_precision_score(y, score))


def classification_at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y_bool = np.asarray(y).astype(bool)
    pred = np.asarray(score) >= threshold
    tp = int(np.sum(pred & y_bool))
    fp = int(np.sum(pred & ~y_bool))
    fn = int(np.sum(~pred & y_bool))
    tn = int(np.sum(~pred & ~y_bool))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    if np.isnan(precision) or np.isnan(recall) or precision + recall == 0:
        f1 = float("nan")
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    score = np.asarray(score, dtype=np.float64)
    finite = score[np.isfinite(score)]
    if len(finite) == 0:
        return 0.5
    candidates = np.unique(np.quantile(finite, np.linspace(0.01, 0.99, 199)))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        f1 = classification_at_threshold(y, score, float(threshold))["f1"]
        if not np.isnan(f1) and f1 > best_f1:
            best_f1 = float(f1)
            best_threshold = float(threshold)
    return best_threshold


def iter_slices(y: np.ndarray, opening: np.ndarray, threshold: float):
    del opening, threshold
    yield "all", np.ones(len(y), dtype=bool)


def append_metric(
    rows: list[dict],
    model: str,
    split_name: str,
    y: np.ndarray,
    score: np.ndarray,
    hard_score: np.ndarray,
    hard_threshold: float,
    opening: np.ndarray,
    delinquency_threshold: float,
    decision_rule: str,
    probability: bool,
) -> None:
    for slice_name, mask in iter_slices(y, opening, delinquency_threshold):
        if int(mask.sum()) == 0:
            continue
        ys = y[mask]
        ranked = score[mask]
        decided = hard_score[mask]
        stats = classification_at_threshold(ys, decided, hard_threshold)
        brier = float("nan")
        if probability and np.unique(ys).size > 1:
            brier = float(brier_score_loss(ys, np.clip(ranked, 0.0, 1.0)))
        rows.append({
            "model": model,
            "split": split_name,
            "slice": slice_name,
            "average_precision": safe_ap(ys, ranked),
            "precision": stats["precision"],
            "recall": stats["recall"],
            "f1": stats["f1"],
            "brier": brier,
            "n": int(mask.sum()),
            "positives": int(np.sum(ys)),
            "positive_rate": float(np.mean(ys)),
            "decision_rule": decision_rule,
            "decision_threshold": hard_threshold,
        })


def model_features(drop_opening_balance: bool, drop_bill_total: bool) -> list[str]:
    """Columns passed to the fitted models."""
    excluded = set()
    if drop_opening_balance:
        excluded.update(OPENING_BALANCE_FEATURES)
    if drop_bill_total:
        excluded.update(BILL_TOTAL_FEATURES)
    return [name for name in NUMERIC_FEATURES if name not in excluded]


# Logistic features: training-median fill, a missingness flag, then scaling in the pipeline.
def logit_matrix(
    df: pd.DataFrame,
    medians: dict[str, float],
    indicators: list[str],
    levels: list[int],
    include_typology: bool,
    features: list[str] | None = None,
) -> np.ndarray:
    columns = NUMERIC_FEATURES if features is None else features
    pieces = []
    for col in columns:
        values = as_float(df[col])
        if col in indicators:
            pieces.append(np.isnan(values).astype(np.float64))
        filled = np.where(np.isnan(values), medians[col], values)
        pieces.append(filled)
    if include_typology:
        clusters = df["payment_cluster"].astype(int).to_numpy()
        for level in levels:
            pieces.append((clusters == level).astype(np.float64))
    return np.column_stack(pieces)


# Tree features stay missing where the bill history is missing.
def tree_matrix(
    df: pd.DataFrame,
    levels: list[int],
    include_typology: bool,
    features: list[str] | None = None,
) -> pd.DataFrame:
    columns = NUMERIC_FEATURES if features is None else features
    base = df[columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    if not include_typology:
        return base
    clusters = df["payment_cluster"].astype(int).to_numpy()
    dummies = pd.DataFrame(
        {f"cluster_{level}": (clusters == level).astype(np.float32) for level in levels}
    )
    return pd.concat([base, dummies], axis=1)


def lightgbm_matrix(
    df: pd.DataFrame,
    levels: list[int],
    include_typology: bool,
    features: list[str] | None = None,
) -> pd.DataFrame:
    columns = NUMERIC_FEATURES if features is None else features
    frame = df[columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    if include_typology:
        frame["payment_cluster"] = pd.Categorical(
            df["payment_cluster"].astype(int).to_numpy(),
            categories=levels,
        )
    return frame


# LightGBM: 63 leaves, balanced classes, stop after 40 rounds without better validation loss.
def fit_lightgbm(
    train, val, y_train, y_val, levels, scale, n_estimators, seed,
    objective="binary", include_typology=True, features: list[str] | None = None,
):
    params = {
        "objective": objective,
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if objective == "binary":
        params["scale_pos_weight"] = scale
    else:
        params["class_weight"] = "balanced"
    model = lgb.LGBMClassifier(**params)
    metric = "average_precision" if objective == "binary" else "multi_logloss"
    fit_kwargs = {
        "eval_set": [(lightgbm_matrix(val, levels, include_typology, features), y_val)],
        "eval_metric": metric,
        "callbacks": [lgb.early_stopping(40, first_metric_only=True), lgb.log_evaluation(50)],
    }
    if include_typology:
        fit_kwargs["categorical_feature"] = ["payment_cluster"]
    model.fit(
        lightgbm_matrix(train, levels, include_typology, features),
        y_train,
        **fit_kwargs,
    )
    return model


def positive_shap(shap_values) -> np.ndarray:
    if hasattr(shap_values, "values"):
        values = np.asarray(shap_values.values)
    else:
        values = shap_values
    if isinstance(values, list):
        values = np.asarray(values[1] if len(values) > 1 else values[0])
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[-1] >= 2:
            values = values[:, :, 1]
        elif values.shape[0] == 2:
            values = values[1]
    return values


def save_shap_plots(
    model, test_df: pd.DataFrame, levels: list[int], out_dir: Path,
    sample_size: int, seed: int, include_typology: bool,
) -> str | None:
    try:
        import shap
    except ImportError:
        print("SHAP is not installed. Skip interpretation plots. Install it with: python -m pip install shap")
        return None

    frame = lightgbm_matrix(test_df, levels, include_typology)
    rng = np.random.default_rng(seed)
    take = min(sample_size, len(frame))
    chosen = rng.choice(len(frame), size=take, replace=False)
    sample = frame.iloc[chosen]
    explainer = shap.TreeExplainer(model.booster_)
    values = positive_shap(explainer.shap_values(sample))
    if values.ndim != 2 or values.shape != (len(sample), sample.shape[1]):
        raise RuntimeError(f"Unexpected SHAP array shape {values.shape}")

    plt.figure()
    shap.summary_plot(values, sample, show=False, max_display=15)
    plt.tight_layout()
    summary_path = out_dir / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.mean(np.abs(values), axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_name = str(sample.columns[int(order[0])])
    dependence_name = top_name
    for idx in order:
        candidate = sample.columns[int(idx)]
        if pd.api.types.is_numeric_dtype(sample[candidate]):
            dependence_name = str(candidate)
            break
    plt.figure()
    shap.dependence_plot(dependence_name, values, sample, show=False)
    plt.tight_layout()
    dependence_path = out_dir / "shap_dependence.png"
    plt.savefig(dependence_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP plots. Strongest feature in the sample: {top_name}")
    return str(top_name)


def plot_pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, (y, score) in curves.items():
        precision, recall, _ = precision_recall_curve(y, score)
        ap = safe_ap(y, score)
        ax.plot(recall, precision, label=f"{name}  AP {ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Test precision-recall")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot([0, 1], [0, 1], color="#888888", linewidth=1, label="matches observed rate")
    for name, (y, score) in curves.items():
        if np.unique(y).size < 2:
            continue
        clipped = np.clip(score, 0.0, 1.0)
        try:
            fraction, mean_pred = calibration_curve(y, clipped, n_bins=8, strategy="quantile")
        except ValueError:
            continue
        ax.plot(mean_pred, fraction, marker="o", label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed delinquency rate")
    ax.set_title("Test calibration")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_ap(monthly: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for model, part in monthly.groupby("model"):
        ordered = part.sort_values("month_idx")
        ax.plot(ordered["month"], ordered["average_precision"], marker="o", label=model)
    ax.set_xlabel("Test month")
    ax.set_ylabel("Average precision")
    ax.set_title("Test average precision by month")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_slices(slices: pd.DataFrame, path: Path) -> None:
    part = slices[(slices["model"] == "lightgbm") & (slices["slice_type"] == "payment_cluster")].copy()
    if part.empty:
        return
    part = part.sort_values("slice_value")
    x = np.arange(len(part))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.bar(x - 0.18, part["fp"], width=0.36, label="false alarms", color="#d73027")
    ax.bar(x + 0.18, part["fn"], width=0.36, label="missed delinquency", color="#4575b4")
    ax.set_xticks(x)
    ax.set_xticklabels([f"cluster {int(v)}" for v in part["slice_value"]])
    ax.set_ylabel("Test customers-months")
    ax.set_title("LightGBM errors by payment typology")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def error_slice_rows(model: str, y: np.ndarray, pred: np.ndarray, month_idx: np.ndarray, clusters: np.ndarray) -> list[dict]:
    rows = []
    y_bool = y.astype(bool)
    pred_bool = pred.astype(bool)
    frame = pd.DataFrame({
        "month_idx": month_idx,
        "payment_cluster": clusters,
        "fp": pred_bool & ~y_bool,
        "fn": ~pred_bool & y_bool,
        "tp": pred_bool & y_bool,
        "tn": ~pred_bool & ~y_bool,
        "y": y_bool,
    })
    for slice_type, column in (("month", "month_idx"), ("payment_cluster", "payment_cluster")):
        for value, part in frame.groupby(column):
            rows.append({
                "model": model,
                "slice_type": slice_type,
                "slice_value": int(value),
                "month": month_label(int(value)) if slice_type == "month" else "",
                "n": int(len(part)),
                "positives": int(part["y"].sum()),
                "tp": int(part["tp"].sum()),
                "fp": int(part["fp"].sum()),
                "fn": int(part["fn"].sum()),
                "tn": int(part["tn"].sum()),
            })
    return rows


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def bin_representatives(indices: np.ndarray, edges: np.ndarray = BIN_EDGES) -> np.ndarray:
    """KSH value used for each bin: the midpoint, or the outer edge for an open tail."""
    centers = np.empty(len(edges) + 1, dtype=np.float64)
    centers[0] = edges[0]
    centers[1:-1] = (edges[:-1] + edges[1:]) / 2.0
    centers[-1] = edges[-1]
    clipped = np.clip(np.asarray(indices, dtype=np.int64), 0, len(centers) - 1)
    return centers[clipped]


# Exact accuracy, within-one-bin accuracy, class averages, and bin and KSH error.
def score_bins(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Exact and near-bin accuracy, class-averaged precision/recall/F1, and bin distance."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = int(len(y_true))
    if n == 0:
        empty = float("nan")
        return {
            "accuracy": empty,
            "adjacent_accuracy": empty,
            "macro_precision": empty,
            "macro_recall": empty,
            "macro_f1": empty,
            "weighted_f1": empty,
            "mae_bins": empty,
            "rmse_bins": empty,
            "mae_ksh": empty,
            "rmse_ksh": empty,
            "n": 0,
            "n_bins_present": 0,
        }
    present = np.unique(y_true)
    labels = present.tolist()
    gap = (y_true - y_pred).astype(np.float64)
    money = bin_representatives(y_true) - bin_representatives(y_pred)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "adjacent_accuracy": float(np.mean(np.abs(gap) <= 1)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "mae_bins": float(np.mean(np.abs(gap))),
        "rmse_bins": float(np.sqrt(np.mean(gap ** 2))),
        "mae_ksh": float(np.mean(np.abs(money))),
        "rmse_ksh": float(np.sqrt(np.mean(money ** 2))),
        "n": n,
        "n_bins_present": int(len(present)),
    }


def class_metric_rows(model: str, split_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    rows = []
    for index, name in enumerate(bin_names()):
        mask = y_true == index
        n = int(mask.sum())
        predicted_mask = y_pred == index
        n_pred = int(predicted_mask.sum())
        tp = int(np.sum(mask & predicted_mask))
        precision = tp / n_pred if n_pred else float("nan")
        recall = tp / n if n else float("nan")
        if n == 0 or not np.isfinite(precision) or precision + recall == 0:
            f1 = 0.0 if n else float("nan")
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        rows.append({
            "model": model,
            "split": split_name,
            "bin_index": index,
            "bin": name,
            "bin_label": bin_axis_label(index),
            "n": n,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predicted": n_pred,
        })
    return rows


# Figures: confusion shares, true-bin counts, recall, and error rate by bin.
def plot_bin_confusion(matrix: np.ndarray, path: Path) -> None:
    setup_font()
    apply_style()
    counts = matrix.sum(axis=1).astype(np.float64)
    totals = counts.reshape(-1, 1)
    shares = np.divide(matrix, totals, out=np.zeros(matrix.shape, dtype=np.float64), where=totals > 0)
    labels = [short_bin_label(i) for i in range(matrix.shape[0])]
    y = np.arange(len(labels))
    size = max(8.5, 0.42 * len(labels) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    image = ax.imshow(shares, cmap=earth_share_cmap(), vmin=0, vmax=1, origin="lower", aspect="auto")
    peak = float(counts.max()) if counts.size else 1.0
    max_length = 12.0
    bar_width = 0.85
    plt.rcParams["hatch.linewidth"] = 0.6
    ax.plot(
        [-0.5, len(labels) - 0.5],
        [-0.5, len(labels) - 0.5],
        color="#1a1a1a",
        linestyle=(0, (1.2, 1.6)),
        linewidth=0.7,
        zorder=2,
    )
    for index, count in enumerate(counts):
        if count <= 0 or peak <= 0:
            continue
        length = max_length * (count / peak)
        bar = plt.Rectangle(
            (-bar_width / 2.0, 0.0),
            bar_width,
            length,
            facecolor="#2f4609",
            edgecolor="#efe8d6",
            hatch="///",
            linewidth=0.4,
            alpha=0.45,
            zorder=3,
        )
        bar.set_transform(
            plt.matplotlib.transforms.Affine2D().rotate_deg(45).translate(index, index) + ax.transData
        )
        ax.add_patch(bar)
    ax.set_xticks(y)
    ax.set_yticks(y)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted bin")
    ax.set_ylabel("True bin")
    ax.set_title("Predicted bin versus the true bin")
    ax.set_axisbelow(True)
    ax.grid(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Share of the true bin")
    colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    count_mark = plt.Rectangle(
        (0, 0), 1, 1, facecolor="#2f4609", edgecolor="#efe8d6", hatch="///", alpha=0.55,
    )
    ax.legend(
        [count_mark],
        [f"Customer-months (longest = {peak:,.0f})"],
        loc="lower right",
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def earth_share_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "earth_share",
        ["#f7f4ea", "#c4b896", "#7f9a62", "#2f4609"],
    )


def plot_model_confusion_grid(panels: list[tuple[str, np.ndarray]], path: Path) -> None:
    setup_font()
    apply_style()
    if not panels:
        return
    cmap = earth_share_cmap()
    labels = [bin_axis_label(i) for i in range(panels[0][1].shape[0])]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 13.2))
    image = None
    for ax, (title, matrix) in zip(axes.ravel(), panels):
        counts = matrix.sum(axis=1).astype(np.float64).reshape(-1, 1)
        shares = np.divide(matrix, counts, out=np.zeros(matrix.shape, dtype=np.float64), where=counts > 0)
        image = ax.imshow(shares, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto", interpolation="nearest")
        ax.plot(
            [-0.5, len(labels) - 0.5],
            [-0.5, len(labels) - 0.5],
            color="#1a1a1a",
            linestyle=(0, (1.2, 1.6)),
            linewidth=0.7,
            zorder=2,
        )
        ax.set_xticks(y)
        ax.set_yticks(y)
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_xlabel("Predicted bin")
        ax.set_ylabel("Bin three months later")
        ax.set_title(title)
        ax.grid(False)
        ax.tick_params(length=0)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.subplots_adjust(right=0.90, hspace=0.38, wspace=0.28)
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    colorbar.set_label("Share of the true bin")
    colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bin_recall(table: pd.DataFrame, path: Path) -> None:
    setup_font()
    apply_style()
    test = table[table["split"] == "test"]
    order = test[(test["model"] == "lightgbm") & (test["n"] > 0)].sort_values("bin_index")
    if order.empty:
        return
    current = test[test["model"] == "current_bin"].set_index("bin_index")
    y = np.arange(len(order))
    current_recall = [
        float(current.loc[idx, "recall"]) if idx in current.index else np.nan
        for idx in order["bin_index"]
    ]
    fig_height = max(6.0, 0.38 * len(order))
    fig, ax = plt.subplots(figsize=(8.5, fig_height))
    ax.barh(y - 0.18, current_recall, height=0.36, color="#bdbdbd", label="Stay in the current bin")
    ax.barh(y + 0.18, order["recall"].to_numpy(dtype=np.float64), height=0.36, color="#4575b4", label="LightGBM")
    ax.set_yticks(y)
    ax.set_yticklabels(order["bin_label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share predicted in the true bin")
    ax.set_ylabel("Bin three months later")
    ax.set_title("Recall by debt bin")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bin_error(table: pd.DataFrame, path: Path) -> None:
    setup_font()
    apply_style()
    test = table[(table["split"] == "test") & (table["n"] > 0)]
    order = test[test["model"] == "lightgbm"].sort_values("bin_index")
    if order.empty:
        return
    series = [
        ("current_bin", "Stay in the current bin", "#c4b896", "#5c5340", "..."),
        ("lightgbm", "LightGBM", "#2f4609", "#efe8d6", "///"),
        ("xgboost", "XGBoost", "#7f9a62", "#24300f", "xxx"),
    ]
    present = [item for item in series if (test["model"] == item[0]).any()]
    y = np.arange(len(order))
    height = 0.8 / max(len(present), 1)
    offsets = (np.arange(len(present)) - (len(present) - 1) / 2.0) * height
    fig_height = max(7.5, 0.48 * len(order))
    fig, ax = plt.subplots(figsize=(8.6, fig_height))
    plt.rcParams["hatch.linewidth"] = 0.6
    for offset, (model, label, color, edge, hatch) in zip(offsets, present):
        rows = test[test["model"] == model].set_index("bin_index")
        error = [
            1.0 - float(rows.loc[idx, "recall"]) if idx in rows.index else np.nan
            for idx in order["bin_index"]
        ]
        ax.barh(
            y + offset,
            error,
            height=height * 0.92,
            color=color,
            edgecolor=edge,
            hatch=hatch,
            linewidth=0.4,
            label=label,
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(order["bin_label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share predicted in a different bin")
    ax.set_ylabel("Bin three months later")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_design(horizon: int) -> None:
    print("Outcome")
    print(
        f"  Debt bin of the opening balance {horizon} calendar months later. "
        f"All {horizon} future months must have a bill."
    )
    print("Bins")
    print(
        "  Narrow within 1,000 KSH of zero, wider for large balances, "
        f"from {BIN_EDGES[0]:,.0f} to {BIN_EDGES[-1]:,.0f} KSH."
    )
    print("Population")
    print("  Known customers after at least 3 observed bills, including customers already in a high-debt bin.")
    print("Baseline")
    print("  Predict the bin of the current opening balance.")
    print("LightGBM")
    print("  Primary model. Class weights balance the bins. Multiclass log loss selects the iteration.")


def print_metric_table(metrics: pd.DataFrame) -> None:
    view = metrics[metrics["split"] == "test"].copy()
    if view.empty:
        return
    print("\nTest classification")
    print(
        f"  {'model':16} {'exact':>8} {'within 1':>10} {'precision':>10} "
        f"{'recall':>8} {'macro F1':>9} {'weighted F1':>12} {'rows':>8}"
    )
    for row in view.itertuples(index=False):
        print(
            f"  {row.model:16} {row.accuracy:8.1%} {row.adjacent_accuracy:10.1%} "
            f"{row.macro_precision:10.1%} {row.macro_recall:8.1%} {row.macro_f1:9.1%} "
            f"{row.weighted_f1:12.1%} {row.n:8,}"
        )
    print("\nTest bin error")
    print(f"  {'model':16} {'MAE bins':>10} {'RMSE bins':>10} {'MAE KSH':>12} {'RMSE KSH':>12}")
    for row in view.itertuples(index=False):
        print(
            f"  {row.model:16} {row.mae_bins:10.2f} {row.rmse_bins:10.2f} "
            f"{row.mae_ksh:12,.0f} {row.rmse_ksh:12,.0f}"
        )
    print("  Precision, recall, and F1 average the bins that appear in the test truth.")
    print("  MAE and RMSE in KSH compare the midpoints of the true and predicted bins.")


# Build features, fit the stay rule, logistic regression, LightGBM, and XGBoost, then score.
def run_pipeline(raw: pd.DataFrame, args, out_dir: Path) -> dict:
    started = time.perf_counter()
    runtimes: dict[str, float] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_font()
    apply_style()
    print_design(args.horizon)

    t0 = time.perf_counter()
    monthly = finalize_monthly(raw, last_month_idx=None)
    last_month = int(monthly["month_idx"].max())
    print(
        f"Billing months: {month_label(int(monthly['month_idx'].min()))} "
        f"through {month_label(last_month)}"
    )
    monthly = add_payment_columns(monthly)
    print("Building history features from earlier bills only")
    monthly = add_history_features(monthly)
    runtimes["features_seconds"] = time.perf_counter() - t0

    n_customers = int(monthly["uid"].nunique())
    bills_per_customer = monthly.groupby("uid")["month_idx"].nunique()
    print(f"Customers in the modeling window: {n_customers:,}")
    print(f"Mean observed bills per customer: {bills_per_customer.mean():.2f}")

    # A row is labeled only when each of the next three months has a bill.
    labels = build_labels(monthly, args.horizon, 0.0)
    before = len(monthly)
    monthly = monthly.merge(labels, on=["uid", "month_idx"], how="inner")
    print(
        f"Labeled customer-months: {len(monthly):,} of {before:,} observed bills "
        f"({before - len(monthly):,} dropped for an incomplete {args.horizon}-month future)"
    )
    print(f"Labeled rows span {int(monthly['y'].nunique()):,} debt bins.")

    split = resolve_split(
        args.horizon, args.val_months, args.test_months, args.min_history, last_month,
    )
    describe_split(split)
    monthly["split"] = assign_split(monthly["month_idx"].to_numpy(), split)

    model_df = monthly[
        monthly["split"].isin(["train", "val", "test"])
        & (monthly["months_seen"] >= args.min_history)
    ].copy()
    model_df = restrict_current_balance(model_df, args.opening_min, args.opening_max)
    counts = model_df.groupby("split").size()
    print("\nLabeled rows")
    for name in ("train", "val", "test"):
        part = model_df.loc[model_df["split"] == name, "y"]
        n_bins = int(part.nunique()) if len(part) else 0
        print(f"  {name:8} {int(counts.get(name, 0)):,}   debt bins {n_bins}")
    for name in ("train", "val", "test"):
        if int(counts.get(name, 0)) == 0 or model_df.loc[model_df["split"] == name, "y"].nunique() < 2:
            raise RuntimeError(f"The {name} block does not contain at least two debt bins.")

    train = model_df[model_df["split"] == "train"]
    val = model_df[model_df["split"] == "val"]
    test = model_df[model_df["split"] == "test"]
    train_uids = set(train["uid"])
    known_share = float(test["uid"].isin(train_uids).mean())
    print(
        f"Share of test rows whose customer also appears in training: {known_share:.1%}. "
        "The split holds out future months, not new customers."
    )

    # Stay rule: predict the bin of the current opening balance.
    print("The baseline uses the current balance bin.")
    include_typology = False
    levels: list[int] = []
    y_train = train["y"].to_numpy(dtype=np.int64)
    y_val = val["y"].to_numpy(dtype=np.int64)
    y_test = test["y"].to_numpy(dtype=np.int64)
    classes, class_map = encode_known_classes(y_train)
    y_train_enc = apply_class_map(y_train, class_map)
    y_val_enc = apply_class_map(y_val, class_map)
    val_known = y_val_enc >= 0
    if not bool(val_known.any()):
        raise RuntimeError("Validation does not contain any debt bin seen in training.")
    val_fit = val.iloc[np.flatnonzero(val_known)].copy()
    y_val_fit = y_val_enc[val_known]

    predicted: dict[str, dict[str, np.ndarray]] = {
        "val": {"current_bin": bin_index(val["opening_balance"].to_numpy(dtype=np.float64))},
        "test": {"current_bin": bin_index(test["opening_balance"].to_numpy(dtype=np.float64))},
    }

    features = model_features(args.drop_opening_balance, args.drop_bill_total)
    excluded = [name for name in NUMERIC_FEATURES if name not in features]
    if excluded:
        print(
            f"\nFitted models exclude {', '.join(excluded)}. "
            "The stay-in-bin baseline still uses the current balance."
        )
    else:
        print(f"\nFitted models use {len(features)} features, including the current opening balance.")

    medians = {}
    indicators = []
    for col in features:
        median = pd.to_numeric(train[col], errors="coerce").median()
        medians[col] = 0.0 if pd.isna(median) else float(median)
        if pd.to_numeric(train[col], errors="coerce").isna().any():
            indicators.append(col)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(logit_matrix(train, medians, indicators, levels, include_typology, features))
    x_val = scaler.transform(logit_matrix(val, medians, indicators, levels, include_typology, features))
    x_test = scaler.transform(logit_matrix(test, medians, indicators, levels, include_typology, features))

    def decode(encoded: np.ndarray) -> np.ndarray:
        return classes[np.rint(encoded).astype(np.int64)]

    # Logistic regression imputes missing values with the training median and standardizes features.
    print("\nFitting logistic regression")
    t0 = time.perf_counter()
    logit = LogisticRegression(
        class_weight="balanced",
        max_iter=500,
        solver="lbfgs",
        random_state=args.seed,
    )
    logit.fit(x_train, y_train_enc)
    runtimes["logistic_seconds"] = time.perf_counter() - t0
    predicted["val"]["logistic"] = decode(logit.predict(x_val))
    predicted["test"]["logistic"] = decode(logit.predict(x_test))
    print(f"  logistic regression: {runtimes['logistic_seconds']:.1f} seconds")

    # LightGBM keeps missing values missing and stops on validation log loss.
    print("\nFitting LightGBM")
    t0 = time.perf_counter()
    lgb_model = fit_lightgbm(
        train, val_fit, y_train_enc, y_val_fit, levels, 1.0,
        args.n_estimators, args.seed, objective="multiclass",
        include_typology=include_typology, features=features,
    )
    runtimes["lightgbm_seconds"] = time.perf_counter() - t0
    predicted["val"]["lightgbm"] = decode(
        lgb_model.predict(lightgbm_matrix(val, levels, include_typology, features))
    )
    predicted["test"]["lightgbm"] = decode(
        lgb_model.predict(lightgbm_matrix(test, levels, include_typology, features))
    )
    best_iteration = getattr(lgb_model, "best_iteration_", None)
    print(f"  LightGBM: {runtimes['lightgbm_seconds']:.1f} seconds, best iteration {best_iteration}")
    lgb_model.booster_.save_model(str(out_dir / "lightgbm_model.txt"))
    importance = pd.DataFrame({
        "feature": lgb_model.booster_.feature_name(),
        "gain": lgb_model.booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False)
    importance.to_csv(out_dir / "lightgbm_gain.csv", index=False)

    if not args.skip_xgboost:
        try:
            import xgboost as xgb
        except ImportError:
            print("XGBoost is not installed. Skip that comparison. Install it with: python -m pip install xgboost")
        else:
            # XGBoost uses the same draw, cap, and early stopping as LightGBM.
            print("\nFitting XGBoost")
            t0 = time.perf_counter()
            x_train_tree = tree_matrix(train, levels, include_typology, features)
            x_val_tree = tree_matrix(val_fit, levels, include_typology, features)
            x_test_tree = tree_matrix(test, levels, include_typology, features)
            class_counts = np.bincount(y_train_enc)
            class_weights = len(y_train_enc) / (len(classes) * np.maximum(class_counts, 1))
            xgb_model = xgb.XGBClassifier(
                n_estimators=args.n_estimators,
                learning_rate=0.05,
                max_depth=6,
                min_child_weight=20,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=len(classes),
                eval_metric="mlogloss",
                early_stopping_rounds=40,
                tree_method="hist",
                random_state=args.seed,
                n_jobs=-1,
            )
            xgb_model.fit(
                x_train_tree,
                y_train_enc,
                sample_weight=class_weights[y_train_enc],
                eval_set=[(x_val_tree, y_val_fit)],
                verbose=False,
            )
            runtimes["xgboost_seconds"] = time.perf_counter() - t0
            predicted["val"]["xgboost"] = decode(xgb_model.predict(tree_matrix(val, levels, include_typology, features)))
            predicted["test"]["xgboost"] = decode(xgb_model.predict(x_test_tree))
            print(
                f"  XGBoost: {runtimes['xgboost_seconds']:.1f} seconds, "
                f"best iteration {getattr(xgb_model, 'best_iteration', None)}"
            )

    # Score validation and test. The test months are not used to fit or stop the trees.
    truth = {"val": y_val, "test": y_test}
    metric_rows = []
    class_rows: list[dict] = []
    for split_name in ("val", "test"):
        for model_name, pred in predicted[split_name].items():
            stats = score_bins(truth[split_name], pred)
            metric_rows.append({"model": model_name, "split": split_name, **stats})
            class_rows.extend(class_metric_rows(model_name, split_name, truth[split_name], pred))
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    class_metrics = pd.DataFrame(class_rows)
    class_metrics.to_csv(out_dir / "bin_class_metrics.csv", index=False)
    print_metric_table(metrics)

    names = bin_names()
    matrix = confusion_matrix(
        y_test,
        predicted["test"]["lightgbm"],
        labels=list(range(len(names))),
    )
    confusion = pd.DataFrame(matrix, index=names, columns=names)
    confusion.to_csv(out_dir / "bin_confusion.csv")

    test_months = test["month_idx"].to_numpy()
    predictions = pd.DataFrame({
        "uid": test["uid"].to_numpy(),
        "month": [month_label(int(v)) for v in test_months],
        "opening_balance": test["opening_balance"].to_numpy(dtype=np.float64),
        "future_opening_balance": test["future_opening_balance"].to_numpy(dtype=np.float64),
        "bin": y_test,
        "bin_label": [bin_axis_label(int(v)) for v in y_test],
        "current_bin": predicted["test"]["current_bin"],
        "predicted_bin": predicted["test"]["lightgbm"],
        "predicted_bin_logistic": predicted["test"]["logistic"],
        "months_seen": test["months_seen"].to_numpy(),
        "delinquency_correct": delinquency_correct(y_test, predicted["test"]["lightgbm"]),
    })
    if "xgboost" in predicted["test"]:
        predictions["predicted_bin_xgboost"] = predicted["test"]["xgboost"]
    predictions.to_csv(out_dir / "test_predictions.csv", index=False)
    print(
        f"Delinquency is an opening balance of {DELINQUENCY_KSH:,.0f} KSH or more. "
        f"LightGBM calls that correctly on {predictions['delinquency_correct'].mean():.1%} of test rows."
    )

    feature_dictionary = pd.DataFrame([
        {"feature": feature, "description": note} for feature, note in FEATURE_NOTES.items()
    ])
    feature_dictionary.to_csv(out_dir / "feature_dictionary.csv", index=False)

    try:
        plot_bin_confusion(matrix, out_dir / "bin_confusion.png")
        confusion_panels = [
            ("Stay in the current bin", confusion_matrix(y_test, predicted["test"]["current_bin"], labels=list(range(len(names))))),
            ("Logistic regression", confusion_matrix(y_test, predicted["test"]["logistic"], labels=list(range(len(names))))),
            ("LightGBM", matrix),
        ]
        if "xgboost" in predicted["test"]:
            confusion_panels.append(
                ("XGBoost", confusion_matrix(y_test, predicted["test"]["xgboost"], labels=list(range(len(names)))))
            )
        plot_model_confusion_grid(confusion_panels, out_dir / "bin_confusion_models.png")
        plot_bin_recall(class_metrics, out_dir / "bin_recall.png")
        plot_bin_error(class_metrics, out_dir / "bin_error.png")
    except Exception:
        print("One of the evaluation plots failed. Metrics were still saved.")
        traceback.print_exc()

    runtimes["total_seconds"] = time.perf_counter() - started
    pd.DataFrame([{"step": key, "seconds": value} for key, value in runtimes.items()]).to_csv(
        out_dir / "runtime.csv", index=False
    )
    test_metrics = metrics[metrics["split"] == "test"].set_index("model")
    if args.opening_min is None and args.opening_max is None:
        population = (
            "Known customers with at least 3 observed bills, including customers already "
            "in a high-debt bin."
        )
    else:
        low = "-infinity" if args.opening_min is None else f"{args.opening_min:,.0f}"
        high = "infinity" if args.opening_max is None else f"{args.opening_max:,.0f}"
        population = (
            f"Labeled months whose current opening balance is in [{low}, {high}) KSH, "
            "after at least 3 observed bills. The label can still be a bin outside that range."
        )
    summary = {
        "outcome": (
            f"Debt bin of the opening balance {args.horizon} calendar months later, "
            "when every one of those months has an observed bill."
        ),
        "population": population,
        "opening_balance_min": args.opening_min,
        "opening_balance_max": args.opening_max,
        "dropped_features": [name for name in NUMERIC_FEATURES if name not in features],
        "model_features": features,
        "horizon_months": args.horizon,
        "bin_edges_ksh": BIN_EDGES.tolist(),
        "bins": names,
        "split": {
            name: [month_label(split[name][0]), month_label(split[name][1])]
            for name in ("train", "val", "test")
        },
        "embargo": [
            [month_label(start), month_label(end)] for start, end in split["embargo"]
        ],
        "relaxed_embargo": split["relaxed"],
        "test_rows_from_customers_seen_in_training": known_share,
        "test_accuracy": {
            model: float(test_metrics.loc[model, "accuracy"]) for model in test_metrics.index
        },
        "test_adjacent_accuracy": {
            model: float(test_metrics.loc[model, "adjacent_accuracy"]) for model in test_metrics.index
        },
        "test_macro_precision": {
            model: float(test_metrics.loc[model, "macro_precision"]) for model in test_metrics.index
        },
        "test_macro_recall": {
            model: float(test_metrics.loc[model, "macro_recall"]) for model in test_metrics.index
        },
        "test_macro_f1": {
            model: float(test_metrics.loc[model, "macro_f1"]) for model in test_metrics.index
        },
        "test_weighted_f1": {
            model: float(test_metrics.loc[model, "weighted_f1"]) for model in test_metrics.index
        },
        "test_mae_bins": {
            model: float(test_metrics.loc[model, "mae_bins"]) for model in test_metrics.index
        },
        "test_rmse_bins": {
            model: float(test_metrics.loc[model, "rmse_bins"]) for model in test_metrics.index
        },
        "test_mae_ksh": {
            model: float(test_metrics.loc[model, "mae_ksh"]) for model in test_metrics.index
        },
        "test_rmse_ksh": {
            model: float(test_metrics.loc[model, "rmse_ksh"]) for model in test_metrics.index
        },
        "runtimes_seconds": runtimes,
        "lightgbm_best_iteration": best_iteration,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(json_ready(summary), indent=2), encoding="utf-8")
    print(f"\nSaved outputs to {out_dir}")
    print(f"Total runtime: {runtimes['total_seconds']:.1f} seconds")
    return {
        "metrics": metrics,
        "known_share": known_share,
        "split": split,
        "summary": summary,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--billing", type=Path, default=DEFAULT_BILLING, help="Raw billing CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Directory for metrics and plots.")
    parser.add_argument("--horizon", type=int, default=HORIZON, help="Future calendar months in the label.")
    parser.add_argument("--min-history", type=int, default=MIN_HISTORY, help="Minimum observed bills before a row is scored.")
    parser.add_argument("--val-months", type=int, default=3)
    parser.add_argument("--test-months", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--shap-sample", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None, help="Keep only the first in-window rows. For smoke tests.")
    parser.add_argument("--max-uids", type=int, default=None, help="Random sample of customers after the window filter.")
    parser.add_argument(
        "--opening-min",
        type=float,
        default=None,
        help="Keep labeled months whose current opening balance is at least this many KSH.",
    )
    parser.add_argument(
        "--opening-max",
        type=float,
        default=None,
        help="Keep labeled months whose current opening balance is below this many KSH. "
        "Use 0 and 5000 for the 0 to 5,000 KSH bins.",
    )
    parser.add_argument(
        "--drop-opening-balance",
        action="store_true",
        help="Fit without opening_balance and its 3-bill and 12-bill averages. "
        "The label and the stay-in-bin baseline still use the balance.",
    )
    parser.add_argument(
        "--drop-bill-total",
        action="store_true",
        help="Fit without the 3-bill and 12-bill averages of bill_total_amnt.",
    )
    parser.add_argument("--skip-xgboost", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run leakage and end-to-end checks on synthetic bills.")
    return parser.parse_args(argv)


def assert_close(actual, expected, message: str) -> None:
    if not np.allclose(actual, expected, equal_nan=True, rtol=1e-6, atol=1e-6):
        raise AssertionError(f"{message}: got {actual}, expected {expected}")


def run_self_test() -> None:
    print("Checking the month index, the purged split, and payment lag")
    if month_label(0) != "2021-08" or month_label(24) != "2023-08" or month_label(9) != "2022-05":
        raise AssertionError(f"Month labels are wrong: 0={month_label(0)}, 9={month_label(9)}, 24={month_label(24)}")
    later = pd.DataFrame([{
        "uid": 9,
        "date": idx_to_timestamp(25),
        "consumption": 1.0,
        "opening_balance": 1.0,
        "bill_amnt": 1.0,
        "bill_total_amnt": 1.0,
    }])
    if finalize_monthly(later, last_month_idx=None)["month_idx"].tolist() != [25]:
        raise AssertionError("A bill after August 2023 was dropped.")
    try:
        finalize_monthly(later)
    except RuntimeError:
        pass
    else:
        raise AssertionError("The default month cap no longer stops at August 2023.")

    split = resolve_split(3, 3, 3, 3)
    if split["relaxed"]:
        raise AssertionError("A 3-month horizon should still leave a strict embargo.")
    expected = {
        "train": ("2021-10", "2022-05"),
        "val": ("2022-09", "2022-11"),
        "test": ("2023-03", "2023-05"),
    }
    for name, (start, end) in expected.items():
        got = (month_label(split[name][0]), month_label(split[name][1]))
        if got != (start, end):
            raise AssertionError(f"{name} span is {got}, expected {(start, end)}")
    if split["train"][1] + 3 >= split["val"][0] or split["val"][1] + 3 >= split["test"][0]:
        raise AssertionError("A label window overlaps the next block's as-of months.")

    rows = []
    for month in range(25):
        rows.append({
            "uid": 1,
            "date": idx_to_timestamp(month),
            "consumption": float(month),
            "opening_balance": 100.0,
            "bill_amnt": 500.0,
            "bill_total_amnt": 1000.0 + 10.0 * month,
        })
    base = add_history_features(add_payment_columns(finalize_monthly(pd.DataFrame(rows))))
    row = base.loc[base["month_idx"] == 5].iloc[0]
    assert_close(row["avg_consumption_3"], 4.0, "3-bill consumption mean")
    assert_close(row["avg_consumption_12"], 2.5, "partial 12-bill consumption mean")
    assert_close(row["avg_estimated_payment_3"], 930.0, "lagged 3-bill payment mean")
    assert_close(row["payment_slope_3"], 10.0, "payment slope")
    assert_close(row["payfull_rate"], 1.0, "pay-in-full rate")
    if int(row["months_seen"]) != 6:
        raise AssertionError("months_seen should count observed bills through month t.")

    leaked = base.copy()
    future = leaked["month_idx"] >= 6
    leaked.loc[future, "consumption"] = 999.0
    leaked.loc[future, "opening_balance"] = 99999.0
    leaked.loc[future, "bill_total_amnt"] = 1.0
    raw_cols = ["uid", "date", "consumption", "opening_balance", "bill_amnt", "bill_total_amnt", "month_idx"]
    leaked = add_history_features(add_payment_columns(leaked[raw_cols].copy()))
    before = base.loc[base["month_idx"] == 5, NUMERIC_FEATURES + GMM_FEATURES].iloc[0]
    after = leaked.loc[leaked["month_idx"] == 5, NUMERIC_FEATURES + GMM_FEATURES].iloc[0]
    assert_close(after.to_numpy(dtype=np.float64), before.to_numpy(dtype=np.float64), "future bills changed past features")

    balance_rows = []
    for month in range(25):
        balance_rows.append({
            "uid": 2,
            "date": idx_to_timestamp(month),
            "consumption": 1.0,
            "opening_balance": 0.0 if month < 12 else 30_000.0,
            "bill_amnt": 100.0,
            "bill_total_amnt": 100.0,
        })
    labeled = build_labels(finalize_monthly(pd.DataFrame(balance_rows)), 3, 25_000.0)
    by_month = labeled.set_index("month_idx")
    if float(by_month.loc[8, "future_opening_balance"]) != 0.0:
        raise AssertionError("Month t+3 should still be the zero balance.")
    if float(by_month.loc[9, "future_opening_balance"]) != 30_000.0:
        raise AssertionError("Month t+3 should be the balance after the jump.")
    if float(by_month.loc[9, "future_max_opening_balance"]) != 30_000.0:
        raise AssertionError("The future maximum column is no longer written.")
    expected_bins = bin_index(np.array([0.0, 30_000.0, 30_000.0]))
    got_bins = by_month.loc[[8, 9, 11], "y"].to_numpy(dtype=np.int64)
    if not np.array_equal(got_bins, expected_bins):
        raise AssertionError(f"Future-bin labels are wrong: {got_bins.tolist()}")
    edges_check = bin_index(np.array([-150_000.0, -100_000.0, 0.0, 500_000.0, 500_000.01]))
    if list(edges_check) != [0, 1, int(bin_index(np.array([0.0]))[0]), len(BIN_EDGES) - 1, len(BIN_EDGES)]:
        raise AssertionError(f"Debt bins are wrong: {edges_check.tolist()}")

    print("Checking the model path on a synthetic panel")
    rng = np.random.default_rng(0)
    synthetic = []
    # Early jumpers change balance during training.
    for uid in range(1, 321):
        if uid <= 120:
            kind, consumption = "low", 10.0
        elif uid <= 180:
            kind, consumption = "early", 30.0
        elif uid <= 240:
            kind, consumption = "validation", 30.0
        else:
            kind, consumption = "late", 45.0
        for month in range(25):
            if kind == "early":
                opening = 3_000.0 if month < 11 else 40_000.0
            elif kind == "validation":
                opening = 3_000.0 if month < 16 else 40_000.0
            elif kind == "late":
                opening = 3_000.0 if month < 22 else 40_000.0
            else:
                opening = 800.0
            synthetic.append({
                "uid": uid,
                "date": idx_to_timestamp(month),
                "consumption": consumption + float(rng.normal(0, 0.5)),
                "opening_balance": opening,
                "bill_amnt": 200.0,
                "bill_total_amnt": 400.0,
            })
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        args = parse_args([
            "--output", tmp,
            "--n-estimators", "40",
            "--shap-sample", "150",
            "--skip-xgboost",
        ])
        result = run_pipeline(pd.DataFrame(synthetic), args, Path(tmp))
        predictions = pd.read_csv(Path(tmp) / "test_predictions.csv")
        if float(predictions["opening_balance"].max()) < 25_000:
            raise AssertionError("Customers already in a high-debt bin were dropped.")
        if predictions["predicted_bin"].isna().any():
            raise AssertionError("LightGBM did not predict a bin for every test row.")
        if "payment_cluster" in predictions.columns:
            raise AssertionError("Payment typology was included in the predictions.")
        if "delinquency_correct" not in predictions.columns:
            raise AssertionError("The delinquency column is missing from the predictions.")
        cutoff = delinquency_cutoff()
        expected = (
            (predictions["bin"].to_numpy() >= cutoff) == (predictions["predicted_bin"].to_numpy() >= cutoff)
        ).astype(np.int64)
        if not np.array_equal(predictions["delinquency_correct"].to_numpy(), expected):
            raise AssertionError("delinquency_correct does not match the 5,000 KSH threshold.")
        scored = result["metrics"]
        current = scored[(scored["model"] == "current_bin") & (scored["split"] == "test")]
        learned = scored[(scored["model"] == "lightgbm") & (scored["split"] == "test")]
        if current.empty or learned.empty:
            raise AssertionError("Test metrics are missing the current-bin baseline or LightGBM.")
        accuracy = float(current.iloc[0]["accuracy"])
        if not 0.0 < accuracy < 1.0:
            raise AssertionError(f"Current-bin baseline accuracy should be partial, got {accuracy}.")
        for name in ("metrics.csv", "run_summary.json", "bin_confusion.csv", "bin_confusion.png", "test_predictions.csv"):
            if not (Path(tmp) / name).exists():
                raise AssertionError(f"{name} was not written.")

        band_dir = Path(tmp) / "band"
        band_args = parse_args([
            "--output", str(band_dir),
            "--n-estimators", "20",
            "--skip-xgboost",
            "--opening-min", "0",
            "--opening-max", "5000",
        ])
        run_pipeline(pd.DataFrame(synthetic), band_args, band_dir)
        band_predictions = pd.read_csv(band_dir / "test_predictions.csv")
        if band_predictions.empty:
            raise AssertionError("The 0 to 5,000 KSH filter dropped every test row.")
        if float(band_predictions["opening_balance"].min()) < 0:
            raise AssertionError("A credit balance remained after the 0 to 5,000 KSH filter.")
        if float(band_predictions["opening_balance"].max()) >= 5_000:
            raise AssertionError("A balance of 5,000 KSH or more remained after the filter.")
        if float(band_predictions["future_opening_balance"].max()) < 25_000:
            raise AssertionError("The filter also dropped customers who later left the 0 to 5,000 KSH range.")
    print("Self-test passed.")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return
    raw = load_billing(args.billing, args.max_rows, args.max_uids, args.seed, window_end=None)
    run_pipeline(raw, args, args.output)


if __name__ == "__main__":
    main()
