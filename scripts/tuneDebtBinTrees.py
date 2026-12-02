"""Choose LightGBM and XGBoost settings for the debt-bin model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import predictDelinquency as pdq


# Eight LightGBM and eight XGBoost candidates. Test months are never scored.
LIGHTGBM_GRID = [
    {"learning_rate": learning_rate, "num_leaves": num_leaves, "min_child_samples": min_child}
    for learning_rate in (0.05, 0.1)
    for num_leaves in (31, 63)
    for min_child in (20, 50)
]

XGBOOST_GRID = [
    {"learning_rate": learning_rate, "max_depth": depth, "min_child_weight": min_child}
    for learning_rate in (0.05, 0.1)
    for depth in (4, 6)
    for min_child in (1, 20)
]


# Rebuild features and keep only the training and validation months.
def prepare(args):
    raw = pdq.load_billing(args.billing, args.max_rows, args.max_uids, args.seed, window_end=None)
    monthly = pdq.finalize_monthly(raw, last_month_idx=None)
    last_month = int(monthly["month_idx"].max())
    print(f"Billing months through {pdq.month_label(last_month)}")
    monthly = pdq.add_payment_columns(monthly)
    monthly = pdq.add_history_features(monthly)
    labels = pdq.build_labels(monthly, args.horizon, 0.0)
    monthly = monthly.merge(labels, on=["uid", "month_idx"], how="inner")
    split = pdq.resolve_split(args.horizon, args.val_months, args.test_months, args.min_history, last_month)
    pdq.describe_split(split)
    monthly["split"] = pdq.assign_split(monthly["month_idx"].to_numpy(), split)
    model_df = monthly[
        monthly["split"].isin(["train", "val"])
        & (monthly["months_seen"] >= args.min_history)
    ].copy()
    train = model_df[model_df["split"] == "train"]
    val = model_df[model_df["split"] == "val"]
    if train.empty or val.empty:
        raise RuntimeError("Training or validation rows are missing.")
    print(f"Training rows: {len(train):,}. Validation rows: {len(val):,}. Test rows are not used.")
    return train, val, split


# Exact accuracy and bin error use every validation row. Log loss uses bins seen in training.
def validation_scores(y_true, y_pred, y_encoded, probabilities, known) -> dict:
    stats = pdq.score_bins(y_true, y_pred)
    loss = float("nan")
    if bool(known.any()):
        labels = np.arange(probabilities.shape[1])
        loss = float(log_loss(y_encoded[known], probabilities[known], labels=labels))
    return {
        "val_accuracy": stats["accuracy"],
        "val_adjacent_accuracy": stats["adjacent_accuracy"],
        "val_mae_bins": stats["mae_bins"],
        "val_log_loss": loss,
        "val_rows": stats["n"],
    }


# Fit one LightGBM candidate and stop after 40 rounds without a better validation loss.
def fit_lightgbm(x_train, y_train, x_val, y_val, setting, args):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        objective="multiclass",
        n_estimators=args.n_estimators,
        learning_rate=setting["learning_rate"],
        num_leaves=setting["num_leaves"],
        min_child_samples=setting["min_child_samples"],
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(40, first_metric_only=True), lgb.log_evaluation(0)],
    )
    return model, int(model.best_iteration_ or args.n_estimators)


# Fit one XGBoost candidate with balanced sample weights and the same stopping rule.
def fit_xgboost(x_train, y_train, x_val, y_val, setting, args, class_weights):
    import xgboost as xgb

    model = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        learning_rate=setting["learning_rate"],
        max_depth=setting["max_depth"],
        min_child_weight=setting["min_child_weight"],
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(class_weights),
        eval_metric="mlogloss",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(
        x_train,
        y_train,
        sample_weight=class_weights[y_train],
        eval_set=[(x_val, y_val)],
        verbose=False,
    )
    return model, int(getattr(model, "best_iteration", args.n_estimators) or args.n_estimators)


# Winner: highest validation accuracy, then lower bin error, then lower log loss.
def mark_winners(results: pd.DataFrame) -> pd.DataFrame:
    results = results.copy()
    results["chosen"] = False
    for model, part in results.groupby("model"):
        order = part.sort_values(
            ["val_accuracy", "val_mae_bins", "val_log_loss"],
            ascending=[False, True, True],
        )
        results.loc[order.index[0], "chosen"] = True
        del model
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--billing", type=Path, default=pdq.DEFAULT_BILLING)
    parser.add_argument("--output", type=Path, default=Path("output/debtBin_tuning"))
    parser.add_argument("--horizon", type=int, default=pdq.HORIZON)
    parser.add_argument("--min-history", type=int, default=pdq.MIN_HISTORY)
    parser.add_argument("--val-months", type=int, default=3)
    parser.add_argument("--test-months", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-uids", type=int, default=None)
    parser.add_argument("--skip-xgboost", action="store_true")
    args = parser.parse_args()

    # Fit on training months. Early stopping and ranking both use the validation months.
    train, val, split = prepare(args)
    features = pdq.model_features(False, False)
    x_train = pdq.lightgbm_matrix(train, [], False, features)
    x_val = pdq.lightgbm_matrix(val, [], False, features)
    y_train = train["y"].to_numpy(dtype=np.int64)
    y_val = val["y"].to_numpy(dtype=np.int64)
    classes, class_map = pdq.encode_known_classes(y_train)
    y_train_enc = pdq.apply_class_map(y_train, class_map)
    y_val_enc = pdq.apply_class_map(y_val, class_map)
    # Early stopping drops validation rows whose bin never appears in training.
    known = y_val_enc >= 0
    if not bool(known.any()):
        raise RuntimeError("Validation does not contain a debt bin seen in training.")
    x_val_fit = x_val.iloc[np.flatnonzero(known)].copy()
    y_val_fit = y_val_enc[known]
    class_counts = np.bincount(y_train_enc)
    class_weights = len(y_train_enc) / (len(classes) * np.maximum(class_counts, 1))

    rows = []
    searches = [("lightgbm", LIGHTGBM_GRID)]
    if not args.skip_xgboost:
        searches.append(("xgboost", XGBOOST_GRID))
    for model_name, grid in searches:
        print(f"\n{model_name}: {len(grid)} settings")
        for index, setting in enumerate(grid, start=1):
            label = ", ".join(f"{key}={value}" for key, value in setting.items())
            print(f"  {index}/{len(grid)}  {label}")
            started = time.perf_counter()
            if model_name == "lightgbm":
                model, iteration = fit_lightgbm(x_train, y_train_enc, x_val_fit, y_val_fit, setting, args)
            else:
                model, iteration = fit_xgboost(
                    x_train, y_train_enc, x_val_fit, y_val_fit, setting, args, class_weights,
                )
            encoded = np.rint(model.predict(x_val)).astype(np.int64)
            predicted = classes[encoded]
            probabilities = model.predict_proba(x_val)
            scores = validation_scores(y_val, predicted, y_val_enc, probabilities, known)
            elapsed = time.perf_counter() - started
            print(
                f"    exact {scores['val_accuracy']:.1%}, "
                f"MAE bins {scores['val_mae_bins']:.2f}, "
                f"log loss {scores['val_log_loss']:.4f}, "
                f"stopped at {iteration}"
            )
            rows.append({
                "model": model_name,
                **setting,
                "best_iteration": iteration,
                "seconds": elapsed,
                **scores,
            })

    # The winner is recorded here. predictDelinquency.py keeps its own fixed settings.
    results = mark_winners(pd.DataFrame(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "tuning_results.csv"
    results.to_csv(path, index=False)
    print("\nChosen on the validation months")
    setting_names = (
        "learning_rate", "num_leaves", "min_child_samples",
        "max_depth", "min_child_weight", "best_iteration",
    )
    for row in results[results["chosen"]].itertuples(index=False):
        details = {
            key: getattr(row, key)
            for key in setting_names
            if hasattr(row, key) and pd.notna(getattr(row, key))
        }
        print(f"  {row.model}: exact {row.val_accuracy:.1%}, MAE bins {row.val_mae_bins:.2f}")
        print("   " + ", ".join(f"{key}={value}" for key, value in details.items()))
    print(f"Saved {path}")
    print(
        "Validation months "
        f"{pdq.month_label(split['val'][0])} through {pdq.month_label(split['val'][1])}. "
        "Refit the chosen settings before scoring the test months."
    )


if __name__ == "__main__":
    main()
