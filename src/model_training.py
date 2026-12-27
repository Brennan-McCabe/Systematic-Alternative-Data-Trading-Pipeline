"""Purged walk-forward cross-validation comparing XGBoost against Ridge and
zero-prediction baselines, saving leak-free OOS and full live model artifacts.
"""

from typing import List, Tuple

import numpy as np
import polars as pl
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CV_SPLITS,
    DATASET_PATH,
    FEATURE_COLS,
    LIVE_MODEL_PATH,
    OOS_MODEL_PATH,
    PURGE_BARS,
    TARGET_COL,
    TRAIN_SPLIT,
    XGB_PARAMS,
)


def purged_walk_forward_splits(
    n_samples: int, n_splits: int = CV_SPLITS, purge_bars: int = PURGE_BARS
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits with a purge gap preventing forward-horizon leakage."""
    fold_size = n_samples // (n_splits + 1)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_splits + 1):
        test_start = k * fold_size
        test_end = (k + 1) * fold_size if k < n_splits else n_samples
        train_end = max(0, test_start - purge_bars)
        if train_end == 0 or test_start >= test_end:
            continue
        splits.append((np.arange(0, train_end), np.arange(test_start, test_end)))
    return splits


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    ic = spearmanr(y_true, y_pred).statistic
    hit_rate = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "ic": 0.0 if np.isnan(ic) else float(ic),
        "hit_rate": hit_rate,
    }


def train_and_validate() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset missing at {DATASET_PATH}. Run options_pipeline.py first.")

    df = pl.read_parquet(DATASET_PATH).sort("timestamp_1m")
    X_all = df.select(FEATURE_COLS).to_numpy()
    y_all = df.select(TARGET_COL).to_numpy().ravel()

    # Reserve the final (1 - TRAIN_SPLIT) strictly for untouched OOS backtesting
    split_idx = int(len(df) * TRAIN_SPLIT)
    train_end_purged = max(1, split_idx - PURGE_BARS)
    X_dev, y_dev = X_all[:train_end_purged], y_all[:train_end_purged]

    print(
        f"Loaded {len(df):,} bars | Dev split: {len(X_dev):,} | "
        f"Purge gap: {PURGE_BARS} | Holdout OOS: {len(df) - split_idx:,}\n"
    )
    print(f"--- Purged {CV_SPLITS}-Fold Walk-Forward CV (Dev Split Only) ---")

    splits = purged_walk_forward_splits(len(X_dev), n_splits=CV_SPLITS, purge_bars=PURGE_BARS)
    xgb_metrics, ridge_metrics, zero_metrics = [], [], []

    for fold_num, (tr_idx, te_idx) in enumerate(splits, start=1):
        X_tr, y_tr = X_dev[tr_idx], y_dev[tr_idx]
        X_te, y_te = X_dev[te_idx], y_dev[te_idx]

        # 1. XGBoost Regressor
        xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
        xgb_model.fit(X_tr, y_tr, verbose=False)
        m_xgb = evaluate_predictions(y_te, xgb_model.predict(X_te))
        xgb_metrics.append(m_xgb)

        # 2. Regularized Linear Baseline (Ridge)
        ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge_model.fit(X_tr, y_tr)
        m_ridge = evaluate_predictions(y_te, ridge_model.predict(X_te))
        ridge_metrics.append(m_ridge)

        # 3. Zero-Return Baseline
        m_zero = evaluate_predictions(y_te, np.zeros_like(y_te))
        zero_metrics.append(m_zero)

        print(
            f"Fold {fold_num} | "
            f"XGB MAE: {m_xgb['mae']*100:.3f}% (IC: {m_xgb['ic']:+.3f}) | "
            f"Ridge MAE: {m_ridge['mae']*100:.3f}% (IC: {m_ridge['ic']:+.3f}) | "
            f"Zero MAE: {m_zero['mae']*100:.3f}%"
        )

    def _avg(lst: List[dict], key: str) -> float:
        return float(np.mean([m[key] for m in lst]))

    print("\n================ CV SUMMARY ================")
    print(f"XGBoost | MAE: {_avg(xgb_metrics,'mae')*100:.4f}% | RMSE: {_avg(xgb_metrics,'rmse')*100:.4f}% | Mean IC: {_avg(xgb_metrics,'ic'):+.4f}")
    print(f"Ridge   | MAE: {_avg(ridge_metrics,'mae')*100:.4f}% | RMSE: {_avg(ridge_metrics,'rmse')*100:.4f}% | Mean IC: {_avg(ridge_metrics,'ic'):+.4f}")
    print(f"Zero    | MAE: {_avg(zero_metrics,'mae')*100:.4f}% | RMSE: {_avg(zero_metrics,'rmse')*100:.4f}%")
    print("============================================\n")

    # Save frozen OOS model trained strictly on dev split (used by backtest & replay)
    oos_model = xgb.XGBRegressor(**XGB_PARAMS)
    oos_model.fit(X_dev, y_dev, verbose=False)
    oos_model.save_model(OOS_MODEL_PATH)
    print(f"Saved leak-free OOS model  -> {OOS_MODEL_PATH}")

    # Feature importance ranking
    importances = sorted(
        zip(FEATURE_COLS, oos_model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("\nTop Feature Importances (Gain/Weight):")
    for feat, imp in importances:
        print(f"  {feat:<24s}: {imp:.4f}")

    # Save full-sample model strictly for future forward live deployment
    live_model = xgb.XGBRegressor(**XGB_PARAMS)
    live_model.fit(X_all, y_all, verbose=False)
    live_model.save_model(LIVE_MODEL_PATH)
    print(f"\nSaved full live model      -> {LIVE_MODEL_PATH}")


if __name__ == "__main__":
    train_and_validate()
