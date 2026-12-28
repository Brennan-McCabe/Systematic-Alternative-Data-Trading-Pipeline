"""Stateful non-overlapping OOS backtest comparing XGBoost, Ridge, and Intraday RTH Buy & Hold."""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATASET_PATH,
    EXIT_OFFSET_COL,
    FEATURE_COLS,
    HORIZON_MINUTES,
    KELLY_FRACTION,
    MARKET_TZ,
    MAX_ALLOCATION,
    MIN_EDGE_BUFFER,
    OOS_MODEL_PATH,
    PURGE_BARS,
    ROUND_TRIP_FRICTION,
    SYMBOL,
    TARGET_COL,
    TEARSHEET_PATH,
    TRAIN_SPLIT,
)


def simulate_stateful_strategy(
    preds: np.ndarray,
    realized_ev: np.ndarray,
    exit_offsets: np.ndarray,
    realized_vol_15m: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run a single-position non-overlapping backtest with friction and capped sizing."""
    n = len(preds)
    equity = np.ones(n, dtype=np.float64)
    bar_returns = np.zeros(n, dtype=np.float64)
    trade_pnls = []

    next_free_idx = 0
    entry_threshold = ROUND_TRIP_FRICTION + MIN_EDGE_BUFFER

    for i in range(n):
        if i > 0:
            equity[i] = equity[i - 1]

        if i < next_free_idx:
            continue

        pred = preds[i]
        if pred > entry_threshold:
            net_pred_edge = pred - ROUND_TRIP_FRICTION
            # Scale allocation by quarter-Kelly using 15-min horizon variance, capped at MAX_ALLOCATION
            horizon_var = max((realized_vol_15m[i] ** 2) * HORIZON_MINUTES, 1e-6)
            raw_alloc = KELLY_FRACTION * (net_pred_edge / horizon_var)
            alloc = float(np.clip(raw_alloc, 0.0, MAX_ALLOCATION))

            net_trade_ret = realized_ev[i] - ROUND_TRIP_FRICTION
            port_ret = alloc * net_trade_ret
            trade_pnls.append(net_trade_ret)

            exit_step = max(int(exit_offsets[i]), 1)
            settle_idx = min(i + exit_step, n - 1)
            bar_returns[settle_idx] += port_ret
            next_free_idx = i + exit_step

        # Apply any trade settling on bar i
        if bar_returns[i] != 0.0:
            equity[i] *= 1.0 + bar_returns[i]

    running_max = np.maximum.accumulate(equity)
    drawdown = (equity / running_max) - 1.0
    total_return = equity[-1] - 1.0
    max_dd = float(drawdown.min())

    # Annualized Sharpe over 1-minute RTH bars (~252 * 390 = 98,280 bars/yr)
    ret_std = float(np.std(bar_returns, ddof=1)) if n > 1 else 0.0
    sharpe = (
        (float(np.mean(bar_returns)) / ret_std) * np.sqrt(252.0 * 390.0)
        if ret_std > 0.0
        else 0.0
    )

    metrics = {
        "trades": len(trade_pnls),
        "win_rate": float(np.mean([p > 0 for p in trade_pnls])) if trade_pnls else 0.0,
        "avg_trade_bps": float(np.mean(trade_pnls) * 1e4) if trade_pnls else 0.0,
        "total_return_pct": total_return * 100.0,
        "max_dd_pct": max_dd * 100.0,
        "sharpe": sharpe,
    }
    return equity, metrics


def compute_intraday_buy_and_hold(
    closes: np.ndarray, trade_dates: np.ndarray
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute RTH-only MSFT equity curve by zeroing out overnight session gaps."""
    n = len(closes)
    bh_ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        raw_ret = (closes[1:] / closes[:-1]) - 1.0
        same_day = trade_dates[1:] == trade_dates[:-1]
        bh_ret[1:] = np.where(same_day, raw_ret, 0.0)

    equity = np.cumprod(1.0 + bh_ret)
    running_max = np.maximum.accumulate(equity)
    drawdown = (equity / running_max) - 1.0
    ret_std = float(np.std(bh_ret, ddof=1)) if n > 1 else 0.0
    sharpe = (
        (float(np.mean(bh_ret)) / ret_std) * np.sqrt(252.0 * 390.0)
        if ret_std > 0.0
        else 0.0
    )

    metrics = {
        "total_return_pct": (equity[-1] - 1.0) * 100.0,
        "max_dd_pct": float(drawdown.min()) * 100.0,
        "sharpe": sharpe,
    }
    return equity, metrics


def extract_total_gain_importances(model: xgb.XGBRegressor) -> Tuple[np.ndarray, np.ndarray]:
    """Return feature names and normalized total_gain importances sorted ascending for barh."""
    raw_scores = model.get_booster().get_score(importance_type="total_gain")
    gains = np.array(
        [raw_scores.get(f"f{i}", raw_scores.get(col, 0.0)) for i, col in enumerate(FEATURE_COLS)],
        dtype=np.float64,
    )
    total = gains.sum()
    norm_gains = gains / total if total > 0.0 else gains
    order = np.argsort(norm_gains)
    return np.array(FEATURE_COLS)[order], norm_gains[order]


def main() -> None:
    df = pl.read_parquet(DATASET_PATH).sort("timestamp_1m")
    if "trade_date" not in df.columns:
        df = df.with_columns(
            pl.col("timestamp_1m").dt.convert_time_zone(MARKET_TZ).dt.date().alias("trade_date")
        )

    split_idx = int(len(df) * TRAIN_SPLIT)
    dev_df = df.slice(0, max(split_idx - PURGE_BARS, 1))
    oos_df = df.slice(split_idx)

    X_dev = dev_df.select(FEATURE_COLS).to_numpy()
    y_dev = dev_df[TARGET_COL].to_numpy()
    X_oos = oos_df.select(FEATURE_COLS).to_numpy()
    y_oos = oos_df[TARGET_COL].to_numpy()

    # Load leak-free OOS XGBoost model
    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(OOS_MODEL_PATH)
    xgb_preds = xgb_model.predict(X_oos)

    # Fit Ridge baseline on purged Dev split only
    ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    ridge_model.fit(X_dev, y_dev)
    ridge_preds = ridge_model.predict(X_oos)

    exit_offsets = oos_df[EXIT_OFFSET_COL].to_numpy()
    vol_15m = oos_df["eq_realized_vol_15m"].to_numpy()
    closes = oos_df["close"].to_numpy()
    trade_dates = oos_df["trade_date"].to_numpy()

    xgb_eq, xgb_metrics = simulate_stateful_strategy(xgb_preds, y_oos, exit_offsets, vol_15m)
    ridge_eq, ridge_metrics = simulate_stateful_strategy(ridge_preds, y_oos, exit_offsets, vol_15m)
    bh_eq, bh_metrics = compute_intraday_buy_and_hold(closes, trade_dates)

    # Console summary
    print("\n=== OUT-OF-SAMPLE BACKTEST SUMMARY (RTH ONLY) ===")
    print(f"OOS Bars: {len(oos_df):,} | Friction: {ROUND_TRIP_FRICTION * 1e4:.1f} bps RT | Max Alloc: {MAX_ALLOCATION * 100:.0f}%")
    print(
        f"XGBoost  | Trades: {xgb_metrics['trades']:4d} | Win Rate: {xgb_metrics['win_rate']*100:5.1f}% | "
        f"Avg Trade: {xgb_metrics['avg_trade_bps']:+6.2f} bps | Ret: {xgb_metrics['total_return_pct']:+6.3f}% | "
        f"MaxDD: {xgb_metrics['max_dd_pct']:6.3f}% | Sharpe: {xgb_metrics['sharpe']:+5.2f}"
    )
    print(
        f"Ridge    | Trades: {ridge_metrics['trades']:4d} | Win Rate: {ridge_metrics['win_rate']*100:5.1f}% | "
        f"Avg Trade: {ridge_metrics['avg_trade_bps']:+6.2f} bps | Ret: {ridge_metrics['total_return_pct']:+6.3f}% | "
        f"MaxDD: {ridge_metrics['max_dd_pct']:6.3f}% | Sharpe: {ridge_metrics['sharpe']:+5.2f}"
    )
    print(
        f"RTH B&H  | Ret: {bh_metrics['total_return_pct']:+6.3f}% | "
        f"MaxDD: {bh_metrics['max_dd_pct']:6.3f}% | Sharpe: {bh_metrics['sharpe']:+5.2f}"
    )

    # Plot tear sheet
    xgb_dd_pct = ((xgb_eq / np.maximum.accumulate(xgb_eq)) - 1.0) * 100.0
    feat_names, feat_gains = extract_total_gain_importances(xgb_model)

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [2.2, 1.0, 1.4]}
    )

    # Panel 1: Equity curves
    axes[0].plot(xgb_eq, label="XGBoost (Stateful OOS)", linewidth=2.0)
    axes[0].plot(ridge_eq, label="Ridge Baseline (Stateful OOS)", linestyle="--", linewidth=1.6)
    axes[0].plot(bh_eq, label=f"{SYMBOL} Intraday Buy & Hold (RTH Only)", alpha=0.75, linewidth=1.2)
    axes[0].set_title(
        f"{SYMBOL} Out-of-Sample Equity Curve ({ROUND_TRIP_FRICTION * 1e4:.0f} bps RT Friction | "
        f"Max Alloc {MAX_ALLOCATION * 100:.0f}%)"
    )
    axes[0].set_ylabel("Growth of $1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Panel 2: Strategy drawdown
    axes[1].fill_between(range(len(xgb_dd_pct)), xgb_dd_pct, 0.0, color="crimson", alpha=0.35)
    axes[1].plot(xgb_dd_pct, color="crimson", linewidth=0.9)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("OOS 1-Minute Bars")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Total Gain feature importances
    axes[2].barh(feat_names, feat_gains, color="steelblue")
    axes[2].set_title("XGBoost Feature Importances — Normalized Total Gain (Dev Split)")
    axes[2].set_xlabel("Share of Total Loss Reduction")
    axes[2].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(TEARSHEET_PATH, dpi=150)
    plt.close(fig)
    print(f"\nSaved tear sheet -> {TEARSHEET_PATH}")


if __name__ == "__main__":
    main()
