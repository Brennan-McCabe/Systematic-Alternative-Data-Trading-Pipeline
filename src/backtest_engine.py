"""Stateful non-overlapping out-of-sample backtest engine with true daily Sharpe,
baseline comparisons (Ridge & Buy-and-Hold), friction sweep, and tear-sheet plots.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BASE_ALLOCATION,
    CONFIDENCE_THRESHOLD,
    DATASET_PATH,
    EXIT_OFFSET_COL,
    FEATURE_COLS,
    FRICTION_BPS,
    FRICTION_SWEEP_BPS,
    MAX_ALLOCATION,
    OOS_MODEL_PATH,
    PURGE_BARS,
    SYMBOL,
    TARGET_COL,
    TEARSHEET_PATH,
    TRAIN_SPLIT,
    XGB_PARAMS,
)


def simulate_stateful_strategy(
    trade_dates: np.ndarray,
    preds: np.ndarray,
    realized_ev: np.ndarray,
    exit_offsets: np.ndarray,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    base_alloc: float = BASE_ALLOCATION,
    max_alloc: float = MAX_ALLOCATION,
    friction_bps: float = FRICTION_BPS,
) -> dict:
    """Bar-by-bar execution simulator with strict single-position concurrency.

    No overlapping leverage: once a trade triggers at bar i, new entries are locked
    out until the active position exits at bar (i + exit_offsets[i]). PnL is booked
    on the exit bar.
    """
    n = len(preds)
    equity = 1.0
    equity_curve = np.ones(n, dtype=np.float64)
    trades = []

    pending_exit_idx = -1
    pending_contrib = 0.0

    for i in range(n):
        # Book PnL when active trade closes
        if i == pending_exit_idx:
            equity *= (1.0 + pending_contrib)
            pending_exit_idx = -1
            pending_contrib = 0.0

        # Enter only if flat
        if pending_exit_idx == -1 and preds[i] >= confidence_threshold:
            alloc = min(max_alloc, base_alloc * (preds[i] / confidence_threshold))
            net_ret = float(realized_ev[i] - friction_bps)
            contrib = float(alloc * net_ret)
            exit_idx = min(n - 1, i + int(exit_offsets[i]))

            trades.append({
                "entry_idx": i,
                "exit_idx": exit_idx,
                "trade_date": trade_dates[i],
                "pred_ev": float(preds[i]),
                "alloc": float(alloc),
                "net_ret": net_ret,
                "contrib": contrib,
                "hold_bars": int(exit_offsets[i]),
            })

            if exit_idx == i:
                equity *= (1.0 + contrib)
            else:
                pending_exit_idx = exit_idx
                pending_contrib = contrib

        equity_curve[i] = equity

    # Flush any trade still open on the final bar
    if pending_exit_idx != -1:
        equity *= (1.0 + pending_contrib)
        equity_curve[-1] = equity

    # True daily mark-to-market return series across ALL OOS trading days
    daily_eq = (
        pd.DataFrame({"trade_date": trade_dates, "equity": equity_curve})
        .groupby("trade_date", sort=True)["equity"]
        .last()
    )
    daily_returns = daily_eq.pct_change().fillna(daily_eq.iloc[0] - 1.0).to_numpy()

    mean_d = float(np.mean(daily_returns))
    std_d = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.0
    sharpe = (mean_d / std_d) * np.sqrt(252.0) if std_d > 0 else 0.0

    rolling_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - rolling_max) / rolling_max
    max_dd = float(np.min(drawdowns))

    gross_wins = sum(t["contrib"] for t in trades if t["contrib"] > 0)
    gross_losses = abs(sum(t["contrib"] for t in trades if t["contrib"] < 0))
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")

    return {
        "n_trades": len(trades),
        "n_days": len(daily_returns),
        "win_rate": float(np.mean([t["net_ret"] > 0 for t in trades])) if trades else 0.0,
        "avg_alloc": float(np.mean([t["alloc"] for t in trades])) if trades else 0.0,
        "avg_hold_bars": float(np.mean([t["hold_bars"] for t in trades])) if trades else 0.0,
        "net_return": float(equity - 1.0),
        "max_drawdown": max_dd,
        "annualized_sharpe": float(sharpe),
        "profit_factor": float(profit_factor),
        "equity_curve": equity_curve,
        "drawdowns": drawdowns,
        "trades": trades,
    }


def save_tearsheet_plot(
    timestamps: np.ndarray,
    xgb_res: dict,
    ridge_res: dict,
    bh_curve: np.ndarray,
    feature_importances: np.ndarray,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [2.2, 1.0, 1.4]})
    x_idx = np.arange(len(timestamps))

    # 1. Equity Curves
    axes[0].plot(x_idx, xgb_res["equity_curve"], label="XGBoost (Stateful OOS)", lw=2.0)
    axes[0].plot(x_idx, ridge_res["equity_curve"], label="Ridge Baseline (Stateful OOS)", lw=1.4, ls="--")
    axes[0].plot(x_idx, bh_curve, label=f"{SYMBOL} Buy & Hold", lw=1.2, alpha=0.7)
    axes[0].set_title(
        f"{SYMBOL} Out-of-Sample Equity Curve ({FRICTION_BPS*10000:.0f} bps RT Friction | Max Alloc {MAX_ALLOCATION*100:.0f}%)"
    )
    axes[0].set_ylabel("Growth of $1")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)

    # 2. Drawdown
    axes[1].fill_between(x_idx, xgb_res["drawdowns"] * 100.0, 0, color="crimson", alpha=0.35)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("OOS 1-Minute Bars")
    axes[1].grid(alpha=0.3)

    # 3. Feature Importances
    order = np.argsort(feature_importances)
    axes[2].barh([FEATURE_COLS[i] for i in order], feature_importances[order], color="steelblue")
    axes[2].set_title("XGBoost Feature Importances (Dev Split)")
    axes[2].set_xlabel("Importance")
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(TEARSHEET_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved OOS tear-sheet figure -> {TEARSHEET_PATH}")


def run_out_of_sample_backtest() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset missing at {DATASET_PATH}. Run options_pipeline.py first.")

    df = pl.read_parquet(DATASET_PATH).sort("timestamp_1m")
    split_idx = int(len(df) * TRAIN_SPLIT)
    train_end_purged = max(1, split_idx - PURGE_BARS)

    train_df = df.slice(0, train_end_purged)
    test_df = df.slice(split_idx)

    X_train = train_df.select(FEATURE_COLS).to_numpy()
    y_train = train_df.select(TARGET_COL).to_numpy().ravel()
    X_test = test_df.select(FEATURE_COLS).to_numpy()

    # Load frozen OOS model if available, otherwise train strictly on purged dev split
    xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
    if OOS_MODEL_PATH.exists():
        xgb_model.load_model(OOS_MODEL_PATH)
    else:
        xgb_model.fit(X_train, y_train, verbose=False)

    ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge_model.fit(X_train, y_train)

    xgb_preds = xgb_model.predict(X_test)
    ridge_preds = ridge_model.predict(X_test)

    trade_dates = test_df["trade_date"].to_numpy()
    realized_ev = test_df[TARGET_COL].to_numpy()
    exit_offsets = test_df[EXIT_OFFSET_COL].to_numpy()
    closes = test_df["close"].to_numpy()
    bh_curve = closes / closes[0]
    bh_return = float(bh_curve[-1] - 1.0)

    xgb_res = simulate_stateful_strategy(trade_dates, xgb_preds, realized_ev, exit_offsets, friction_bps=FRICTION_BPS)
    ridge_res = simulate_stateful_strategy(trade_dates, ridge_preds, realized_ev, exit_offsets, friction_bps=FRICTION_BPS)

    print("\n" + "=" * 54)
    print("STATEFUL OUT-OF-SAMPLE TEAR SHEET".center(54))
    print("=" * 54)
    print(f"OOS Horizon:          {xgb_res['n_days']} trading days ({len(test_df):,} bars)")
    print(f"Round-Trip Friction:  {FRICTION_BPS * 10000:.1f} bps | Alloc Cap: {MAX_ALLOCATION * 100:.0f}%")
    print("-" * 54)
    print(f"{'Metric':<24s} {'XGBoost':>12s} {'Ridge':>12s}")
    print("-" * 54)
    print(f"{'Trades Executed':<24s} {xgb_res['n_trades']:>12d} {ridge_res['n_trades']:>12d}")
    print(f"{'Win Rate (Net)':<24s} {xgb_res['win_rate']*100:>11.2f}% {ridge_res['win_rate']*100:>11.2f}%")
    print(f"{'Avg Capital Risked':<24s} {xgb_res['avg_alloc']*100:>11.2f}% {ridge_res['avg_alloc']*100:>11.2f}%")
    print(f"{'Avg Hold (Minutes)':<24s} {xgb_res['avg_hold_bars']:>12.2f} {ridge_res['avg_hold_bars']:>12.2f}")
    print(f"{'Net Return':<24s} {xgb_res['net_return']*100:>11.3f}% {ridge_res['net_return']*100:>11.3f}%")
    print(f"{'Max Drawdown':<24s} {xgb_res['max_drawdown']*100:>11.3f}% {ridge_res['max_drawdown']*100:>11.3f}%")
    print(f"{'Daily Ann. Sharpe':<24s} {xgb_res['annualized_sharpe']:>12.2f} {ridge_res['annualized_sharpe']:>12.2f}")
    print(f"{'Profit Factor':<24s} {xgb_res['profit_factor']:>12.2f} {ridge_res['profit_factor']:>12.2f}")
    print("-" * 54)
    print(f"{'Buy & Hold Return':<24s} {bh_return*100:>11.3f}%")
    print("=" * 54)

    print("\n--- Friction Sensitivity Sweep (XGBoost Stateful OOS) ---")
    for bps in FRICTION_SWEEP_BPS:
        r = simulate_stateful_strategy(trade_dates, xgb_preds, realized_ev, exit_offsets, friction_bps=bps)
        print(
            f"  {bps*10000:4.1f} bps | Net Ret: {r['net_return']*100:+7.3f}% | "
            f"Win Rate: {r['win_rate']*100:5.2f}% | Daily Sharpe: {r['annualized_sharpe']:+6.2f}"
        )

    save_tearsheet_plot(
        timestamps=test_df["timestamp_1m"].to_numpy(),
        xgb_res=xgb_res,
        ridge_res=ridge_res,
        bh_curve=bh_curve,
        feature_importances=xgb_model.feature_importances_,
    )


if __name__ == "__main__":
    run_out_of_sample_backtest()
