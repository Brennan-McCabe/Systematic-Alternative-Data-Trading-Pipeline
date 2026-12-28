"""Purged date-grouped walk-forward CV and dollar-neutral Long/Short OOS backtest
for the 5-stock mega-cap + QQQ beta-neutral microstructure panel.
"""

import argparse
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR

BASKET_DATASET_PATH = DATA_DIR / "basket_residual_data.parquet"

# 15 cross-sectional + QQQ-relative features (mixing end-of-bar L1 pressure & short-term reversal)
BASKET_FEATURES = [
    "cs_l1_count_imbalance",
    "cs_l1_depth_imbalance",
    "cs_microprice_div_bps",
    "cs_signed_flow_imb_last5s",
    "cs_signed_flow_imb_1m",
    "cs_signed_flow_imb_5m",
    "cs_ofi_norm_1m",
    "cs_ofi_norm_5m",
    "cs_resid_ret_1m",
    "cs_resid_ret_5m",
    "rel_sflow_last5s_vs_qqq",
    "rel_sflow_vs_qqq_1m",
    "rel_ofi_vs_qqq_1m",
    "spread_bps",
    "eq_realized_vol_15m",
]

BASKET_XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 300,  # ~171k dev rows -> strong regularization against noise splits
    "reg_lambda": 25.0,
    "reg_alpha": 0.0,
    "objective": "reg:pseudohubererror",
    "huber_slope": 0.003,     # 30 bps scale appropriate for beta-neutral residuals
    "random_state": 42,
    "n_jobs": -1,
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if np.std(y_pred) < 1e-12:
        ic = 0.0
    else:
        ic = float(spearmanr(y_true, y_pred).statistic)
    return mae, rmse, ic


def run_date_grouped_cv(
    dev_df: pl.DataFrame, target_col: str, n_splits: int = 5
) -> Dict[str, List[float]]:
    """Expanding-window walk-forward CV grouped strictly by trading date (zero timestamp leakage)."""
    unique_days = dev_df["trade_date"].unique().sort().to_list()
    fold_size = len(unique_days) // (n_splits + 1)

    xgb_ics, ridge_ics = [], []
    xgb_maes, ridge_maes, zero_maes = [], [], []

    print(
        f"\n--- Date-Grouped {n_splits}-Fold Walk-Forward CV "
        f"(Dev Split: {len(unique_days)} days) ---"
    )
    for fold in range(1, n_splits + 1):
        train_end_day = unique_days[fold * fold_size - 1]
        val_start_day = unique_days[fold * fold_size]
        val_end_day = (
            unique_days[(fold + 1) * fold_size - 1]
            if fold < n_splits
            else unique_days[-1]
        )

        tr = dev_df.filter(pl.col("trade_date") <= train_end_day)
        va = dev_df.filter(
            (pl.col("trade_date") >= val_start_day) & (pl.col("trade_date") <= val_end_day)
        )

        X_tr = tr.select(BASKET_FEATURES).to_numpy()
        y_tr = tr[target_col].to_numpy()
        X_va = va.select(BASKET_FEATURES).to_numpy()
        y_va = va[target_col].to_numpy()

        xgb_m = xgb.XGBRegressor(**BASKET_XGB_PARAMS)
        xgb_m.fit(X_tr, y_tr)
        p_xgb = xgb_m.predict(X_va)

        ridge_m = make_pipeline(StandardScaler(), Ridge(alpha=500.0))
        ridge_m.fit(X_tr, y_tr)
        p_ridge = ridge_m.predict(X_va)

        x_mae, _, x_ic = compute_metrics(y_va, p_xgb)
        r_mae, _, r_ic = compute_metrics(y_va, p_ridge)
        z_mae = float(np.mean(np.abs(y_va)))

        xgb_ics.append(x_ic)
        ridge_ics.append(r_ic)
        xgb_maes.append(x_mae)
        ridge_maes.append(r_mae)
        zero_maes.append(z_mae)

        print(
            f"Fold {fold} ({val_start_day} -> {val_end_day}) | "
            f"XGB IC: {x_ic:+.4f} (MAE {x_mae*1e4:5.2f} bps) | "
            f"Ridge IC: {r_ic:+.4f} (MAE {r_mae*1e4:5.2f} bps) | "
            f"Zero MAE: {z_mae*1e4:5.2f} bps"
        )

    print("\n================ BASKET CV SUMMARY ================")
    print(
        f"XGBoost | Mean IC: {np.mean(xgb_ics):+.4f} "
        f"(pos {sum(v > 0 for v in xgb_ics)}/{n_splits}) | "
        f"Mean MAE: {np.mean(xgb_maes)*1e4:.2f} bps"
    )
    print(
        f"Ridge   | Mean IC: {np.mean(ridge_ics):+.4f} "
        f"(pos {sum(v > 0 for v in ridge_ics)}/{n_splits}) | "
        f"Mean MAE: {np.mean(ridge_maes)*1e4:.2f} bps"
    )
    print(f"Zero    | Mean MAE: {np.mean(zero_maes)*1e4:.2f} bps")
    print("===================================================")
    return {"xgb_ics": xgb_ics, "ridge_ics": ridge_ics}


def simulate_dollar_neutral_ls(
    oos_df: pl.DataFrame,
    pred_col: str,
    horizon: int,
    signal_threshold_bps: float,
    rt_cost_bps: float,
    use_realized_spread: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Non-overlapping dollar-neutral Long Top-1 / Short Bottom-1 backtest on actual midprice returns.

    Gross exposure = 1.0 (0.50 long top-ranked stock, 0.50 short bottom-ranked stock).
    Entry occurs only when predicted spread (top - bottom) >= signal_threshold_bps.
    """
    fwd_col = f"fwd_mid_{horizon}m"

    # Keep only complete 5-stock cross-sections
    counts = oos_df.group_by("timestamp_1m").len().filter(pl.col("len") == 5).select("timestamp_1m")
    clean = (
        oos_df.join(counts, on="timestamp_1m", how="inner")
        .sort(["timestamp_1m", pred_col])
    )

    # Extract bottom-1 (first) and top-1 (last) at every minute
    pairs = (
        clean.group_by("timestamp_1m", maintain_order=True)
        .agg(
            pl.col("trade_date").first().alias("trade_date"),
            pl.col("symbol").last().alias("long_sym"),
            pl.col("symbol").first().alias("short_sym"),
            pl.col(pred_col).last().alias("pred_long"),
            pl.col(pred_col).first().alias("pred_short"),
            pl.col(fwd_col).last().alias("ret_long"),
            pl.col(fwd_col).first().alias("ret_short"),
            pl.col("spread_bps").last().alias("spread_long_bps"),
            pl.col("spread_bps").first().alias("spread_short_bps"),
        )
        .sort("timestamp_1m")
    )

    dates = pairs["trade_date"].to_numpy()
    pred_spread_bps = (pairs["pred_long"].to_numpy() - pairs["pred_short"].to_numpy()) * 1e4
    gross_ls_ret = 0.5 * (pairs["ret_long"].to_numpy() - pairs["ret_short"].to_numpy())
    avg_spread_bps = 0.5 * (
        pairs["spread_long_bps"].to_numpy() + pairs["spread_short_bps"].to_numpy()
    )

    n = len(pairs)
    settled_bar_ret = np.zeros(n, dtype=np.float64)
    trade_rets = []
    daily_pnl: Dict[object, float] = {d: 0.0 for d in np.unique(dates)}

    next_free_idx = 0
    for i in range(n):
        if i < next_free_idx:
            continue
        if pred_spread_bps[i] >= signal_threshold_bps:
            # Crossing full spread on entry + exit costs 2 * half_spread = full spread per leg
            cost = (avg_spread_bps[i] if use_realized_spread else rt_cost_bps) * 1e-4
            net_ret = gross_ls_ret[i] - cost
            trade_rets.append(net_ret)
            daily_pnl[dates[i]] += net_ret

            settle_idx = min(i + horizon, n - 1)
            settled_bar_ret[settle_idx] += net_ret
            next_free_idx = i + horizon

    equity = np.cumprod(1.0 + settled_bar_ret)
    running_max = np.maximum.accumulate(equity)
    dd_pct = ((equity / running_max) - 1.0) * 100.0

    day_rets = np.array([daily_pnl[d] for d in sorted(daily_pnl.keys())], dtype=np.float64)
    day_std = float(np.std(day_rets, ddof=1)) if len(day_rets) > 1 else 0.0
    ann_sharpe = (float(np.mean(day_rets)) / day_std) * np.sqrt(252.0) if day_std > 0.0 else 0.0

    t_arr = np.array(trade_rets, dtype=np.float64)
    metrics = {
        "trades": len(trade_rets),
        "win_rate": float(np.mean(t_arr > 0)) * 100.0 if len(t_arr) else 0.0,
        "avg_bps": float(np.mean(t_arr) * 1e4) if len(t_arr) else 0.0,
        "total_ret_pct": (equity[-1] - 1.0) * 100.0,
        "max_dd_pct": float(dd_pct.min()),
        "daily_sharpe": ann_sharpe,
        "avg_spread_bps": float(np.mean(avg_spread_bps)),
    }
    return equity, dd_pct, metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & backtest QQQ-hedged cross-sectional basket."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        choices=[1, 5, 15],
        default=5,
        help="Target residual horizon in minutes (1, 5, or 15).",
    )
    parser.add_argument(
        "--top-pct",
        type=float,
        default=20.0,
        help="Trade only when predicted L/S spread is in the top X%% of Dev spreads (default: 20%%).",
    )
    args = parser.parse_args()

    target_col = f"resid_fwd_{args.horizon}m"
    df = pl.read_parquet(BASKET_DATASET_PATH).sort(["timestamp_1m", "symbol"])

    # Strict 80/20 split by trading date
    unique_days = df["trade_date"].unique().sort().to_list()
    split_day = unique_days[int(len(unique_days) * 0.80) - 1]
    dev_df = df.filter(pl.col("trade_date") <= split_day)
    oos_df = df.filter(pl.col("trade_date") > split_day)

    print(
        f"Loaded {len(df):,} symbol-bars | Target: {target_col} | "
        f"Dev: {dev_df['trade_date'].n_unique()}d ({len(dev_df):,} rows) | "
        f"OOS: {oos_df['trade_date'].n_unique()}d ({len(oos_df):,} rows)"
    )

    run_date_grouped_cv(dev_df, target_col=target_col, n_splits=5)

    # Fit leak-free OOS models strictly on Dev split
    X_dev = dev_df.select(BASKET_FEATURES).to_numpy()
    y_dev = dev_df[target_col].to_numpy()
    X_oos = oos_df.select(BASKET_FEATURES).to_numpy()
    y_oos = oos_df[target_col].to_numpy()

    xgb_model = xgb.XGBRegressor(**BASKET_XGB_PARAMS)
    xgb_model.fit(X_dev, y_dev)
    xgb_oos_preds = xgb_model.predict(X_oos)

    ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=500.0))
    ridge_model.fit(X_dev, y_dev)
    ridge_oos_preds = ridge_model.predict(X_oos)

    model_path = MODELS_DIR / f"basket_model_oos_{args.horizon}m.json"
    xgb_model.save_model(model_path)

    _, _, xgb_oos_ic = compute_metrics(y_oos, xgb_oos_preds)
    _, _, ridge_oos_ic = compute_metrics(y_oos, ridge_oos_preds)
    print(f"\n=== HOLDOUT OOS RANK IC ({oos_df['trade_date'].min()} -> {oos_df['trade_date'].max()}) ===")
    print(f"XGBoost OOS Pooled IC: {xgb_oos_ic:+.4f}")
    print(f"Ridge   OOS Pooled IC: {ridge_oos_ic:+.4f}")

    # Calibrate selective entry threshold strictly on Dev predicted spreads (zero OOS peeking)
    dev_with_preds = dev_df.with_columns(
        pl.Series("pred_xgb", xgb_model.predict(X_dev)),
        pl.Series("pred_ridge", ridge_model.predict(X_dev)),
    )
    dev_spread_xgb = (
        dev_with_preds.group_by("timestamp_1m")
        .agg((pl.col("pred_xgb").max() - pl.col("pred_xgb").min()).alias("sp"))["sp"]
        .to_numpy()
        * 1e4
    )
    dev_spread_ridge = (
        dev_with_preds.group_by("timestamp_1m")
        .agg((pl.col("pred_ridge").max() - pl.col("pred_ridge").min()).alias("sp"))["sp"]
        .to_numpy()
        * 1e4
    )
    q = 1.0 - (args.top_pct / 100.0)
    thresh_xgb_bps = float(np.quantile(dev_spread_xgb, q))
    thresh_ridge_bps = float(np.quantile(dev_spread_ridge, q))

    oos_eval = oos_df.with_columns(
        pl.Series("pred_xgb", xgb_oos_preds),
        pl.Series("pred_ridge", ridge_oos_preds),
    )

    print(
        f"\n=== DOLLAR-NEUTRAL L/S OOS BACKTEST (Top-1 Long / Bot-1 Short | "
        f"Horizon={args.horizon}m | Top {args.top_pct:.0f}% Conviction) ==="
    )
    print(
        f"Dev-calibrated entry hurdles -> XGB: {thresh_xgb_bps:.2f} bps | Ridge: {thresh_ridge_bps:.2f} bps"
    )
    print(
        f"{'Model':8s} | {'Friction':14s} | {'Trades':>6s} | {'Win%':>6s} | "
        f"{'Avg(bps)':>8s} | {'NetRet%':>8s} | {'MaxDD%':>7s} | {'Sharpe':>7s}"
    )
    print("-" * 84)

    curves = {}
    for model_name, pred_col, thresh in [
        ("XGBoost", "pred_xgb", thresh_xgb_bps),
        ("Ridge", "pred_ridge", thresh_ridge_bps),
    ]:
        for label, cost_bps, use_spread in [
            ("0.0 bps (Mid)", 0.0, False),
            ("0.5 bps RT", 0.5, False),
            ("1.0 bps RT", 1.0, False),
            ("Live Spread", 0.0, True),
            ("2.0 bps RT", 2.0, False),
        ]:
            eq, dd, m = simulate_dollar_neutral_ls(
                oos_eval,
                pred_col=pred_col,
                horizon=args.horizon,
                signal_threshold_bps=thresh,
                rt_cost_bps=cost_bps,
                use_realized_spread=use_spread,
            )
            if label in ("0.0 bps (Mid)", "Live Spread"):
                curves[(model_name, label)] = (eq, dd)
            print(
                f"{model_name:8s} | {label:14s} | {m['trades']:6d} | {m['win_rate']:5.1f}% | "
                f"{m['avg_bps']:+8.2f} | {m['total_ret_pct']:+7.3f}% | "
                f"{m['max_dd_pct']:6.3f}% | {m['daily_sharpe']:+7.2f}"
            )

    # Extract Normalized Total Gain feature importances
    raw_scores = xgb_model.get_booster().get_score(importance_type="total_gain")
    gains = np.array(
        [raw_scores.get(f"f{i}", raw_scores.get(col, 0.0)) for i, col in enumerate(BASKET_FEATURES)],
        dtype=np.float64,
    )
    norm_gains = gains / gains.sum() if gains.sum() > 0 else gains
    order = np.argsort(norm_gains)

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [2.2, 1.0, 1.6]}
    )
    axes[0].plot(
        curves[("XGBoost", "0.0 bps (Mid)")][0],
        label="XGBoost L/S (Midprice / Maker)",
        linewidth=2.0,
    )
    axes[0].plot(
        curves[("Ridge", "0.0 bps (Mid)")][0],
        label="Ridge L/S (Midprice / Maker)",
        linestyle="--",
        linewidth=1.6,
    )
    axes[0].plot(
        curves[("XGBoost", "Live Spread")][0],
        label="XGBoost L/S (Crossing Live Spread)",
        alpha=0.85,
        linewidth=1.4,
    )
    axes[0].plot(
        curves[("Ridge", "Live Spread")][0],
        label="Ridge L/S (Crossing Live Spread)",
        linestyle=":",
        linewidth=1.4,
    )
    axes[0].set_title(
        f"Mega-Cap Basket Dollar-Neutral L/S OOS Equity "
        f"({args.horizon}m Hold | Top {args.top_pct:.0f}% Spread Hurdle)"
    )
    axes[0].set_ylabel("Growth of $1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    dd_mid = curves[("XGBoost", "0.0 bps (Mid)")][1]
    axes[1].fill_between(range(len(dd_mid)), dd_mid, 0.0, color="crimson", alpha=0.35)
    axes[1].plot(dd_mid, color="crimson", linewidth=0.9)
    axes[1].set_ylabel("Mid DD (%)")
    axes[1].set_xlabel("OOS 1-Minute Bars")
    axes[1].grid(True, alpha=0.3)

    axes[2].barh(np.array(BASKET_FEATURES)[order], norm_gains[order], color="steelblue")
    axes[2].set_title(
        f"XGBoost Feature Importances — Normalized Total Gain ({args.horizon}m Residual Target)"
    )
    axes[2].set_xlabel("Share of Total Loss Reduction")
    axes[2].grid(True, axis="x", alpha=0.3)

    out_fig = OUTPUTS_DIR / f"basket_oos_tearsheet_{args.horizon}m.png"
    plt.tight_layout()
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"\nSaved model -> {model_path}")
    print(f"Saved tear sheet -> {out_fig}")


if __name__ == "__main__":
    main()
