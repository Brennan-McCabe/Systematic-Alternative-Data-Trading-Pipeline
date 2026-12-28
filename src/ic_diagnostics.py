"""Zero-cost horizon & regime IC diagnostic on cached 1-minute TBBO bars (Dev split only)."""

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from src.config import BARS_1M_DIR, FEATURE_COLS, ROLLING_WINDOW

HORIZONS = [1, 3, 5, 10, 15, 30]


def main() -> None:
    bar_files = sorted(BARS_1M_DIR.glob("*.parquet"))
    if not bar_files:
        raise FileNotFoundError(f"No cached 1m bar files found in {BARS_1M_DIR}")

    bars = (
        pl.concat([pl.read_parquet(p) for p in bar_files])
        .unique(subset=["timestamp_1m"])
        .sort("timestamp_1m")
    )

    eps = 1e-8
    df = (
        bars.with_columns(
            ((pl.col("minute_of_day") - 570) / 390.0).alias("mins_since_open_norm"),
            (pl.col("signed_dollar_flow") / (pl.col("dollar_vol") + eps)).alias(
                "signed_flow_imb_1m"
            ),
            (
                pl.col("signed_dollar_flow").rolling_sum(5).over("trade_date")
                / (pl.col("dollar_vol").rolling_sum(5).over("trade_date") + eps)
            ).alias("signed_flow_imb_5m"),
            (
                (
                    pl.col("signed_dollar_flow")
                    - pl.col("signed_dollar_flow")
                    .rolling_mean(ROLLING_WINDOW)
                    .over("trade_date")
                )
                / (
                    pl.col("signed_dollar_flow")
                    .rolling_std(ROLLING_WINDOW)
                    .over("trade_date")
                    + eps
                )
            ).alias("signed_flow_shock"),
            (
                pl.col("bar_ofi")
                / (pl.col("avg_l1_depth") * pl.col("trade_count").sqrt() + eps)
            ).alias("ofi_norm_1m"),
            (
                (
                    pl.col("bar_ofi")
                    - pl.col("bar_ofi").rolling_mean(ROLLING_WINDOW).over("trade_date")
                )
                / (
                    pl.col("bar_ofi").rolling_std(ROLLING_WINDOW).over("trade_date")
                    + eps
                )
            ).alias("ofi_shock"),
            (
                pl.col("inside_spread_dollar_vol") / (pl.col("dollar_vol") + eps)
            ).alias("inside_spread_vol_share"),
            (
                (
                    pl.col("dollar_vol")
                    - pl.col("dollar_vol")
                    .rolling_mean(ROLLING_WINDOW)
                    .over("trade_date")
                )
                / (
                    pl.col("dollar_vol")
                    .rolling_std(ROLLING_WINDOW)
                    .over("trade_date")
                    + eps
                )
            ).alias("dollar_vol_shock"),
            (pl.col("close") / pl.col("close").shift(1).over("trade_date") - 1.0).alias(
                "eq_ret_1m"
            ),
            (pl.col("close") / pl.col("close").shift(5).over("trade_date") - 1.0).alias(
                "eq_ret_5m"
            ),
            (
                pl.col("dollar_vol").cum_sum().over("trade_date")
                / (pl.col("volume").cum_sum().over("trade_date") + eps)
            ).alias("intraday_vwap"),
        )
        .with_columns(
            pl.col("ofi_norm_1m")
            .rolling_mean(5)
            .over("trade_date")
            .alias("ofi_norm_5m"),
            pl.col("eq_ret_1m")
            .rolling_std(15)
            .over("trade_date")
            .alias("eq_realized_vol_15m"),
            (
                (pl.col("close") - pl.col("intraday_vwap"))
                / (pl.col("intraday_vwap") + eps)
            ).alias("eq_dist_vwap"),
            *[
                (pl.col("close").shift(-h).over("trade_date") / pl.col("close") - 1.0).alias(
                    f"fwd_{h}m"
                )
                for h in HORIZONS
            ],
        )
        .drop_nulls(subset=FEATURE_COLS + [f"fwd_{max(HORIZONS)}m"])
    )

    # Strictly Dev split only (first 80%) so holdout OOS stays untouched
    dev = df.slice(0, int(len(df) * 0.80))
    print(f"Dev diagnostic rows: {len(dev):,} ({dev['trade_date'].min()} -> {dev['trade_date'].max()})")

    header = f"{'Feature':26s} | " + " | ".join(f"{f'fwd_{h}m':>8s}" for h in HORIZONS)
    print("\n=== DEV-ONLY UNIVARIATE SPEARMAN IC BY HORIZON (UNSTOPPED RETURNS) ===")
    print(header)
    print("-" * len(header))

    all_feats = FEATURE_COLS + ["l1_count_imbalance", "mins_since_open_norm"]
    for feat in all_feats:
        x = dev[feat].to_numpy()
        vals = [f"{spearmanr(x, dev[f'fwd_{h}m'].to_numpy()).statistic:+8.4f}" for h in HORIZONS]
        print(f"{feat:26s} | " + " | ".join(vals))

    print("\n=== SIGN STABILITY ACROSS 5 CHRONOLOGICAL DEV SLICES ===")
    slice_len = len(dev) // 5
    for h in [1, 5, 15]:
        print(f"\n--- Horizon: {h}m ---")
        print(
            f"{'Feature':26s} | {'S1':>7s} {'S2':>7s} {'S3':>7s} {'S4':>7s} {'S5':>7s} | {'Mean':>7s} {'SameSign':>8s}"
        )
        for feat in all_feats:
            ics = [
                float(
                    spearmanr(
                        dev.slice(k * slice_len, slice_len)[feat].to_numpy(),
                        dev.slice(k * slice_len, slice_len)[f"fwd_{h}m"].to_numpy(),
                    ).statistic
                )
                for k in range(5)
            ]
            arr = np.array(ics)
            same = max(int(np.sum(arr > 0)), int(np.sum(arr < 0)))
            row_str = " ".join(f"{v:+7.4f}" for v in arr)
            print(f"{feat:26s} | {row_str} | {arr.mean():+7.4f} {same:>5d}/5")


if __name__ == "__main__":
    main()
