"""Zero-cost sub-minute (5s -> 300s) midprice-to-midprice alpha decay & spread-feasibility test
on already-cached MSFT XNAS.ITCH TBBO .dbn.zst files (Dev split only: first 80% of trading days).
"""

from pathlib import Path
from typing import List

import databento as db
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from src.config import DATA_DIR, MARKET_TZ, MONTHLY_CHUNKS, SYMBOL
from src.microstructure_pipeline import dbn_to_polars_ticks, get_raw_dbn_path

BARS_5S_DIR = DATA_DIR / "bars_5s"
BARS_5S_DIR.mkdir(parents=True, exist_ok=True)

BIN_SECONDS = 5
# Forward horizons in steps of 5s: 5s, 10s, 15s, 30s, 60s, 180s (3m), 300s (5m)
HORIZON_STEPS = [1, 2, 3, 6, 12, 36, 60]
ROLLING_STEPS = 60  # 60 * 5s = 5-minute trailing baseline for z-scores

SUBMINUTE_FEATURES = [
    "ofi_norm_5s",
    "ofi_norm_15s",
    "ofi_shock_5m",
    "signed_flow_imb_5s",
    "signed_flow_imb_15s",
    "microprice_div_bps",
    "l1_depth_imbalance",
    "l1_count_imbalance",
    "spread_bps",
    "mid_ret_5s",
    "mid_ret_15s",
]


def get_5s_cache_path(label: str) -> Path:
    return BARS_5S_DIR / f"{SYMBOL}_5s_tbbo_{label}.parquet"


def aggregate_month_to_5s_mid_bars(ticks: pl.DataFrame) -> pl.DataFrame:
    """Aggregate raw ITCH TBBO ticks onto an exact 5-second RTH midprice grid."""
    if ticks.is_empty():
        return pl.DataFrame()

    eps = 1e-8
    prev_bid_px = pl.col("bid_px_00").shift(1).over("trade_date")
    prev_bid_sz = pl.col("bid_sz_00").shift(1).over("trade_date")
    prev_ask_px = pl.col("ask_px_00").shift(1).over("trade_date")
    prev_ask_sz = pl.col("ask_sz_00").shift(1).over("trade_date")

    clean = (
        ticks.select(
            pl.col("ts_event").cast(pl.Datetime("ns", "UTC")),
            pl.col("sequence").cast(pl.UInt64),
            pl.col("side").cast(pl.Utf8),
            pl.col("price").cast(pl.Float64),
            pl.col("size").cast(pl.Float64),
            pl.col("bid_px_00").cast(pl.Float64),
            pl.col("ask_px_00").cast(pl.Float64),
            pl.col("bid_sz_00").cast(pl.Float64),
            pl.col("ask_sz_00").cast(pl.Float64),
            pl.col("bid_ct_00").cast(pl.Float64),
            pl.col("ask_ct_00").cast(pl.Float64),
        )
        .filter(
            pl.col("price").is_finite()
            & (pl.col("price") > 0.0)
            & (pl.col("size") > 0.0)
            & pl.col("bid_px_00").is_finite()
            & pl.col("ask_px_00").is_finite()
            & (pl.col("bid_px_00") > 0.0)
            & (pl.col("ask_px_00") > pl.col("bid_px_00"))  # Exclude locked/crossed quotes
        )
        .sort(["ts_event", "sequence"])
        .with_columns(pl.col("ts_event").dt.convert_time_zone(MARKET_TZ).alias("ts_et"))
        .with_columns(
            pl.col("ts_et").dt.date().alias("trade_date"),
            (
                pl.col("ts_et").dt.hour().cast(pl.Int32) * 3600
                + pl.col("ts_et").dt.minute().cast(pl.Int32) * 60
                + pl.col("ts_et").dt.second().cast(pl.Int32)
            ).alias("sec_of_day"),
        )
        # Strict RTH: 09:30:00 (34200) -> 15:59:59 (57599)
        .filter((pl.col("sec_of_day") >= 34200) & (pl.col("sec_of_day") < 57600))
        .with_columns(
            ((pl.col("sec_of_day") // BIN_SECONDS) * BIN_SECONDS)
            .cast(pl.Int32)
            .alias("bin_5s"),
            ((pl.col("bid_px_00") + pl.col("ask_px_00")) * 0.5).alias("mid_px"),
            (pl.col("price") * pl.col("size")).alias("dollar_vol"),
        )
        .with_columns(
            pl.when(pl.col("side") == "B")
            .then(1.0)
            .when(pl.col("side") == "A")
            .then(-1.0)
            .when(pl.col("price") > pl.col("mid_px"))
            .then(1.0)
            .when(pl.col("price") < pl.col("mid_px"))
            .then(-1.0)
            .otherwise(0.0)
            .alias("trade_sign"),
            (
                (pl.col("ask_px_00") - pl.col("bid_px_00"))
                / (pl.col("mid_px") + eps)
                * 1e4
            ).alias("spread_bps"),
            (
                (pl.col("bid_sz_00") - pl.col("ask_sz_00"))
                / (pl.col("bid_sz_00") + pl.col("ask_sz_00") + eps)
            ).alias("l1_depth_imb"),
            (
                (pl.col("bid_ct_00") - pl.col("ask_ct_00"))
                / (pl.col("bid_ct_00") + pl.col("ask_ct_00") + eps)
            ).alias("l1_count_imb"),
            (
                (
                    (
                        pl.col("bid_px_00") * pl.col("ask_sz_00")
                        + pl.col("ask_px_00") * pl.col("bid_sz_00")
                    )
                    / (pl.col("bid_sz_00") + pl.col("ask_sz_00") + eps)
                    - pl.col("mid_px")
                )
                / (pl.col("mid_px") + eps)
                * 1e4
            ).alias("microprice_div_bps"),
            (
                pl.when(pl.col("bid_px_00") > prev_bid_px)
                .then(pl.col("bid_sz_00"))
                .when(pl.col("bid_px_00") < prev_bid_px)
                .then(-prev_bid_sz)
                .otherwise(pl.col("bid_sz_00") - prev_bid_sz)
                - pl.when(pl.col("ask_px_00") > prev_ask_px)
                .then(-prev_ask_sz)
                .when(pl.col("ask_px_00") < prev_ask_px)
                .then(pl.col("ask_sz_00"))
                .otherwise(pl.col("ask_sz_00") - prev_ask_sz)
            )
            .fill_null(0.0)
            .alias("tick_ofi"),
        )
    )

    obs = (
        clean.group_by(["trade_date", "bin_5s"])
        .agg(
            pl.col("mid_px").last().alias("close_mid"),
            pl.col("bid_px_00").last().alias("close_bid"),
            pl.col("ask_px_00").last().alias("close_ask"),
            pl.col("dollar_vol").sum().alias("dollar_vol"),
            pl.len().cast(pl.Float64).alias("trade_count"),
            (pl.col("trade_sign") * pl.col("dollar_vol")).sum().alias("signed_dollar_flow"),
            pl.col("tick_ofi").sum().alias("bar_ofi"),
            (pl.col("bid_sz_00") + pl.col("ask_sz_00")).last().alias("end_l1_depth"),
            pl.col("l1_depth_imb").last().alias("l1_depth_imbalance"),
            pl.col("l1_count_imb").last().alias("l1_count_imbalance"),
            pl.col("microprice_div_bps").last().alias("microprice_div_bps"),
            pl.col("spread_bps").last().alias("spread_bps"),
        )
        .sort(["trade_date", "bin_5s"])
    )

    # Reindex to an exact 5-second grid per trading day (respecting half-day closes)
    day_bounds = obs.group_by("trade_date").agg(
        pl.col("bin_5s").min().alias("min_bin"),
        pl.col("bin_5s").max().alias("max_bin"),
    )
    bins_grid = pl.DataFrame(
        {"bin_5s": pl.int_range(34200, 57600, BIN_SECONDS, dtype=pl.Int32, eager=True)}
    )
    full_grid = (
        day_bounds.join(bins_grid, how="cross")
        .filter((pl.col("bin_5s") >= pl.col("min_bin")) & (pl.col("bin_5s") <= pl.col("max_bin")))
        .select(["trade_date", "bin_5s"])
        .sort(["trade_date", "bin_5s"])
    )

    filled = (
        full_grid.join(obs, on=["trade_date", "bin_5s"], how="left")
        .with_columns(
            pl.col("close_mid").forward_fill().over("trade_date"),
            pl.col("close_bid").forward_fill().over("trade_date"),
            pl.col("close_ask").forward_fill().over("trade_date"),
            pl.col("end_l1_depth").forward_fill().over("trade_date"),
            pl.col("l1_depth_imbalance").forward_fill().over("trade_date"),
            pl.col("l1_count_imbalance").forward_fill().over("trade_date"),
            pl.col("microprice_div_bps").forward_fill().over("trade_date"),
            pl.col("spread_bps").forward_fill().over("trade_date"),
            pl.col("dollar_vol").fill_null(0.0),
            pl.col("trade_count").fill_null(0.0),
            pl.col("signed_dollar_flow").fill_null(0.0),
            pl.col("bar_ofi").fill_null(0.0),
        )
        .drop_nulls(subset=["close_mid"])
    )
    return filled


def main() -> None:
    print("Building/loading 5-second midprice bars from local DBN caches ($0.00 cost)...")
    monthly_frames: List[pl.DataFrame] = []

    for chunk in MONTHLY_CHUNKS:
        label = chunk["label"]
        cache_path = get_5s_cache_path(label)
        if cache_path.exists():
            print(f" [{label}] Loading cached 5s bars ({cache_path.name})")
            monthly_frames.append(pl.read_parquet(cache_path))
            continue

        raw_path = get_raw_dbn_path(label)
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Missing local raw DBN file: {raw_path}. Run src.microstructure_pipeline first."
            )
        print(f" [{label}] Aggregating {raw_path.name} -> 5s midprice grid...")
        store = db.DBNStore.from_file(raw_path)
        ticks = dbn_to_polars_ticks(store)
        bars_5s = aggregate_month_to_5s_mid_bars(ticks)
        bars_5s.write_parquet(cache_path)
        monthly_frames.append(bars_5s)

    df = pl.concat(monthly_frames).sort(["trade_date", "bin_5s"])

    # Strictly isolate Dev split (first 80% of trading days) so 50-day holdout OOS stays untouched
    unique_days = df["trade_date"].unique().sort()
    dev_cutoff = unique_days[int(len(unique_days) * 0.80) - 1]
    dev = df.filter(pl.col("trade_date") <= dev_cutoff)
    print(
        f"\nDev 5s grid: {len(dev):,} rows across {dev['trade_date'].n_unique()} trading days "
        f"({dev['trade_date'].min()} -> {dev['trade_date'].max()})"
    )

    eps = 1e-8
    dev = (
        dev.with_columns(
            (
                pl.col("bar_ofi")
                / (pl.col("end_l1_depth") * (pl.col("trade_count") + 1.0).sqrt() + eps)
            ).alias("ofi_norm_5s"),
            (pl.col("signed_dollar_flow") / (pl.col("dollar_vol") + eps)).alias(
                "signed_flow_imb_5s"
            ),
            (
                pl.col("signed_dollar_flow").rolling_sum(3).over("trade_date")
                / (pl.col("dollar_vol").rolling_sum(3).over("trade_date") + eps)
            ).alias("signed_flow_imb_15s"),
            (
                (
                    pl.col("bar_ofi")
                    - pl.col("bar_ofi").rolling_mean(ROLLING_STEPS).over("trade_date")
                )
                / (pl.col("bar_ofi").rolling_std(ROLLING_STEPS).over("trade_date") + eps)
            ).alias("ofi_shock_5m"),
            (
                pl.col("close_mid") / pl.col("close_mid").shift(1).over("trade_date") - 1.0
            ).alias("mid_ret_5s"),
            (
                pl.col("close_mid") / pl.col("close_mid").shift(3).over("trade_date") - 1.0
            ).alias("mid_ret_15s"),
            *[
                (
                    pl.col("close_mid").shift(-k).over("trade_date") / pl.col("close_mid") - 1.0
                ).alias(f"fwd_{k * BIN_SECONDS}s")
                for k in HORIZON_STEPS
            ],
        )
        .with_columns(
            pl.col("ofi_norm_5s").rolling_mean(3).over("trade_date").alias("ofi_norm_15s"),
        )
        .drop_nulls(subset=SUBMINUTE_FEATURES + [f"fwd_{max(HORIZON_STEPS) * BIN_SECONDS}s"])
    )

    n_rows = len(dev)
    med_spread_bps = float(dev["spread_bps"].median())
    mean_spread_bps = float(dev["spread_bps"].mean())
    print(
        f"Clean Dev rows: {n_rows:,} | Spread (bps): median={med_spread_bps:.2f}, "
        f"mean={mean_spread_bps:.2f}, half-spread={med_spread_bps / 2.0:.2f} bps"
    )

    # 1) Multi-horizon midprice Spearman IC decay table
    h_labels = [f"{k * BIN_SECONDS}s" for k in HORIZON_STEPS]
    header = f"{'Feature':22s} | " + " | ".join(f"{lbl:>8s}" for lbl in h_labels)
    print("\n=== DEV-ONLY MIDPRICE-TO-MIDPRICE SPEARMAN IC DECAY (5s -> 300s) ===")
    print(header)
    print("-" * len(header))
    for feat in SUBMINUTE_FEATURES:
        x = dev[feat].to_numpy()
        vals = [
            f"{spearmanr(x, dev[f'fwd_{k * BIN_SECONDS}s'].to_numpy()).statistic:+8.4f}"
            for k in HORIZON_STEPS
        ]
        print(f"{feat:22s} | " + " | ".join(vals))

    # 2) Overlap-adjusted t-stats (N_eff = N / k)
    print("\n=== OVERLAP-ADJUSTED t-STATS (N_eff = N / k) ===")
    print(header)
    print("-" * len(header))
    for feat in SUBMINUTE_FEATURES:
        x = dev[feat].to_numpy()
        t_vals = []
        for k in HORIZON_STEPS:
            ic = float(spearmanr(x, dev[f"fwd_{k * BIN_SECONDS}s"].to_numpy()).statistic)
            t_adj = ic * np.sqrt(n_rows / k)
            t_vals.append(f"{t_adj:+8.2f}")
        print(f"{feat:22s} | " + " | ".join(t_vals))

    # 3) Spread-feasibility check: top vs. bottom 5% signal bucket conditional midprice move (bps)
    print("\n=== ECONOMIC SPREAD CHECK: 0.5 * (TOP 5% - BOT 5%) GROSS MIDPRICE EDGE (bps) ===")
    print(f"(Taker RT cost >= {med_spread_bps:.2f} bps full spread; passive maker ~0 bps spread)")
    print(header)
    print("-" * len(header))
    for feat in [
        "ofi_norm_5s",
        "microprice_div_bps",
        "l1_depth_imbalance",
        "l1_count_imbalance",
        "signed_flow_imb_5s",
        "mid_ret_5s",
    ]:
        x = dev[feat].to_numpy()
        q05, q95 = np.quantile(x, [0.05, 0.95])
        hi = x >= q95
        lo = x <= q05
        spread_moves = []
        for k in HORIZON_STEPS:
            y_bps = dev[f"fwd_{k * BIN_SECONDS}s"].to_numpy() * 1e4
            edge_per_side = 0.5 * (float(y_bps[hi].mean()) - float(y_bps[lo].mean()))
            spread_moves.append(f"{edge_per_side:+8.3f}")
        print(f"{feat:22s} | " + " | ".join(spread_moves))


if __name__ == "__main__":
    main()
