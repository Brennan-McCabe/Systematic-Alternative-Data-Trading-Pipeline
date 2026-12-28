"""Chunked monthly XNAS.ITCH TBBO ingestion, L1 microstructure feature engineering,
and leak-free path-dependent trailing-stop target generation.
"""

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import databento as db
import numpy as np
import pandas as pd
import polars as pl
from dotenv import load_dotenv

from src.config import (
    BARS_1M_DIR,
    DATABENTO_DATASET,
    DATABENTO_SCHEMA,
    DATASET_PATH,
    EXIT_OFFSET_COL,
    FEATURE_COLS,
    HORIZON_MINUTES,
    MARKET_TZ,
    MONTHLY_CHUNKS,
    RAW_TBBO_DIR,
    ROLLING_WINDOW,
    SYMBOL,
    TARGET_COL,
    TRAILING_STOP_PCT,
)

load_dotenv()

RAW_KEEP_COLS = [
    "ts_event",
    "sequence",
    "side",
    "price",
    "size",
    "bid_px_00",
    "ask_px_00",
    "bid_sz_00",
    "ask_sz_00",
    "bid_ct_00",
    "ask_ct_00",
]


def get_raw_dbn_path(label: str) -> Path:
    return (
        RAW_TBBO_DIR
        / f"{SYMBOL}_{DATABENTO_DATASET.replace('.', '_')}_{DATABENTO_SCHEMA}_{label}.dbn.zst"
    )


def get_bars_cache_path(label: str) -> Path:
    return BARS_1M_DIR / f"{SYMBOL}_1m_tbbo_{label}.parquet"


def preflight_missing_chunks(
    client: db.Historical, chunks: List[dict], auto_confirm: bool
) -> None:
    """Estimate exact Databento cost for missing monthly DBN files and require confirmation."""
    missing = [c for c in chunks if not get_raw_dbn_path(c["label"]).exists()]
    if not missing:
        print("All 12 monthly raw DBN files already exist locally ($0.00 API cost).")
        return

    print(f"Checking Databento cost for {len(missing)} missing monthly chunk(s)...")
    total_cost = 0.0
    total_mb = 0.0
    for c in missing:
        cost = client.metadata.get_cost(
            dataset=DATABENTO_DATASET,
            symbols=[SYMBOL],
            schema=DATABENTO_SCHEMA,
            start=c["start"],
            end=c["end"],
        )
        size_mb = (
            client.metadata.get_billable_size(
                dataset=DATABENTO_DATASET,
                symbols=[SYMBOL],
                schema=DATABENTO_SCHEMA,
                start=c["start"],
                end=c["end"],
            )
            / 1e6
        )
        total_cost += cost
        total_mb += size_mb
        print(f"  {c['label']} ({c['start']} -> {c['end']}) | ${cost:5.2f} | {size_mb:6.1f} MB")

    print(f"Total estimated download cost: ${total_cost:.2f} ({total_mb:.1f} MB)")
    if not auto_confirm:
        reply = input("Proceed with Databento download? [y/N]: ").strip().lower()
        if reply != "y":
            raise SystemExit("Aborted by user before billing any Databento credits.")


def fetch_or_load_month_dbn(client: db.Historical, chunk: dict) -> db.DBNStore:
    """Stream one month of TBBO directly to compressed .dbn.zst on disk, or load from cache."""
    raw_path = get_raw_dbn_path(chunk["label"])
    if raw_path.exists():
        print(f" -> Loading cached raw DBN ({raw_path.name})")
        return db.DBNStore.from_file(raw_path)

    tmp_path = raw_path.with_suffix(".zst.part")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f" -> Downloading {chunk['label']} ({chunk['start']} -> {chunk['end']}) to disk...")
    client.timeseries.get_range(
        dataset=DATABENTO_DATASET,
        symbols=[SYMBOL],
        schema=DATABENTO_SCHEMA,
        start=chunk["start"],
        end=chunk["end"],
        path=tmp_path,
    )
    tmp_path.replace(raw_path)
    return db.DBNStore.from_file(raw_path)


def dbn_to_polars_ticks(store: db.DBNStore, chunk_rows: int = 500_000) -> pl.DataFrame:
    """Read DBN in bounded chunks and keep only microstructure columns to cap RAM usage."""
    df_iter = store.to_df(count=chunk_rows)
    if isinstance(df_iter, pd.DataFrame):
        df_iter = [df_iter]

    frames: List[pl.DataFrame] = []
    for pdf in df_iter:
        if pdf.empty:
            continue
        pdf = pdf.reset_index()
        available = [c for c in RAW_KEEP_COLS if c in pdf.columns]
        frames.append(pl.from_pandas(pdf[available]))

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="vertical_relaxed")


def aggregate_month_to_1m_bars(ticks: pl.DataFrame) -> pl.DataFrame:
    """Clean RTH ticks, sign trade flow, compute trade-clock OFI, and aggregate to 1m bars."""
    if ticks.is_empty():
        return pl.DataFrame()

    eps = 1e-8
    prev_bid_px = pl.col("bid_px_00").shift(1).over("trade_date")
    prev_bid_sz = pl.col("bid_sz_00").shift(1).over("trade_date")
    prev_ask_px = pl.col("ask_px_00").shift(1).over("trade_date")
    prev_ask_sz = pl.col("ask_sz_00").shift(1).over("trade_date")

    clean_ticks = (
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
            & (pl.col("ask_px_00") >= pl.col("bid_px_00"))
        )
        .sort(["ts_event", "sequence"])
        .with_columns(
            pl.col("ts_event").dt.convert_time_zone(MARKET_TZ).alias("ts_et"),
        )
        .with_columns(
            pl.col("ts_et").dt.date().alias("trade_date"),
            # Cast to Int32 before multiplying by 60 to avoid Polars Int8 overflow
            (
                pl.col("ts_et").dt.hour().cast(pl.Int32) * 60
                + pl.col("ts_et").dt.minute().cast(pl.Int32)
            ).alias("minute_of_day"),
            pl.col("ts_event").dt.truncate("1m").alias("timestamp_1m"),
        )
        # Strict Regular Trading Hours: 09:30 ET (570) through 15:59 ET (959)
        .filter((pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960))
        .with_columns(
            ((pl.col("bid_px_00") + pl.col("ask_px_00")) * 0.5).alias("mid_px"),
            (pl.col("price") * pl.col("size")).alias("dollar_vol"),
        )
        .with_columns(
            # Trade aggressor sign: explicit ITCH side first, Lee-Ready quote rule for 'N'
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
            # Inside-spread fill indicator (replicable on IBKR L1 without ITCH 'N' flag)
            (
                (pl.col("price") > pl.col("bid_px_00"))
                & (pl.col("price") < pl.col("ask_px_00"))
            ).alias("is_inside_spread"),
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
            # Volume-weighted microprice divergence from midprice in bps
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
            # Cont-Kukanov-Stoikov Order Flow Imbalance (OFI) within each trading day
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

    bars = (
        clean_ticks.group_by(["timestamp_1m", "trade_date", "minute_of_day"])
        .agg(
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("size").sum().alias("volume"),
            pl.col("dollar_vol").sum().alias("dollar_vol"),
            pl.len().cast(pl.Float64).alias("trade_count"),
            (pl.col("trade_sign") * pl.col("dollar_vol"))
            .sum()
            .alias("signed_dollar_flow"),
            pl.when(pl.col("is_inside_spread"))
            .then(pl.col("dollar_vol"))
            .otherwise(0.0)
            .sum()
            .alias("inside_spread_dollar_vol"),
            pl.col("tick_ofi").sum().alias("bar_ofi"),
            (pl.col("bid_sz_00") + pl.col("ask_sz_00")).mean().alias("avg_l1_depth"),
            pl.col("l1_depth_imb").mean().alias("l1_depth_imbalance"),
            pl.col("l1_count_imb").mean().alias("l1_count_imbalance"),
            pl.col("microprice_div_bps").mean().alias("microprice_div_bps"),
            pl.col("spread_bps").mean().alias("spread_bps"),
        )
        .sort("timestamp_1m")
    )
    return bars


def compute_path_dependent_targets(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    minute_of_day: np.ndarray,
    horizon: int,
    stop_pct: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute realistic trailing-stop forward returns strictly within continuous RTH minutes."""
    n = len(closes)
    target_ev = np.full(n, np.nan, dtype=np.float64)
    exit_offsets = np.full(n, -1, dtype=np.int32)

    for i in range(n - horizon):
        entry = closes[i]
        if entry <= 0.0:
            continue
        # Skip bars spanning a trading halt or multi-minute gap
        if (minute_of_day[i + horizon] - minute_of_day[i]) > (horizon + 2):
            continue

        peak = entry
        exited = False
        for step in range(1, horizon + 1):
            idx = i + step
            stop_level = peak * (1.0 - stop_pct)
            if lows[idx] <= stop_level:
                fill_price = min(opens[idx], stop_level)
                target_ev[i] = (fill_price / entry) - 1.0
                exit_offsets[i] = step
                exited = True
                break
            if highs[idx] > peak:
                peak = highs[idx]

        if not exited:
            target_ev[i] = (closes[i + horizon] / entry) - 1.0
            exit_offsets[i] = horizon

    return target_ev, exit_offsets


def engineer_features_and_targets(bars: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly intraday-isolated rolling features and path-dependent targets."""
    eps = 1e-8
    df = (
        bars.sort("timestamp_1m")
        .with_columns(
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
            .rolling_std(window_size=15)
            .over("trade_date")
            .alias("eq_realized_vol_15m"),
            (
                (pl.col("close") - pl.col("intraday_vwap"))
                / (pl.col("intraday_vwap") + eps)
            ).alias("eq_dist_vwap"),
        )
    )

    day_frames: List[pl.DataFrame] = []
    min_day_bars = ROLLING_WINDOW + HORIZON_MINUTES + 10
    for _, day_df in df.group_by("trade_date", maintain_order=True):
        day_df = day_df.sort("timestamp_1m")
        if len(day_df) < min_day_bars:
            continue
        target_ev, exit_offsets = compute_path_dependent_targets(
            opens=day_df["open"].to_numpy(),
            highs=day_df["high"].to_numpy(),
            lows=day_df["low"].to_numpy(),
            closes=day_df["close"].to_numpy(),
            minute_of_day=day_df["minute_of_day"].to_numpy(),
            horizon=HORIZON_MINUTES,
            stop_pct=TRAILING_STOP_PCT,
        )
        day_df = day_df.with_columns(
            pl.Series(name=TARGET_COL, values=target_ev),
            pl.Series(name=EXIT_OFFSET_COL, values=exit_offsets),
        )
        day_frames.append(day_df)

    all_saved_features = list(
        dict.fromkeys(FEATURE_COLS + ["l1_count_imbalance", "mins_since_open_norm"])
    )
    keep_cols = (
        ["timestamp_1m", "trade_date", "close", "volume", "trade_count"]
        + all_saved_features
        + [TARGET_COL, EXIT_OFFSET_COL]
    )

    out = (
        pl.concat(day_frames)
        .select(keep_cols)
        .drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
        .filter(pl.col(EXIT_OFFSET_COL) > 0)
        .sort("timestamp_1m")
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 12-month XNAS.ITCH TBBO dataset.")
    parser.add_argument(
        "--yes", action="store_true", help="Skip interactive cost confirmation prompt."
    )
    parser.add_argument(
        "--rebuild-bars",
        action="store_true",
        help="Re-aggregate monthly 1m bars from local .dbn.zst caches without re-downloading.",
    )
    args = parser.parse_args()

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY not found in .env")
    client = db.Historical(api_key)

    preflight_missing_chunks(client, MONTHLY_CHUNKS, auto_confirm=args.yes)

    monthly_bar_frames: List[pl.DataFrame] = []
    for chunk in MONTHLY_CHUNKS:
        label = chunk["label"]
        bars_path = get_bars_cache_path(label)
        print(f"\n[{label}] {chunk['start']} -> {chunk['end']}")

        if bars_path.exists() and not args.rebuild_bars:
            print(f" -> Loading cached 1m bars ({bars_path.name})")
            month_bars = pl.read_parquet(bars_path)
        else:
            store = fetch_or_load_month_dbn(client, chunk)
            ticks = dbn_to_polars_ticks(store)
            month_bars = aggregate_month_to_1m_bars(ticks)
            month_bars.write_parquet(bars_path)
            print(f" -> Aggregated {len(ticks):,} ticks -> {len(month_bars):,} RTH bars")

        if not month_bars.is_empty():
            monthly_bar_frames.append(month_bars)

    print("\nEngineering intraday features and path-dependent targets across all months...")
    all_bars = (
        pl.concat(monthly_bar_frames)
        .unique(subset=["timestamp_1m"])
        .sort("timestamp_1m")
    )
    master = engineer_features_and_targets(all_bars)
    master.write_parquet(DATASET_PATH)

    n_days = master["trade_date"].n_unique()
    min_t = master["mins_since_open_norm"].min()
    max_t = master["mins_since_open_norm"].max()
    print(f"\nSaved master dataset -> {DATASET_PATH}")
    print(
        f"Rows: {len(master):,} | Trading days: {n_days} | "
        f"Avg bars/day: {len(master) / max(n_days, 1):.1f}"
    )
    print(f"Date span: {master['trade_date'].min()} -> {master['trade_date'].max()}")
    print(f"mins_since_open_norm range: [{min_t:.4f}, {max_t:.4f}]")


if __name__ == "__main__":
    main()
