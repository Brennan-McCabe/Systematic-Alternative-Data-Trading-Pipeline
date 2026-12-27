"""Ingests OPRA tick data + 1m equity bars, engineers intraday-isolated
microstructure features, and builds look-ahead-free path-dependent targets.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Tuple

import databento as db
import numpy as np
import polars as pl
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

from src.config import (
    DATA_DIR,
    DATASET_PATH,
    EXIT_OFFSET_COL,
    FEATURE_COLS,
    HORIZON_MINUTES,
    MARKET_TZ,
    REGIMES,
    ROLLING_WINDOW,
    SYMBOL,
    TARGET_COL,
    TRAILING_STOP_PCT,
)

load_dotenv()
DATABENTO_API_KEY = os.getenv("DATABENTO_API_KEY")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

# OSI format: e.g. "MSFT  240809C00415000" -> (YYMMDD, C/P, 8-digit strike*1000)
OSI_REGEX = r"(\d{6})([CP])(\d{8})$"


def _to_naive_eastern(col_name: str) -> pl.Expr:
    """Normalizes UTC (aware or naive) timestamps into naive America/New_York ns."""
    return (
        pl.col(col_name)
        .cast(pl.Datetime("ns", time_zone="UTC"))
        .dt.convert_time_zone(MARKET_TZ)
        .dt.replace_time_zone(None)
    )


def _normalize_timestamp_column(df: pl.DataFrame, col_name: str) -> pl.DataFrame:
    """Handles both timezone-aware and timezone-naive UTC datetime columns safely."""
    dtype = df.schema[col_name]
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        expr = (
            pl.col(col_name)
            .dt.convert_time_zone(MARKET_TZ)
            .dt.replace_time_zone(None)
            .cast(pl.Datetime("ns"))
        )
    else:
        expr = (
            pl.col(col_name)
            .cast(pl.Datetime("ns"))
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(MARKET_TZ)
            .dt.replace_time_zone(None)
        )
    return df.with_columns(expr.alias(col_name))


def compute_path_dependent_targets(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    horizon: int = HORIZON_MINUTES,
    stop_pct: float = TRAILING_STOP_PCT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulates a conservative trailing stop on intraday bars within a single day.

    Signal is observed at the close of bar i -> enters at bar i+1 OPEN to eliminate
    1-minute look-ahead bias, then tracks bars i+1 .. i+horizon.
    Returns actual realized exit return (including locked-in profits on trailing
    stops) and the exit offset in bars.
    """
    n = len(closes)
    realized_ev = np.full(n, np.nan, dtype=np.float64)
    exit_bars = np.full(n, -1, dtype=np.int32)

    for i in range(n - horizon):
        entry = opens[i + 1]
        if not np.isfinite(entry) or entry <= 0.0:
            continue

        running_max = entry
        stopped = False

        for step in range(1, horizon + 1):
            j = i + step

            # 1) Pessimistic check: test bar low against stop set before this bar's high
            active_stop = running_max * (1.0 - stop_pct)
            if lows[j] <= active_stop:
                exit_price = min(opens[j], active_stop) if step > 1 else active_stop
                realized_ev[i] = (exit_price - entry) / entry
                exit_bars[i] = step
                stopped = True
                break

            # 2) Update trailing peak with bar high, then check if bar closed below new stop
            if highs[j] > running_max:
                running_max = highs[j]

            updated_stop = running_max * (1.0 - stop_pct)
            if closes[j] <= updated_stop:
                realized_ev[i] = (closes[j] - entry) / entry
                exit_bars[i] = step
                stopped = True
                break

        if not stopped:
            realized_ev[i] = (closes[i + horizon] - entry) / entry
            exit_bars[i] = horizon

    return realized_ev, exit_bars


def fetch_or_load_equity(
    alpaca_client: StockHistoricalDataClient, regime: dict
) -> pl.DataFrame | None:
    cache_path = DATA_DIR / f"{SYMBOL}_{regime['label']}_equity.parquet"
    if cache_path.exists():
        print(f" -> Loading equity bars from cache ({cache_path.name})")
        return pl.read_parquet(cache_path)

    print(f" -> Downloading {SYMBOL} 1m equity bars via Alpaca...")
    request_params = StockBarsRequest(
        symbol_or_symbols=SYMBOL,
        timeframe=TimeFrame.Minute,
        start=datetime.strptime(regime["start"], "%Y-%m-%d"),
        end=datetime.strptime(regime["end"], "%Y-%m-%d"),
    )
    bars = alpaca_client.get_stock_bars(request_params)
    if bars.df.empty:
        return None

    pdf = bars.df.reset_index().rename(columns={"timestamp": "timestamp_1m"})
    equity_df = pl.from_pandas(pdf)
    equity_df.write_parquet(cache_path)
    return equity_df


def fetch_or_load_opra(
    db_client: db.Historical | None, regime: dict
) -> pl.DataFrame | None:
    cache_path = DATA_DIR / f"{SYMBOL}_{regime['label']}_opra.parquet"
    if cache_path.exists():
        print(f" -> Loading OPRA tape from cache ({cache_path.name})")
        return pl.read_parquet(cache_path)

    if db_client is None:
        print(f" -> Missing cache {cache_path.name} and DATABENTO_API_KEY not set.")
        return None

    print(f" -> Downloading {SYMBOL} OPRA tape via Databento...")
    db_data = db_client.timeseries.get_range(
        dataset="OPRA.PILLAR",
        symbols=f"{SYMBOL}.OPT",
        stype_in="parent",
        schema="trades",
        start=regime["start"],
        end=regime["end"],
        limit=None,
    )
    options_df = pl.from_pandas(db_data.to_df().reset_index())
    options_df.write_parquet(cache_path)
    return options_df


def engineer_regime_frame(
    equity_df: pl.DataFrame, options_df: pl.DataFrame, regime_label: str
) -> pl.DataFrame:
    # 1. Normalize timestamps to Eastern Time & filter strictly to RTH (09:30-15:59)
    equity_df = _normalize_timestamp_column(equity_df, "timestamp_1m").filter(
        (pl.col("timestamp_1m").dt.time() >= pl.time(9, 30))
        & (pl.col("timestamp_1m").dt.time() < pl.time(16, 0))
    ).sort("timestamp_1m")

    options_df = _normalize_timestamp_column(options_df, "ts_event").with_columns(
        pl.col("ts_event").dt.truncate("1m").alias("timestamp_1m"),
        pl.col("symbol").str.extract(OSI_REGEX, 1).str.to_date("%y%m%d", strict=False).alias("expiry_date"),
        pl.col("symbol").str.extract(OSI_REGEX, 2).alias("option_type"),
        (pl.col("symbol").str.extract(OSI_REGEX, 3).cast(pl.Float64, strict=False) / 1000.0).alias("strike"),
        (pl.col("price").cast(pl.Float64) * pl.col("size").cast(pl.Float64) * 100.0).alias("dollar_premium"),
    ).filter(
        pl.col("option_type").is_in(["C", "P"])
        & (pl.col("timestamp_1m").dt.time() >= pl.time(9, 30))
        & (pl.col("timestamp_1m").dt.time() < pl.time(16, 0))
    ).with_columns(
        (pl.col("expiry_date") - pl.col("timestamp_1m").dt.date()).dt.total_days().alias("dte")
    )

    # Align option ticks with spot price to classify OTM flow
    options_df = options_df.join(
        equity_df.select(["timestamp_1m", pl.col("close").alias("spot_close")]),
        on="timestamp_1m",
        how="inner",
    )

    opt_grouped = options_df.group_by("timestamp_1m").agg([
        pl.col("size").filter(pl.col("option_type") == "C").sum().fill_null(0).alias("call_volume"),
        pl.col("size").filter(pl.col("option_type") == "P").sum().fill_null(0).alias("put_volume"),
        pl.col("dollar_premium").filter(pl.col("option_type") == "C").sum().fill_null(0.0).alias("call_premium"),
        pl.col("dollar_premium").filter(pl.col("option_type") == "P").sum().fill_null(0.0).alias("put_premium"),
        pl.col("size").filter(pl.col("dte") <= 7).sum().fill_null(0).alias("short_dte_volume"),
        pl.col("size")
        .filter((pl.col("option_type") == "C") & (pl.col("strike") > pl.col("spot_close")))
        .sum()
        .fill_null(0)
        .alias("otm_call_volume"),
    ])

    # Left-join onto full RTH equity grid so zero-option minutes remain intact
    df = (
        equity_df.join(opt_grouped, on="timestamp_1m", how="left")
        .with_columns([
            pl.col("call_volume").fill_null(0).cast(pl.Float64),
            pl.col("put_volume").fill_null(0).cast(pl.Float64),
            pl.col("call_premium").fill_null(0.0),
            pl.col("put_premium").fill_null(0.0),
            pl.col("short_dte_volume").fill_null(0).cast(pl.Float64),
            pl.col("otm_call_volume").fill_null(0).cast(pl.Float64),
            pl.col("timestamp_1m").dt.date().alias("trade_date"),
            pl.lit(regime_label).alias("regime"),
        ])
        .sort("timestamp_1m")
    )

    # 2. Intraday-isolated microstructure & equity features (.over("trade_date"))
    df = df.with_columns([
        (pl.col("put_volume") / (pl.col("call_volume") + 1.0)).alias("opt_put_call_ratio"),
        (
            (pl.col("call_premium") - pl.col("put_premium"))
            / (pl.col("call_premium") + pl.col("put_premium") + 1.0)
        ).alias("opt_net_prem_imbalance"),
        (
            pl.col("short_dte_volume")
            / (pl.col("call_volume") + pl.col("put_volume") + 1.0)
        ).alias("opt_short_dte_share"),
        (pl.col("otm_call_volume") / (pl.col("call_volume") + 1.0)).alias("opt_otm_call_share"),
        (pl.col("call_premium") + pl.col("put_premium")).alias("_total_premium"),
        pl.col("close").pct_change(1).over("trade_date").alias("eq_ret_1m"),
        pl.col("close").pct_change(5).over("trade_date").alias("eq_ret_5m"),
        (
            ((pl.col("timestamp_1m").dt.hour() * 60 + pl.col("timestamp_1m").dt.minute()) - 570)
            / 390.0
        ).alias("mins_since_open_norm"),
    ]).with_columns([
        pl.col("call_volume").rolling_mean(window_size=ROLLING_WINDOW).over("trade_date").alias("_call_mean"),
        pl.col("call_volume").rolling_std(window_size=ROLLING_WINDOW).over("trade_date").alias("_call_std"),
        pl.col("put_volume").rolling_mean(window_size=ROLLING_WINDOW).over("trade_date").alias("_put_mean"),
        pl.col("put_volume").rolling_std(window_size=ROLLING_WINDOW).over("trade_date").alias("_put_std"),
        pl.col("_total_premium").rolling_mean(window_size=ROLLING_WINDOW).over("trade_date").alias("_prem_mean"),
        pl.col("_total_premium").rolling_std(window_size=ROLLING_WINDOW).over("trade_date").alias("_prem_std"),
        pl.col("eq_ret_1m").rolling_std(window_size=15).over("trade_date").alias("eq_realized_vol_15m"),
        (
            (pl.col("close") * pl.col("volume")).cum_sum().over("trade_date")
            / (pl.col("volume").cum_sum().over("trade_date") + 1e-9)
        ).alias("_intraday_vwap"),
    ]).with_columns([
        ((pl.col("call_volume") - pl.col("_call_mean")) / (pl.col("_call_std") + 1.0)).alias("opt_call_shock"),
        ((pl.col("put_volume") - pl.col("_put_mean")) / (pl.col("_put_std") + 1.0)).alias("opt_put_shock"),
        ((pl.col("_total_premium") - pl.col("_prem_mean")) / (pl.col("_prem_std") + 1.0)).alias("opt_prem_shock"),
        ((pl.col("close") - pl.col("_intraday_vwap")) / pl.col("_intraday_vwap")).alias("eq_dist_vwap"),
    ])

    # 3. Compute path-dependent targets strictly within each trading day
    day_frames = []
    for _, day_df in df.group_by("trade_date", maintain_order=True):
        realized_ev, exit_bars = compute_path_dependent_targets(
            opens=day_df["open"].to_numpy(),
            highs=day_df["high"].to_numpy(),
            lows=day_df["low"].to_numpy(),
            closes=day_df["close"].to_numpy(),
        )
        day_frames.append(
            day_df.with_columns([
                pl.Series(TARGET_COL, realized_ev),
                pl.Series(EXIT_OFFSET_COL, exit_bars),
            ])
        )

    keep_cols = [
        "timestamp_1m",
        "trade_date",
        "regime",
        "open",
        "high",
        "low",
        "close",
        *FEATURE_COLS,
        TARGET_COL,
        EXIT_OFFSET_COL,
    ]
    return (
        pl.concat(day_frames)
        .select(keep_cols)
        .drop_nulls()
        .filter(pl.col(TARGET_COL).is_not_nan())
    )


def build_regime_dataset() -> None:
    db_client = db.Historical(DATABENTO_API_KEY) if DATABENTO_API_KEY else None
    alpaca_client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)

    frames = []
    for regime in REGIMES:
        print(f"\n[{regime['label'].upper()}] {regime['start']} -> {regime['end']}")
        try:
            equity_df = fetch_or_load_equity(alpaca_client, regime)
            options_df = fetch_or_load_opra(db_client, regime)
            if equity_df is None or options_df is None:
                print(" -> Skipping due to missing equity or options data.")
                continue

            processed = engineer_regime_frame(equity_df, options_df, regime["label"])
            frames.append(processed)
            print(f" -> Processed {len(processed):,} RTH bars.")
        except Exception as exc:
            print(f" -> ERROR processing {regime['label']}: {exc}")

    if not frames:
        raise RuntimeError("No regime data was successfully processed.")

    master_df = pl.concat(frames).sort("timestamp_1m")
    master_df.write_parquet(DATASET_PATH)
    print(f"\nSaved master dataset ({len(master_df):,} rows) -> {DATASET_PATH}")


if __name__ == "__main__":
    build_regime_dataset()
