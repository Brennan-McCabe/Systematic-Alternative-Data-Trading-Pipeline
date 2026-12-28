"""Multi-ticker XNAS.ITCH TBBO basket ingestion, causal QQQ beta-neutral residual
engineering (preserving end-of-bar L1 book state and last-5s signed flow), and
Dev-only cross-sectional Rank IC diagnostic.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List

import databento as db
import polars as pl
from dotenv import load_dotenv
from scipy.stats import spearmanr

from src.config import (
    BARS_1M_DIR,
    DATA_DIR,
    DATABENTO_DATASET,
    DATABENTO_SCHEMA,
    MARKET_TZ,
    MONTHLY_CHUNKS,
    RAW_TBBO_DIR,
    ROLLING_WINDOW,
)
from src.microstructure_pipeline import dbn_to_polars_ticks

load_dotenv()

BASKET_DATASET_PATH = DATA_DIR / "basket_residual_data.parquet"
BETA_WINDOW_BARS = 390  # ~1 full RTH session of strictly lagged 1m midprice returns
BETA_EPS = 1e-12        # Scaled for (1m return)^2 ~ 1e-7 so rolling beta stays unbiased
HORIZONS_MIN = [1, 5, 15]

BASE_FEATURES = [
    "signed_flow_imb_last5s",
    "signed_flow_imb_1m",
    "signed_flow_imb_5m",
    "signed_flow_shock",
    "ofi_norm_1m",
    "ofi_norm_5m",
    "ofi_shock",
    "microprice_div_bps",
    "l1_depth_imbalance",
    "l1_count_imbalance",
    "spread_bps",
    "inside_spread_vol_share",
    "dollar_vol_shock",
    "mid_ret_1m",
    "mid_ret_5m",
    "eq_realized_vol_15m",
    "eq_dist_vwap",
]


def get_symbol_raw_path(symbol: str, label: str) -> Path:
    return (
        RAW_TBBO_DIR
        / f"{symbol}_{DATABENTO_DATASET.replace('.', '_')}_{DATABENTO_SCHEMA}_{label}.dbn.zst"
    )


def get_symbol_bars_path(symbol: str, label: str) -> Path:
    return BARS_1M_DIR / f"{symbol}_1m_tbbo_{label}.parquet"


def aggregate_ticks_to_1m_mid_bars(ticks: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """Aggregate raw ITCH TBBO ticks to 1m RTH bars preserving end-of-bar L1 state and last-5s flow."""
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
            & (pl.col("ask_px_00") > pl.col("bid_px_00"))  # Exclude locked/crossed books
        )
        .sort(["ts_event", "sequence"])
        .with_columns(pl.col("ts_event").dt.convert_time_zone(MARKET_TZ).alias("ts_et"))
        .with_columns(
            pl.col("ts_et").dt.date().alias("trade_date"),
            (
                pl.col("ts_et").dt.hour().cast(pl.Int32) * 60
                + pl.col("ts_et").dt.minute().cast(pl.Int32)
            ).alias("minute_of_day"),
            pl.col("ts_event").dt.truncate("1m").alias("timestamp_1m"),
        )
        .filter((pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960))
        .with_columns(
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

    return (
        clean.group_by(["timestamp_1m", "trade_date", "minute_of_day"])
        .agg(
            pl.lit(symbol).alias("symbol"),
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("mid_px").last().alias("close_mid"),
            pl.col("size").sum().alias("volume"),
            pl.col("dollar_vol").sum().alias("dollar_vol"),
            pl.len().cast(pl.Float64).alias("trade_count"),
            (pl.col("trade_sign") * pl.col("dollar_vol")).sum().alias("signed_dollar_flow"),
            pl.when(pl.col("ts_et").dt.second() >= 55)
            .then(pl.col("trade_sign") * pl.col("dollar_vol"))
            .otherwise(0.0)
            .sum()
            .alias("signed_dollar_flow_last5s"),
            pl.when(pl.col("ts_et").dt.second() >= 55)
            .then(pl.col("dollar_vol"))
            .otherwise(0.0)
            .sum()
            .alias("dollar_vol_last5s"),
            pl.when(pl.col("is_inside_spread"))
            .then(pl.col("dollar_vol"))
            .otherwise(0.0)
            .sum()
            .alias("inside_spread_dollar_vol"),
            pl.col("tick_ofi").sum().alias("bar_ofi"),
            (pl.col("bid_sz_00") + pl.col("ask_sz_00")).last().alias("avg_l1_depth"),
            pl.col("l1_depth_imb").last().alias("l1_depth_imbalance"),
            pl.col("l1_count_imb").last().alias("l1_count_imbalance"),
            pl.col("microprice_div_bps").last().alias("microprice_div_bps"),
            pl.col("spread_bps").last().alias("spread_bps"),
        )
        .sort("timestamp_1m")
    )


def preflight_basket_download(
    client: db.Historical,
    symbols: List[str],
    chunks: List[dict],
    max_budget: float,
    auto_confirm: bool,
) -> None:
    """Price all missing (symbol, month) files, enforce budget ceiling, and confirm."""
    missing = [
        (sym, c)
        for sym in symbols
        for c in chunks
        if not get_symbol_raw_path(sym, c["label"]).exists()
    ]
    if not missing:
        print("All requested raw DBN files are already cached locally ($0.00 API cost).")
        return

    print(f"Checking Databento cost for {len(missing)} missing (symbol, month) file(s)...")
    by_sym: Dict[str, float] = {s: 0.0 for s in symbols}
    total_cost = 0.0
    total_mb = 0.0

    for sym, c in missing:
        cost = client.metadata.get_cost(
            dataset=DATABENTO_DATASET,
            symbols=[sym],
            schema=DATABENTO_SCHEMA,
            start=c["start"],
            end=c["end"],
        )
        mb = (
            client.metadata.get_billable_size(
                dataset=DATABENTO_DATASET,
                symbols=[sym],
                schema=DATABENTO_SCHEMA,
                start=c["start"],
                end=c["end"],
            )
            / 1e6
        )
        by_sym[sym] += cost
        total_cost += cost
        total_mb += mb

    for sym in symbols:
        tag = "(cached)" if by_sym[sym] == 0.0 else ""
        print(f"  {sym:6s} | ${by_sym[sym]:6.2f} {tag}")
    print(f"Total estimated download cost: ${total_cost:.2f} ({total_mb:.1f} MB)")

    if total_cost > max_budget:
        raise SystemExit(
            f"BLOCKED: Estimated cost ${total_cost:.2f} exceeds --max-budget ${max_budget:.2f}. "
            "Reduce --months or drop high-volume tickers (e.g., NVDA)."
        )

    if not auto_confirm:
        reply = input("Proceed with Databento download? [y/N]: ").strip().lower()
        if reply != "y":
            raise SystemExit("Aborted by user before billing any Databento credits.")


def load_or_build_symbol_bars(
    client: db.Historical, symbol: str, chunks: List[dict], rebuild_bars: bool
) -> pl.DataFrame:
    """Download missing DBN chunks atomically and return concatenated 1m midprice bars."""
    required_cache_cols = {
        "close_mid",
        "symbol",
        "signed_dollar_flow_last5s",
        "dollar_vol_last5s",
    }
    frames: List[pl.DataFrame] = []

    for c in chunks:
        label = c["label"]
        raw_path = get_symbol_raw_path(symbol, label)
        bars_path = get_symbol_bars_path(symbol, label)

        need_agg = rebuild_bars or (not bars_path.exists())
        if not need_agg:
            cached_cols = set(pl.read_parquet_schema(bars_path).keys())
            if not required_cache_cols.issubset(cached_cols):
                need_agg = True

        if not need_agg:
            frames.append(pl.read_parquet(bars_path))
            continue

        if not raw_path.exists():
            tmp_path = raw_path.with_suffix(".zst.part")
            if tmp_path.exists():
                tmp_path.unlink()
            print(f" [{symbol} {label}] Downloading {c['start']} -> {c['end']}...")
            client.timeseries.get_range(
                dataset=DATABENTO_DATASET,
                symbols=[symbol],
                schema=DATABENTO_SCHEMA,
                start=c["start"],
                end=c["end"],
                path=tmp_path,
            )
            tmp_path.replace(raw_path)

        print(f" [{symbol} {label}] Aggregating {raw_path.name} -> 1m midprice bars...")
        store = db.DBNStore.from_file(raw_path)
        ticks = dbn_to_polars_ticks(store)
        bars = aggregate_ticks_to_1m_mid_bars(ticks, symbol)
        bars.write_parquet(bars_path)
        frames.append(bars)

    return pl.concat(frames).unique(subset=["timestamp_1m"]).sort("timestamp_1m")


def engineer_single_symbol_features(bars: pl.DataFrame) -> pl.DataFrame:
    """Compute intraday-isolated L1 features and forward midprice returns for one symbol."""
    eps = 1e-8
    return (
        bars.sort("timestamp_1m")
        .with_columns(
            (pl.col("signed_dollar_flow") / (pl.col("dollar_vol") + eps)).alias(
                "signed_flow_imb_1m"
            ),
            (
                pl.col("signed_dollar_flow_last5s") / (pl.col("dollar_vol_last5s") + eps)
            ).alias("signed_flow_imb_last5s"),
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
            (
                pl.col("close_mid") / pl.col("close_mid").shift(1).over("trade_date") - 1.0
            ).alias("mid_ret_1m"),
            (
                pl.col("close_mid") / pl.col("close_mid").shift(5).over("trade_date") - 1.0
            ).alias("mid_ret_5m"),
            (
                pl.col("dollar_vol").cum_sum().over("trade_date")
                / (pl.col("volume").cum_sum().over("trade_date") + eps)
            ).alias("intraday_vwap"),
        )
        .with_columns(
            pl.col("ofi_norm_1m").rolling_mean(5).over("trade_date").alias("ofi_norm_5m"),
            pl.col("mid_ret_1m")
            .rolling_std(15)
            .over("trade_date")
            .alias("eq_realized_vol_15m"),
            (
                (pl.col("close_mid") - pl.col("intraday_vwap"))
                / (pl.col("intraday_vwap") + eps)
            ).alias("eq_dist_vwap"),
            *[
                (
                    pl.col("close_mid").shift(-h).over("trade_date") / pl.col("close_mid")
                    - 1.0
                ).alias(f"fwd_mid_{h}m")
                for h in HORIZONS_MIN
            ],
        )
    )


def build_beta_neutral_panel(
    stock_frames: List[pl.DataFrame], qqq_df: pl.DataFrame
) -> pl.DataFrame:
    """Join mega-caps against QQQ, compute causal rolling beta, residual targets, and CS features."""
    qqq_cols = qqq_df.select(
        "timestamp_1m",
        pl.col("mid_ret_1m").alias("qqq_ret_1m"),
        pl.col("mid_ret_5m").alias("qqq_ret_5m"),
        pl.col("ofi_norm_1m").alias("qqq_ofi_1m"),
        pl.col("signed_flow_imb_1m").alias("qqq_sflow_1m"),
        pl.col("signed_flow_imb_last5s").alias("qqq_sflow_last5s"),
        *[pl.col(f"fwd_mid_{h}m").alias(f"qqq_fwd_{h}m") for h in HORIZONS_MIN],
    )

    panel = (
        pl.concat(stock_frames)
        .join(qqq_cols, on="timestamp_1m", how="inner")
        # Drop 09:30 null-return bars BEFORE rolling_mean(390) so windows stay non-null
        .filter(pl.col("mid_ret_1m").is_finite() & pl.col("qqq_ret_1m").is_finite())
        .sort(["symbol", "timestamp_1m"])

        .with_columns(
            (pl.col("mid_ret_1m") * pl.col("qqq_ret_1m")).alias("_xy"),
            (pl.col("qqq_ret_1m") * pl.col("qqq_ret_1m")).alias("_yy"),
        )
        .with_columns(
            # Strictly causal rolling 390-bar (~1 session) OLS beta vs. QQQ
            (
                (
                    pl.col("_xy").rolling_mean(BETA_WINDOW_BARS).over("symbol")
                    - pl.col("mid_ret_1m").rolling_mean(BETA_WINDOW_BARS).over("symbol")
                    * pl.col("qqq_ret_1m").rolling_mean(BETA_WINDOW_BARS).over("symbol")
                )
                / (
                    (
                        pl.col("_yy").rolling_mean(BETA_WINDOW_BARS).over("symbol")
                        - pl.col("qqq_ret_1m")
                        .rolling_mean(BETA_WINDOW_BARS)
                        .over("symbol")
                        .pow(2)
                    ).clip(lower_bound=0.0)
                    + BETA_EPS
                )
            )
            .clip(0.25, 2.50)
            .alias("rolling_beta_qqq")
        )
        .with_columns(
            # Market-neutral residual forward returns & lagged relative returns
            *[
                (
                    pl.col(f"fwd_mid_{h}m")
                    - pl.col("rolling_beta_qqq") * pl.col(f"qqq_fwd_{h}m")
                ).alias(f"resid_fwd_{h}m")
                for h in HORIZONS_MIN
            ],
            (
                pl.col("mid_ret_1m") - pl.col("rolling_beta_qqq") * pl.col("qqq_ret_1m")
            ).alias("resid_ret_1m"),
            (
                pl.col("mid_ret_5m") - pl.col("rolling_beta_qqq") * pl.col("qqq_ret_5m")
            ).alias("resid_ret_5m"),
            (pl.col("ofi_norm_1m") - pl.col("qqq_ofi_1m")).alias("rel_ofi_vs_qqq_1m"),
            (pl.col("signed_flow_imb_1m") - pl.col("qqq_sflow_1m")).alias(
                "rel_sflow_vs_qqq_1m"
            ),
            (pl.col("signed_flow_imb_last5s") - pl.col("qqq_sflow_last5s")).alias(
                "rel_sflow_last5s_vs_qqq"
            ),
        )
        # Cross-sectional demeaning at each minute across the mega-cap basket
        .with_columns(
            *[
                (pl.col(c) - pl.col(c).mean().over("timestamp_1m")).alias(f"cs_{c}")
                for c in [
                    "ofi_norm_1m",
                    "ofi_norm_5m",
                    "signed_flow_imb_last5s",
                    "signed_flow_imb_1m",
                    "signed_flow_imb_5m",
                    "microprice_div_bps",
                    "l1_depth_imbalance",
                    "l1_count_imbalance",
                    "resid_ret_1m",
                    "resid_ret_5m",
                ]
            ]
        )
        .drop(["_xy", "_yy"])
        .drop_nulls(subset=BASE_FEATURES + ["rolling_beta_qqq", "resid_fwd_15m"])
        .sort(["timestamp_1m", "symbol"])
    )
    return panel


def print_dev_residual_ic_report(panel: pl.DataFrame) -> None:
    """Evaluate Dev-only (first 80% of trading days) pooled Spearman IC on QQQ-hedged residuals."""
    days = panel["trade_date"].unique().sort()
    cutoff = days[int(len(days) * 0.80) - 1]
    dev = panel.filter(pl.col("trade_date") <= cutoff)

    test_feats = [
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
        "rel_ofi_vs_qqq_1m",
        "rel_sflow_vs_qqq_1m",
        "resid_ret_1m",
        "resid_ret_5m",
    ]

    print(
        f"\n=== DEV-ONLY BETA-NEUTRAL RESIDUAL SPEARMAN IC ({len(dev):,} symbol-bars, "
        f"{dev['trade_date'].min()} -> {dev['trade_date'].max()}) ==="
    )
    print(f"{'Feature':28s} | {'resid_1m':>9s} | {'resid_5m':>9s} | {'resid_15m':>9s}")
    print("-" * 65)
    for feat in test_feats:
        x = dev[feat].to_numpy()
        vals = [
            f"{spearmanr(x, dev[f'resid_fwd_{h}m'].to_numpy()).statistic:+9.4f}"
            for h in HORIZONS_MIN
        ]
        print(f"{feat:28s} | " + " | ".join(vals))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build multi-ticker QQQ-hedged mega-cap TBBO residual panel."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["QQQ", "MSFT", "AAPL", "AMZN", "META", "GOOGL"],
        help="Symbols to include (must include QQQ as benchmark).",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=6,
        help="Number of most recent monthly chunks to pull (1..12, ending 2026-08-01).",
    )
    parser.add_argument(
        "--max-budget",
        type=float,
        default=45.0,
        help="Hard USD safety limit before any Databento download proceeds.",
    )
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")
    parser.add_argument(
        "--rebuild-bars",
        action="store_true",
        help="Re-aggregate 1m bars from local .dbn.zst caches.",
    )
    args = parser.parse_args()

    symbols = [s.upper() for s in args.symbols]
    if "QQQ" not in symbols:
        symbols = ["QQQ"] + symbols
    if len(symbols) < 3:
        raise ValueError("Provide QQQ plus at least 2 mega-cap stocks.")

    chunks = MONTHLY_CHUNKS[-args.months :]
    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError("DATABENTO_API_KEY not found in .env")
    client = db.Historical(api_key)

    preflight_basket_download(
        client=client,
        symbols=symbols,
        chunks=chunks,
        max_budget=args.max_budget,
        auto_confirm=args.yes,
    )

    qqq_bars = load_or_build_symbol_bars(client, "QQQ", chunks, rebuild_bars=args.rebuild_bars)
    qqq_feat = engineer_single_symbol_features(qqq_bars)

    stock_frames: List[pl.DataFrame] = []
    for sym in [s for s in symbols if s != "QQQ"]:
        s_bars = load_or_build_symbol_bars(client, sym, chunks, rebuild_bars=args.rebuild_bars)
        stock_frames.append(engineer_single_symbol_features(s_bars))

    panel = build_beta_neutral_panel(stock_frames, qqq_feat)
    panel.write_parquet(BASKET_DATASET_PATH)

    print(f"\nSaved beta-neutral basket panel -> {BASKET_DATASET_PATH}")
    print(
        f"Rows: {len(panel):,} | Stocks: {panel['symbol'].unique().sort().to_list()} | "
        f"Days: {panel['trade_date'].n_unique()} ({panel['trade_date'].min()} -> {panel['trade_date'].max()})"
    )
    print(f"Median rolling beta vs QQQ: {panel['rolling_beta_qqq'].median():.3f}")
    print_dev_residual_ic_report(panel)


if __name__ == "__main__":
    main()
