"""Central configuration for XNAS.ITCH TBBO microstructure pipeline, training, and backtesting."""

from pathlib import Path

# --- Directory & Artifact Paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_TBBO_DIR = DATA_DIR / "raw_tbbo"
BARS_1M_DIR = DATA_DIR / "bars_1m"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

for _d in (DATA_DIR, RAW_TBBO_DIR, BARS_1M_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Saved separately from prior OPRA artifacts so both pipelines remain comparable
DATASET_PATH = DATA_DIR / "msft_tbbo_training_data.parquet"
OOS_MODEL_PATH = MODELS_DIR / "microstructure_model_oos.json"
LIVE_MODEL_PATH = MODELS_DIR / "microstructure_model_full.json"
TEARSHEET_PATH = OUTPUTS_DIR / "oos_tearsheet_tbbo.png"

# --- Instrument & Databento Feed Settings ---
SYMBOL = "MSFT"
MARKET_TZ = "America/New_York"
DATABENTO_DATASET = "XNAS.ITCH"
DATABENTO_SCHEMA = "tbbo"

# 12 continuous monthly chunks (2025-08-01 -> 2026-08-01, ~251 trading days)
MONTHLY_CHUNKS = [
    {"start": "2025-08-01", "end": "2025-09-01", "label": "2025-08"},
    {"start": "2025-09-01", "end": "2025-10-01", "label": "2025-09"},
    {"start": "2025-10-01", "end": "2025-11-01", "label": "2025-10"},
    {"start": "2025-11-01", "end": "2025-12-01", "label": "2025-11"},
    {"start": "2025-12-01", "end": "2026-01-01", "label": "2025-12"},
    {"start": "2026-01-01", "end": "2026-02-01", "label": "2026-01"},
    {"start": "2026-02-01", "end": "2026-03-01", "label": "2026-02"},
    {"start": "2026-03-01", "end": "2026-04-01", "label": "2026-03"},
    {"start": "2026-04-01", "end": "2026-05-01", "label": "2026-04"},
    {"start": "2026-05-01", "end": "2026-06-01", "label": "2026-05"},
    {"start": "2026-06-01", "end": "2026-07-01", "label": "2026-06"},
    {"start": "2026-07-01", "end": "2026-08-01", "label": "2026-07"},
]

# --- Feature Engineering & Target Parameters ---
ROLLING_WINDOW = 30
HORIZON_MINUTES = 15
TRAILING_STOP_PCT = 0.005  # 50 bps trailing stop

# 15 IBKR L1-compatible microstructure + price-action features
# (`l1_count_imbalance` and `mins_since_open_norm` are also saved in the Parquet for ablations)
FEATURE_COLS = [
    "signed_flow_imb_1m",
    "signed_flow_imb_5m",
    "signed_flow_shock",
    "ofi_norm_1m",
    "ofi_norm_5m",
    "ofi_shock",
    "microprice_div_bps",
    "l1_depth_imbalance",
    "spread_bps",
    "inside_spread_vol_share",
    "dollar_vol_shock",
    "eq_ret_1m",
    "eq_ret_5m",
    "eq_realized_vol_15m",
    "eq_dist_vwap",
]

TARGET_COL = "Realized_Target_EV"
EXIT_OFFSET_COL = "Exit_Offset_Bars"

# --- Validation & Model Hyperparameters ---
TRAIN_SPLIT = 0.80  # ~201 dev days / ~50 continuous holdout OOS days
CV_SPLITS = 5
PURGE_BARS = HORIZON_MINUTES

XGB_PARAMS = {
    "n_estimators": 250,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 200,  # Scaled for ~69k dev bars to prevent micro-leaf noise
    "reg_lambda": 15.0,
    "reg_alpha": 0.0,         # Keep at 0.0 for decimal-return targets
    "objective": "reg:pseudohubererror",
    "huber_slope": 0.005,     # 50 bps scale
    "random_state": 42,
    "n_jobs": -1,
}

# --- Backtest & Execution Parameters ---
ROUND_TRIP_FRICTION = 0.0005  # 5 bps round-trip friction
MIN_EDGE_BUFFER = 0.0001      # 1 bp safety buffer above friction
MAX_ALLOCATION = 0.15         # 15% max equity allocation per trade
KELLY_FRACTION = 0.25         # Quarter-Kelly sizing multiplier

# --- IBKR Paper / Live Defaults ---
IBKR_HOST = "127.0.0.1"
IBKR_PORT = 7497
IBKR_CLIENT_ID = 101
