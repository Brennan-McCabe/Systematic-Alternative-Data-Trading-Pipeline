"""Centralized configuration for paths, regimes, features, and risk controls."""

from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

DATASET_PATH = DATA_DIR / "xgboost_training_data.parquet"
OOS_MODEL_PATH = MODELS_DIR / "options_flow_model_oos.json"
LIVE_MODEL_PATH = MODELS_DIR / "options_flow_model_full.json"
LOG_FILE = ROOT_DIR / "execution_log.csv"
TEARSHEET_PATH = OUTPUTS_DIR / "oos_tearsheet.png"

for _dir in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# DATA & REGIME DEFINITIONS
# ==========================================
SYMBOL = "MSFT"
MARKET_TZ = "America/New_York"

# NOTE: If reusing an existing cached data/MSFT_macro_shock_opra.parquet pulled
# for 2026 dates, either revert macro_shock dates to match your cache or delete
# that cache file before re-running options_pipeline.py.
REGIMES = [
    {"start": "2022-10-10", "end": "2022-10-15", "label": "bear_grind"},
    {"start": "2023-08-14", "end": "2023-08-19", "label": "flat_baseline"},
    {"start": "2024-01-22", "end": "2024-01-27", "label": "bull_meltup"},
    {"start": "2024-08-01", "end": "2024-08-07", "label": "macro_shock"},
]

# ==========================================
# FEATURE SET & TARGET PARAMETERS
# ==========================================
HORIZON_MINUTES = 15
TRAILING_STOP_PCT = 0.005  # 0.5% trailing stop
ROLLING_WINDOW = 30        # 30-minute intraday baseline window

FEATURE_COLS = [
    # Options microstructure (derived from OPRA trades tape)
    "opt_put_call_ratio",
    "opt_call_shock",
    "opt_put_shock",
    "opt_net_prem_imbalance",
    "opt_prem_shock",
    "opt_short_dte_share",
    "opt_otm_call_share",
    # Intraday equity context
    "eq_ret_1m",
    "eq_ret_5m",
    "eq_realized_vol_15m",
    "eq_dist_vwap",
    "mins_since_open_norm",
]

TARGET_COL = "Realized_Target_EV"
EXIT_OFFSET_COL = "Exit_Offset_Bars"

# ==========================================
# MODELING & VALIDATION PARAMETERS
# ==========================================
TRAIN_SPLIT = 0.80
CV_SPLITS = 5
PURGE_BARS = HORIZON_MINUTES  # Prevents 15m forward labels leaking across folds

XGB_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": -1,
}

# ==========================================
# EXECUTION & RISK PARAMETERS
# ==========================================
CONFIDENCE_THRESHOLD = 0.0010  # 10 bps predicted EV required to enter
FRICTION_BPS = 0.0005          # 5 bps default round-trip slippage/commission
FRICTION_SWEEP_BPS = [0.0, 0.0002, 0.0005, 0.0010]

# Conservative single-name exposure caps
BASE_ALLOCATION = 0.05         # 5% equity at threshold conviction
MAX_ALLOCATION = 0.15          # 15% hard cap per position
MIN_COOLDOWN_SECONDS = 60      # Secondary throttle alongside open-position check
