"""Async IBKR order-routing and Alpaca market-data bridge.

Fixes over legacy prototype:
  - Loads frozen pre-trained XGBoost artifact (zero in-sample refitting).
  - Assigns explicit IBKR parent.orderId before attaching child trailing stop.
  - Enforces real open-position and open-order checks (prevents stacked positions).
  - Fails safely when live quote is unavailable (removes hardcoded price fallback).
  - Separates OOS replay mode (`--mode replay`) from live stream mode (`--mode live`).
"""

import argparse
import asyncio
import csv
import logging
import math
import os
import threading
from collections import deque
from datetime import datetime

import numpy as np
import polars as pl
import xgboost as xgb
from alpaca.data.live import StockDataStream
from dotenv import load_dotenv
from ib_async import IB, MarketOrder, Order, Stock

from src.config import (
    BASE_ALLOCATION,
    CONFIDENCE_THRESHOLD,
    DATASET_PATH,
    FEATURE_COLS,
    LIVE_MODEL_PATH,
    LOG_FILE,
    MAX_ALLOCATION,
    MIN_COOLDOWN_SECONDS,
    OOS_MODEL_PATH,
    SYMBOL,
    TRAILING_STOP_PCT,
    TRAIN_SPLIT,
)

logging.getLogger("ib_async").setLevel(logging.CRITICAL)

load_dotenv()
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

ib: IB | None = None
alpaca_stream: StockDataStream | None = None
model = xgb.XGBRegressor()
in_cooldown = False
live_bar_buffer: deque = deque(maxlen=60)


def on_broker_error(reqId, errorCode, errorString, contract) -> None:
    ignored_codes = {10089, 2109, 10349}
    if errorCode not in ignored_codes:
        print(f"[BROKER] Code {errorCode}: {errorString}")


def on_order_cancel(trade) -> None:
    print(f"[EXECUTION CANCELLED] Order {trade.order.orderId} rejected/cancelled.")


def initialize_logger() -> None:
    if not LOG_FILE.exists():
        with open(LOG_FILE, mode="w", newline="") as f:
            csv.writer(f).writerow(
                ["Timestamp", "Symbol", "Predicted_EV", "Allocation_Pct", "Shares", "Entry_Price", "Parent_Order_ID"]
            )
        print(f"[SYSTEM] Initialized execution log at: {LOG_FILE}")


def has_active_exposure(symbol: str) -> bool:
    """Checks IBKR positions and working orders to prevent overlapping leverage."""
    if ib is None:
        return True
    for pos in ib.positions():
        if pos.contract.symbol == symbol and abs(pos.position) > 0:
            return True
    for trade in ib.openTrades():
        if trade.contract.symbol == symbol and trade.isActive():
            return True
    return False


def get_available_equity() -> float:
    if ib is None:
        return 0.0
    for tag in ("NetLiquidation", "AvailableFunds", "BuyingPower"):
        for item in ib.accountValues():
            if item.tag == tag and item.currency == "USD":
                try:
                    val = float(item.value)
                    if val > 0:
                        return val
                except ValueError:
                    continue
    return 0.0


async def _cooldown_task() -> None:
    global in_cooldown
    await asyncio.sleep(MIN_COOLDOWN_SECONDS)
    in_cooldown = False


async def execute_trade(predicted_ev: float) -> None:
    global in_cooldown

    if ib is None or not ib.isConnected():
        return
    if in_cooldown or has_active_exposure(SYMBOL):
        return

    equity = get_available_equity()
    if equity <= 0:
        print("[EXECUTION ERROR] Account equity unavailable; order bypassed.")
        return

    allocation_pct = min(MAX_ALLOCATION, BASE_ALLOCATION * (predicted_ev / CONFIDENCE_THRESHOLD))
    capital_to_deploy = equity * allocation_pct

    contract = Stock(SYMBOL, "SMART", "USD")
    await ib.qualifyContractsAsync(contract)
    tickers = await ib.reqTickersAsync(contract)

    current_price = tickers[0].marketPrice() if tickers else float("nan")
    if math.isnan(current_price) or current_price <= 0:
        current_price = tickers[0].close if tickers else float("nan")
    if math.isnan(current_price) or current_price <= 0:
        print("[EXECUTION WARNING] Valid live quote unavailable; bypassing order safely.")
        return

    shares_to_buy = int(capital_to_deploy // current_price)
    if shares_to_buy <= 0:
        print("[EXECUTION WARNING] Allocated capital below 1 share; order bypassed.")
        return

    # Explicitly allocate parent orderId before linking the child trailing stop
    parent_id = ib.client.getReqId()
    parent = MarketOrder("BUY", shares_to_buy, orderId=parent_id, transmit=False)
    stop = Order(
        orderId=ib.client.getReqId(),
        action="SELL",
        orderType="TRAIL",
        totalQuantity=shares_to_buy,
        trailingPercent=TRAILING_STOP_PCT * 100.0,  # IBKR expects 0.5 for 0.5%
        parentId=parent_id,
        tif="GTC",
        transmit=True,
    )

    print(
        f"[EXECUTION] BUY {shares_to_buy} {SYMBOL} @ ~${current_price:.2f} | "
        f"Pred EV: {predicted_ev*100:.3f}% | Alloc: {allocation_pct*100:.1f}% | "
        f"Trail Stop: {TRAILING_STOP_PCT*100:.2f}%"
    )
    ib.placeOrder(contract, parent)
    ib.placeOrder(contract, stop)

    with open(LOG_FILE, mode="a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            SYMBOL,
            f"{predicted_ev*100:.4f}%",
            f"{allocation_pct*100:.2f}%",
            shares_to_buy,
            f"{current_price:.2f}",
            parent_id,
        ])

    in_cooldown = True
    asyncio.create_task(_cooldown_task())


async def alpaca_bar_handler(bar) -> None:
    live_bar_buffer.append({
        "timestamp": bar.timestamp,
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
    })
    print(f"[ALPACA BAR] {SYMBOL} | Close: ${bar.close:.2f} | Vol: {bar.volume} | Buffer: {len(live_bar_buffer)}")


async def start_alpaca_stream() -> None:
    global alpaca_stream
    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        print("[ALPACA] API keys not configured; skipping live equity stream.")
        return

    alpaca_stream = StockDataStream(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    alpaca_stream.subscribe_bars(alpaca_bar_handler, SYMBOL)

    thread = threading.Thread(target=alpaca_stream.run, daemon=True)
    thread.start()
    while thread.is_alive():
        await asyncio.sleep(1)


async def start_oos_replay_stream(delay_seconds: float = 0.25) -> None:
    """Replays strictly the unseen out-of-sample holdout slice using frozen OOS model."""
    if not OOS_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing frozen OOS model at {OOS_MODEL_PATH}. Run model_training.py first.")

    model.load_model(OOS_MODEL_PATH)
    df = pl.read_parquet(DATASET_PATH).sort("timestamp_1m")
    split_idx = int(len(df) * TRAIN_SPLIT)
    oos_df = df.slice(split_idx)

    print(f"[REPLAY] Loaded frozen OOS model. Streaming {len(oos_df):,} unseen holdout bars...")
    for row in oos_df.iter_rows(named=True):
        X_row = np.array([[row[col] for col in FEATURE_COLS]], dtype=np.float64)
        pred_ev = float(model.predict(X_row)[0])

        if pred_ev >= CONFIDENCE_THRESHOLD:
            await execute_trade(pred_ev)
        await asyncio.sleep(delay_seconds)


async def main(mode: str, port: int) -> None:
    global ib
    initialize_logger()

    ib = IB()
    ib.errorEvent += on_broker_error
    ib.cancelOrderEvent += on_order_cancel

    try:
        await ib.connectAsync("127.0.0.1", port, clientId=1)
        accounts = ib.managedAccounts()
        account_id = accounts[0] if accounts else ""
        ib.client.reqAccountUpdates(True, account_id)
        print(f"[BROKER] Connected to IBKR on port {port} (Account: {account_id})")
        await asyncio.sleep(2)
    except Exception as exc:
        print(f"[BROKER ERROR] Connection failed: {exc}")
        return

    if mode == "replay":
        await start_oos_replay_stream()
    else:
        if not LIVE_MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing live model at {LIVE_MODEL_PATH}. Run model_training.py first.")
        model.load_model(LIVE_MODEL_PATH)
        print("[LIVE] Loaded full production model. Streaming Alpaca bars (wire live OPRA feed to trigger inference).")
        await start_alpaca_stream()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Systematic Options-Flow Execution Engine")
    parser.add_argument("--mode", choices=["replay", "live"], default="replay")
    parser.add_argument("--port", type=int, default=4002, help="IBKR Gateway paper port (4002) or live (4001)")
    args = parser.parse_args()

    try:
        asyncio.run(main(mode=args.mode, port=args.port))
    except KeyboardInterrupt:
        print("\n[SYSTEM] Shutdown requested.")
        if ib is not None and ib.isConnected():
            ib.disconnect()
        print("[SYSTEM] Disconnected cleanly.")
