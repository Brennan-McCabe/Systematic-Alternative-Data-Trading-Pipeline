# Intraday Equity Microstructure & Beta-Neutral Order Flow Pipeline

An empirical quantitative research pipeline ingesting nanosecond-level **Databento** tick data (`OPRA.PILLAR` and `XNAS.ITCH` TBBO) in **Polars**, evaluating short-horizon alpha across **XGBoost** (`reg:pseudohubererror`) and **Ridge** baselines under leak-free walk-forward validation, and auditing execution feasibility against realized bid-ask spreads.

## Research Evolution & Core Empirical Findings

Rather than curve-fitting a single backtest, this repository documents a three-phase progression—from unsigned options flow to single-stock Level-1 microstructure to a `QQQ`-hedged mega-cap cross-sectional basket—keeping every negative and positive result intact.

### Phase 1: Unsigned Options Flow Ablation (`OPRA.PILLAR` `trades`)
* **Setup:** 19 trading days across 4 volatility regimes on `MSFT` options paired with 1-minute equity bars.
* **Finding:** Unsigned options volume/premium features contributed **<10%** (`9.59%` OOS / `10.28%` full) of XGBoost total loss reduction, while equity volatility, VWAP distance, and intraday clock features absorbed `86–88%`.
* **Data Economics:** Pre-flight Databento pricing showed signed options NBBO (`OPRA.PILLAR` `tcbbo`) costs **`$195.59/GB`** (`35×` higher per MB than `XNAS.ITCH` equity `tbbo` at `$5.59/GB`), and filtering to near-term ATM contracts (`DTE <= 30`, `±10%` spot) discarded `71.6%` of dollar premium while retaining `69.5%` of billable print volume.

### Phase 2: Single-Stock Equity Microstructure (`XNAS.ITCH` `tbbo` — `MSFT`)
* **Setup:** 12 continuous months (`2025-08-01` → `2026-07-31`, **251 trading days**, **33.93M** raw ticks → **86,527** RTH 1-minute bars; 80/20 split with a 50-day holdout OOS).
* **15-Minute Directional Verdict:** Single-name directional forecasting on 15-minute trailing-stop returns failed to beat a zero baseline (`XGBoost` 5-fold CV Mean IC `-0.0206`; `Ridge` `-0.0344`, negative in `5/5` folds) due to market-beta dominance and monotonic volatility shifts across folds.
* **Sub-Minute Midprice Discovery (`911,802` Dev 5-second bars):** Switching from bar-averaged `.mean()` features and last-trade `close` (Roll bid-ask bounce) to end-of-bar `.last()` L1 snapshots and midprice-to-midprice returns exposed strong short-horizon order-book impact obeying a clean $1/\sqrt{k}$ permanent-impact decay law:
  * `l1_count_imbalance`: **`+0.1391`** IC at `5s` ($t = +132.9$) → **`+0.0399`** at `60s` ($t = +11.0$)
  * `l1_depth_imbalance`: **`+0.1034`** IC at `5s` ($t = +98.7$) → **`+0.0292`** at `60s` ($t = +8.0$)
  * `microprice_div_bps`: **`+0.0922`** IC at `5s` ($t = +88.0$) → **`+0.0263`** at `60s` ($t = +7.2$)
  * `signed_flow_imb_5s`: **`+0.0820`** IC at `5s` ($t = +78.3$) → **`+0.0243`** at `60s` ($t = +6.7$)

### Phase 3: Beta-Neutral Mega-Cap Cross-Sectional Basket (`AAPL`, `AMZN`, `GOOGL`, `META`, `MSFT` vs. `QQQ`)
* **Setup:** 6 continuous months (`2026-02-03` → `2026-07-31`, **124 trading days**, **214,520** symbol-bars; 99 Dev days / 25 untouched holdout OOS days). Each stock's forward midprice return is hedged using a strictly causal 390-bar rolling OLS beta against `QQQ`, and end-of-bar L1 features are cross-sectionally demeaned at every minute.
* **Validation:** Expanding-window 5-fold CV grouped strictly by trading date so all 5 stocks on the same timestamp stay together.
* **OOS Backtest (`2026-06-26` → `2026-07-31`):** Non-overlapping dollar-neutral Long Top-1 / Short Bottom-1 strategy gated on Dev-calibrated predicted spread quantiles (`Top 10%` at `1m`, `Top 20%` at `5m`/`15m`).

| Horizon | Model | 5-Fold Dev CV Mean IC (Pos Folds) | Holdout OOS IC | OOS Midprice Net Ret (Sharpe / MaxDD) | Avg Gross Trade (Mid) | OOS Crossing Live Spread |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1m`** | **XGBoost** | `+0.0409` (`5/5`) | **`+0.0334`** | **`+2.75%`** (`+5.23` / `-1.87%`) | `+0.20 bps` (`1,382` trades) | `-23.84%` (`-1.97 bps`/tr) |
| **`1m`** | **Ridge** | `+0.0423` (`5/5`) | **`+0.0269`** | **`+2.79%`** (`+5.88` / `-1.73%`) | `+0.25 bps` (`1,107` trades) | `-16.69%` (`-1.65 bps`/tr) |
| **`5m`** | **XGBoost** | `+0.0145` (`5/5`) | `+0.0220` | `-0.70%` (`-0.62` / `-5.56%`) | `-0.07 bps` (`870` trades) | `-17.10%` (`-2.15 bps`/tr) |
| **`5m`** | **Ridge** | `+0.0151` (`5/5`) | `+0.0081` | **`+4.16%`** (`+4.24` / `-2.22%`) | `+0.42 bps` (`980` trades) | `-16.28%` (`-1.81 bps`/tr) |
| **`15m`** | **XGBoost** | `+0.0081` (`3/5`) | `+0.0129` | `+0.39%` (`+0.45` / `-3.02%`) | `+0.12 bps` (`384` trades) | `-7.88%` (`-2.11 bps`/tr) |
| **`15m`** | **Ridge** | `+0.0017` (`3/5`) | `+0.0275` | **`+1.91%`** (`+1.80` / `-3.04%`) | `+0.43 bps` (`461` trades) | `-9.43%` (`-2.13 bps`/tr) |

### Key Takeaways
1. **Market-neutralization unlocks persistent linear alpha:** Removing `QQQ` beta and preserving end-of-bar L1 queue/flow snapshots flipped CV Rank IC from negative (single-stock) to **`+0.0409–0.0423`** across `5/5` folds at `1m`, transferring directly out-of-sample (`+5.23` to `+5.88` midprice Sharpe).
2. **Simpler linear models beat trees at longer horizons:** At `5m` and `15m`, unsigned volatility and spread features (`eq_realized_vol_15m` + `spread_bps`) absorbed `26.1%` and `39.3%` of XGBoost total gain, whereas Ridge stayed anchored to directional signals and delivered `+4.24` (`5m`) and `+1.80` (`15m`) midprice Sharpe.
3. **The spread barrier defines live viability:** High-conviction entries selectively fire during wider-spread minutes (`1.90–2.56 bps` realized round-trip spread vs. `+0.25–0.43 bps` gross midprice edge). Aggressive taker execution is structurally unprofitable at `1–15m`; monetizing this alpha requires passive/midpoint execution (`MIDPRICE` / limit-order skew) or lower-turnover hysteresis rebalancing.
# Intraday Equity Microstructure & Beta-Neutral Order Flow Pipeline

An empirical quantitative research pipeline ingesting nanosecond-level **Databento** tick data (`OPRA.PILLAR` and `XNAS.ITCH` TBBO) in **Polars**, evaluating short-horizon alpha across **XGBoost** (`reg:pseudohubererror`) and **Ridge** baselines under leak-free walk-forward validation, and auditing execution feasibility against realized bid-ask spreads.

## Research Evolution & Core Empirical Findings

Rather than curve-fitting a single backtest, this repository documents a three-phase progression—from unsigned options flow to single-stock Level-1 microstructure to a `QQQ`-hedged mega-cap cross-sectional basket—keeping every negative and positive result intact.

### Phase 1: Unsigned Options Flow Ablation (`OPRA.PILLAR` `trades`)
* **Setup:** 19 trading days across 4 volatility regimes on `MSFT` options paired with 1-minute equity bars.
* **Finding:** Unsigned options volume/premium features contributed **<10%** (`9.59%` OOS / `10.28%` full) of XGBoost total loss reduction, while equity volatility, VWAP distance, and intraday clock features absorbed `86–88%`.
* **Data Economics:** Pre-flight Databento pricing showed signed options NBBO (`OPRA.PILLAR` `tcbbo`) costs **`$195.59/GB`** (`35×` higher per MB than `XNAS.ITCH` equity `tbbo` at `$5.59/GB`), and filtering to near-term ATM contracts (`DTE <= 30`, `±10%` spot) discarded `71.6%` of dollar premium while retaining `69.5%` of billable print volume.

### Phase 2: Single-Stock Equity Microstructure (`XNAS.ITCH` `tbbo` — `MSFT`)
* **Setup:** 12 continuous months (`2025-08-01` → `2026-07-31`, **251 trading days**, **33.93M** raw ticks → **86,527** RTH 1-minute bars; 80/20 split with a 50-day holdout OOS).
* **15-Minute Directional Verdict:** Single-name directional forecasting on 15-minute trailing-stop returns failed to beat a zero baseline (`XGBoost` 5-fold CV Mean IC `-0.0206`; `Ridge` `-0.0344`, negative in `5/5` folds) due to market-beta dominance and monotonic volatility shifts across folds.
* **Sub-Minute Midprice Discovery (`911,802` Dev 5-second bars):** Switching from bar-averaged `.mean()` features and last-trade `close` (Roll bid-ask bounce) to end-of-bar `.last()` L1 snapshots and midprice-to-midprice returns exposed strong short-horizon order-book impact obeying a clean $1/\sqrt{k}$ permanent-impact decay law:
  * `l1_count_imbalance`: **`+0.1391`** IC at `5s` ($t = +132.9$) → **`+0.0399`** at `60s` ($t = +11.0$)
  * `l1_depth_imbalance`: **`+0.1034`** IC at `5s` ($t = +98.7$) → **`+0.0292`** at `60s` ($t = +8.0$)
  * `microprice_div_bps`: **`+0.0922`** IC at `5s` ($t = +88.0$) → **`+0.0263`** at `60s` ($t = +7.2$)
  * `signed_flow_imb_5s`: **`+0.0820`** IC at `5s` ($t = +78.3$) → **`+0.0243`** at `60s` ($t = +6.7$)

### Phase 3: Beta-Neutral Mega-Cap Cross-Sectional Basket (`AAPL`, `AMZN`, `GOOGL`, `META`, `MSFT` vs. `QQQ`)
* **Setup:** 6 continuous months (`2026-02-03` → `2026-07-31`, **124 trading days**, **214,520** symbol-bars; 99 Dev days / 25 untouched holdout OOS days). Each stock's forward midprice return is hedged using a strictly causal 390-bar rolling OLS beta against `QQQ`, and end-of-bar L1 features are cross-sectionally demeaned at every minute.
* **Validation:** Expanding-window 5-fold CV grouped strictly by trading date so all 5 stocks on the same timestamp stay together.
* **OOS Backtest (`2026-06-26` → `2026-07-31`):** Non-overlapping dollar-neutral Long Top-1 / Short Bottom-1 strategy gated on Dev-calibrated predicted spread quantiles (`Top 10%` at `1m`, `Top 20%` at `5m`/`15m`).

| Horizon | Model | 5-Fold Dev CV Mean IC (Pos Folds) | Holdout OOS IC | OOS Midprice Net Ret (Sharpe / MaxDD) | Avg Gross Trade (Mid) | OOS Crossing Live Spread |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1m`** | **XGBoost** | `+0.0409` (`5/5`) | **`+0.0334`** | **`+2.75%`** (`+5.23` / `-1.87%`) | `+0.20 bps` (`1,382` trades) | `-23.84%` (`-1.97 bps`/tr) |
| **`1m`** | **Ridge** | `+0.0423` (`5/5`) | **`+0.0269`** | **`+2.79%`** (`+5.88` / `-1.73%`) | `+0.25 bps` (`1,107` trades) | `-16.69%` (`-1.65 bps`/tr) |
| **`5m`** | **XGBoost** | `+0.0145` (`5/5`) | `+0.0220` | `-0.70%` (`-0.62` / `-5.56%`) | `-0.07 bps` (`870` trades) | `-17.10%` (`-2.15 bps`/tr) |
| **`5m`** | **Ridge** | `+0.0151` (`5/5`) | `+0.0081` | **`+4.16%`** (`+4.24` / `-2.22%`) | `+0.42 bps` (`980` trades) | `-16.28%` (`-1.81 bps`/tr) |
| **`15m`** | **XGBoost** | `+0.0081` (`3/5`) | `+0.0129` | `+0.39%` (`+0.45` / `-3.02%`) | `+0.12 bps` (`384` trades) | `-7.88%` (`-2.11 bps`/tr) |
| **`15m`** | **Ridge** | `+0.0017` (`3/5`) | `+0.0275` | **`+1.91%`** (`+1.80` / `-3.04%`) | `+0.43 bps` (`461` trades) | `-9.43%` (`-2.13 bps`/tr) |

### Key Takeaways
1. **Market-neutralization unlocks persistent linear alpha:** Removing `QQQ` beta and preserving end-of-bar L1 queue/flow snapshots flipped CV Rank IC from negative (single-stock) to **`+0.0409–0.0423`** across `5/5` folds at `1m`, transferring directly out-of-sample (`+5.23` to `+5.88` midprice Sharpe).
2. **Simpler linear models beat trees at longer horizons:** At `5m` and `15m`, unsigned volatility and spread features (`eq_realized_vol_15m` + `spread_bps`) absorbed `26.1%` and `39.3%` of XGBoost total gain, whereas Ridge stayed anchored to directional signals and delivered `+4.24` (`5m`) and `+1.80` (`15m`) midprice Sharpe.
3. **The spread barrier defines live viability:** High-conviction entries selectively fire during wider-spread minutes (`1.90–2.56 bps` realized round-trip spread vs. `+0.25–0.43 bps` gross midprice edge). Aggressive taker execution is structurally unprofitable at `1–15m`; monetizing this alpha requires passive/midpoint execution (`MIDPRICE` / limit-order skew) or lower-turnover hysteresis rebalancing.

---

## Repository Structure
## Repository Structure

```text
├── src/
│   ├── config.py                    # Central paths, monthly date chunks, and model configs
│   ├── microstructure_pipeline.py   # Chunked monthly XNAS.ITCH TBBO ingestion & 1m aggregation
│   ├── model_training.py            # Single-stock MSFT purged 5-fold walk-forward CV
│   ├── backtest_engine.py           # Single-stock MSFT stateful OOS backtest & tearsheet
│   ├── ic_diagnostics.py            # Dev-only multi-horizon IC & sign-stability audit
│   ├── subminute_midprice_test.py   # 5s -> 300s midprice alpha decay & spread check
│   ├── basket_pipeline.py           # 6-ticker TBBO ingestion & causal QQQ residual panel
│   └── basket_model_backtest.py     # Date-grouped CV & dollar-neutral L/S friction sweep
├── models/                          # Saved leak-free XGBoost JSON artifacts
└── outputs/                         # OOS equity, drawdown, and normalized total-gain tearsheets
