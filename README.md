# BTC Direction Trader

Paper trading system for BTC direction prediction on Polymarket markets.

## Overview

This system predicts BTC price direction over 5-minute horizons and automatically scans Polymarket for BTC-related binary markets with positive edge. It runs multiple trading strategies and logs paper trades with PnL tracking.

## Architecture

```
��─────────────────��     ��──────────────────��     ��────────────────────��
│  Binance Feed   │────��│ Direction Predict│────��│  Trading Loop      │
│  (Price, Klines,│     │  (ML Models)     │     │  (Strategies,      │
│   Order Book)   │     │                  │     │   Paper Trading)   │
��─────────────────��     └──────────────────��     └────────────────────��
                                                          │
                                                          ��
                                                 ��────────────────────��
                                                 │  Polymarket APIs   │
                                                 │  (Gamma + CLOB)    │
                                                 └────────────────────��
```

## Components

### 1. Binance Feed (`src/binance_feed.py`)
- Real-time BTCUSDT price via REST API
- 1-minute klines with 30-day history pagination
- Order book depth (bids/asks)
- Order book imbalance calculation

### 2. Direction Predictor (`src/direction_predictor.py`)
**Features (from 1m klines + order book):**
- RSI (7, 14, 21 periods)
- MACD (12, 26, 9)
- Bollinger Bands (20, 2σ)
- VWAP deviation
- Volume delta (buy - sell volume)
- Volume ratios and moving averages
- Volatility (5m, 15m, 30m)
- Price position in recent ranges
- Momentum (3, 5, 10 periods)
- Order book imbalance
- Time features (hour, minute, day of week)

**Models:**
- Logistic Regression (baseline, best Sharpe: ~7.94)
- Random Forest (200 trees, depth 15)
- XGBoost (200 estimators, depth 6)
- Weighted Ensemble (by validation Sharpe)

**Target:** 5-minute direction (Up/Down/Flat with ±0.05% threshold)

### 3. Polymarket Paper Trader (`src/polymarket_trader.py`)
- **Gamma API:** Market discovery, filtering, metadata
- **CLOB API:** Order book fetching, mid price, spread calculation
- Filters: BTC markets, spread < 5%, expiry > 1 hour
- Paper trade logging to `data/paper_trades.jsonl`
- PnL tracking on market resolution

### 4. Strategies (`src/strategies.py`)
1. **EdgeOnly:** Bet when edge > 50 bps
2. **DirectionConfirmed:** Edge > 50 bps + predictor confirms direction
3. **KellyQuarter:** 25% Kelly fraction sizing
4. **MomentumEdge:** Edge > 50 bps + 5m candle momentum confirmation
5. **ContraMarket:** Edge > 200 bps against market consensus
6. **EnsembleOnly:** All models agree on direction (edge > 0)

### 5. Trading Loop (`scripts/trading_loop.py`)
- Runs every 5 minutes (configurable)
- Fetches BTC price → predicts direction → scans markets → places trades
- Updates PnL every hour
- Graceful shutdown on SIGINT/SIGTERM
- Structured logging to `logs/trading_loop.log` and console

## Installation

### Option 1: Local Development
```bash
pip install -r requirements.txt
```

### Option 2: Docker (Recommended for Production)
```bash
# Build the image
docker build -t btc-direction-trader .

# Run in dry-run mode (safe, no trades written)
docker run --rm btc-direction-trader --dry-run --once

# Run live paper trading with persistent volumes
docker-compose up -d

# View logs
docker-compose logs -f btc-trader

# Run backtest
docker-compose --profile tools run btc-backtest python scripts/backtest_strategies.py --days 7

# View trades
docker-compose --profile tools run btc-view-trades
```

**Requirements:**
- Python 3.11+ (for local installation)
- Docker & Docker Compose (for containerized deployment)
- requests, pandas, numpy, scipy
- scikit-learn, xgboost, joblib
- pytest (for tests)

**Requirements:**
- Python 3.11+
- requests, pandas, numpy, scipy
- scikit-learn, xgboost, joblib
- pytest (for tests)

## Usage

### Run the trading loop
```bash
python3 scripts/trading_loop.py
```

### Train the direction predictor
```bash
python3 src/direction_predictor.py
```
This fetches 30 days of 1m data from Binance, trains all models, evaluates, and saves the best to `models/direction_model.pkl`.

### Run tests
```bash
# Fast tests (unit tests, ~5 seconds)
python3 -m pytest tests/ -v -k "not test_train_all_models and not test_save_and_load_model and not test_predict_live"

# Full tests including model training (~3 minutes)
python3 -m pytest tests/ -v
```

## Data Files

| File | Description |
|------|-------------|
| `models/direction_model.pkl` | Trained predictor (Logistic Regression, Sharpe ~7.94) |
| `data/paper_trades.jsonl` | Paper trade log (one JSON per line) |
| `data/strategy_comparison.json` | Strategy performance history |
| `logs/trading_loop.log` | Trading loop execution log |

## Configuration

All parameters are centralized in `config.yaml`:

```yaml
trading:
  scan_interval_seconds: 300        # 5 minutes between market scans
  pnl_update_interval_seconds: 3600 # 1 hour between PnL updates
  min_edge_bps: 50.0                # Minimum edge in basis points
  base_trade_size: 100.0            # Base trade size in USD
  max_trades_per_cycle: 3           # Max trades per scan cycle
```

These can be overridden via CLI arguments:
```bash
python3 scripts/trading_loop.py --scan-interval 60 --once --dry-run
```

See `config.yaml` for complete configuration including model hyperparameters, strategy settings, and Polymarket filters.

## Strategy Comparison

The system tracks all 6 strategies simultaneously. Results are saved to `data/strategy_comparison.json` with:
- Signal count per strategy
- Total/average edge (bps)
- Total position size
- Individual trade details

## Paper Trade Format

Each line in `data/paper_trades.jsonl`:
```json
{
  "timestamp": "2026-08-14T12:00:00.000000",
  "market_id": "0x123...",
  "market_question": "Will BTC be above $65,000 on Aug 15?",
  "side": "YES",
  "price": 0.52,
  "size": 100.0,
  "edge_bps": 75.5,
  "model": "logistic",
  "strategy": "DirectionConfirmed",
  "status": "OPEN",
  "pnl": 0.0
}
```

## PnL Calculation

- **Entry:** Buy at market price (e.g., 0.52 for YES)
- **Resolution:** Market resolves to 1.0 (win) or 0.0 (lose)
- **PnL:** `(resolved_price - entry_price) * size`
  - Win: `(1.0 - 0.52) * 100 = $48`
  - Loss: `(0.0 - 0.52) * 100 = -$52`

## Disclaimer

**This is a paper trading system for research and educational purposes only.** It does not execute real trades or connect to any wallet. Past performance does not guarantee future results. Cryptocurrency trading involves substantial risk.

## License

MIT License - See LICENSE file for details.