# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- CHANGELOG.md for version history tracking

## [1.0.0] - 2026-08-17

### Added
- **Binance Feed** (`src/binance_feed.py`): Real-time BTC price, 1m klines (30 days), order book with imbalance calculation
- **Direction Predictor** (`src/direction_predictor.py`): 15+ technical features (RSI, MACD, Bollinger Bands, VWAP, order book imbalance, volume delta), 4 models (Logistic Regression, Random Forest, XGBoost, Ensemble), 5-minute direction prediction with ±0.05% threshold, backtest on 30 days of 1m data, Sharpe ratio optimization
- **Polymarket Paper Trader** (`src/polymarket_trader.py`): Gamma API and CLOB API integration, active BTC market detection (spread < 5%, expiry > 1h), edge calculation, paper trading with JSONL persistence, PnL tracking
- **Strategies** (`src/strategies.py`): 6 strategies (EdgeOnly, DirectionConfirmed, KellyQuarter, MomentumEdge, ContraMarket, EnsembleOnly), Kelly fraction sizing, ensemble agreement detection, strategy comparison reports
- **Trading Loop** (`scripts/trading_loop.py`): 5-minute cycle monitoring, real-time price fetch, direction prediction, market scanning, signal generation, paper trade logging, hourly PnL updates, graceful shutdown, structured logging
- **Configuration System** (`config.yaml`, `src/config.py`): Centralized YAML configuration with deep merge, all components configurable
- **Backtest Script** (`scripts/backtest_strategies.py`): Historical strategy simulation with simulated Polymarket markets, PnL/win rate/Sharpe/max drawdown metrics, parquet caching, CLI arguments
- **View Utilities** (`scripts/view_trades.py`, `scripts/view_backtest.py`): Paper trades and backtest results viewers with filtering
- **Notification System** (`src/notifications.py`): Discord/Slack/custom webhook support, console notifications, configurable events (trade_placed, pnl_update, cycle_complete)
- **CLI Entry Points**: `btc-trader` and `btc-view-trades` console scripts via pyproject.toml
- **Docker Support**: Multi-stage Dockerfile, docker-compose.yml with profiles, health checks, non-root user, persistent volumes
- **CI/CD**: GitHub Actions workflow for linting, type checking, and testing
- **Health Check System**: Cycle-based health check file for Docker monitoring
- **Testing**: 128 tests covering all components with real API calls (no mocks)
- **Code Quality**: Ruff linting, mypy type checking, black formatting, comprehensive pyproject.toml tool config

### Fixed
- XGBoost binary/multi-class handling for single-class training data
- Deprecated `n_jobs` parameter in LogisticRegression
- All mypy type checking errors across codebase
- All ruff linting issues (166 auto-fixed + 8 manual)
- Import path issues for standalone module execution

### Changed
- Moved ruff config from top-level to `[tool.ruff.lint]` section
- Replaced print() statements with proper logging in config.py
- Trading loop fully integrated with config.yaml (no hardcoded defaults)
- Backtest script integrated with config.yaml

### Security
- Non-root user in Docker container
- No API keys required (all public endpoints)
- Health check endpoint for container monitoring

## [0.9.0] - 2026-08-16

### Added
- Strategy backtest script with simulated markets
- Config integration for backtest parameters
- View backtest utility script
- Tests for backtest_strategies.py helpers (5 tests)
- Tests for binance_feed.py edge cases (2 tests)

### Fixed
- SimulatedMarket probability calculation for DOWN markets
- Empty equity curve handling in backtest results

## [0.8.0] - 2026-08-16

### Added
- View trades utility script for paper trading monitoring
- CLI argument parsing for trading loop (--dry-run, --once, --config, etc.)
- Makefile for development tasks
- pyproject.toml for modern Python packaging
- Comprehensive README.md with architecture diagram
- Tests for CLI entry points (7 tests)
- Tests for config.py (14 tests, 100% coverage)

### Fixed
- ModuleNotFoundError when importing binance_feed directly
- All mypy errors in config.py, binance_feed.py, polymarket_trader.py, strategies.py, trading_loop.py

## [0.7.0] - 2026-08-15

### Added
- Notification system with webhook and console support
- Docker support with multi-stage build
- GitHub Actions CI workflow
- Health check system for Docker monitoring

### Fixed
- XGBoost evaluate_model using predict_proba instead of predict

## [0.6.0] - 2026-08-14

### Added
- Full configuration system (config.yaml + src/config.py)
- Direction predictor fully configurable (all feature parameters, model hyperparameters)
- Requirements.txt with all dependencies

### Fixed
- All 58 tests pass with real API calls
- No deprecation warnings on imports

## [0.5.0] - 2026-08-13

### Added
- All 5 core priorities implemented and tested
- Paper trading loop with 6 strategies
- 58 tests passing

---

**Legend:**
- `Added` for new features
- `Changed` for changes in existing functionality
- `Deprecated` for soon-to-be removed features
- `Removed` for now removed features
- `Fixed` for any bug fixes
- `Security` for vulnerability fixes