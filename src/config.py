"""
Configuration loader for BTC Direction Trader.
Loads settings from config.yaml with fallback to defaults.
"""

import logging
import os
from typing import Any

import yaml

_config: dict[str, Any] | None = None
_config_path: str | None = None

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml file

    Returns:
        Configuration dictionary
    """
    global _config, _config_path

    if _config is not None and _config_path == config_path:
        return _config

    _config_path = config_path

    # Default configuration (fallback)
    defaults = {
        "binance": {
            "symbol": "BTCUSDT",
            "klines_interval": "1m",
            "klines_limit": 1000,
            "order_book_limit": 20,
            "lookback_days": 30,
        },
        "predictor": {
            "prediction_horizon_minutes": 5,
            "flat_threshold_pct": 0.0005,
            "lookback_windows": [5, 15, 30, 60, 120],
            "rsi_periods": [7, 14, 21],
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "bollinger_period": 20,
            "bollinger_std_dev": 2.0,
            "validation_split": 0.2,
            "model_path": "models/direction_model.pkl",
        },
        "models": {
            "logistic_regression": {
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "random_forest": {
                "n_estimators": 200,
                "max_depth": 15,
                "min_samples_split": 10,
                "min_samples_leaf": 5,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
            },
            "xgboost": {
                "n_estimators": 200,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42,
                "n_jobs": -1,
                "eval_metric": "mlogloss",
                "objective": "multi:softprob",
                "num_class": 3,
            },
        },
        "polymarket": {
            "gamma_api_base": "https://gamma-api.polymarket.com",
            "clob_api_base": "https://clob.polymarket.com",
            "max_spread_pct": 5.0,
            "min_hours_to_expiry": 1.0,
            "btc_keywords": ["bitcoin", "btc", "BTC"],
            "exclude_keywords": [
                "ethereum",
                "eth",
                "solana",
                "sol",
                "politics",
                "election",
                "president",
                "trump",
                "biden",
            ],
        },
        "trading": {
            "scan_interval_seconds": 300,
            "pnl_update_interval_seconds": 3600,
            "min_edge_bps": 50.0,
            "base_trade_size": 100.0,
            "max_trades_per_cycle": 3,
            "log_file": "logs/trading_loop.log",
        },
        "strategies": {
            "edge_only": {"min_edge_bps": 50.0, "base_size": 100.0},
            "direction_confirmed": {"min_edge_bps": 50.0, "base_size": 100.0},
            "kelly_quarter": {
                "min_edge_bps": 50.0,
                "base_bankroll": 10000.0,
                "kelly_fraction": 0.25,
            },
            "momentum_edge": {
                "min_edge_bps": 50.0,
                "base_size": 100.0,
                "momentum_threshold": 0.001,
            },
            "contra_market": {"min_edge_bps": 200.0, "base_size": 50.0},
            "ensemble_only": {"min_edge_bps": 0.0, "base_size": 100.0},
        },
        "comparison": {
            "file_path": "data/strategy_comparison.json",
            "max_history_entries": 100,
        },
        "logging": {
            "level": "INFO",
            "format": "%(asctime)s | %(levelname)-8s | %(message)s",
            "file": "logs/trading_loop.log",
            "console": True,
        },
    }

    if not os.path.exists(config_path):
        logger.warning(f"Config file not found at {config_path}, using defaults")
        _config = defaults
        return _config

    try:
        with open(config_path) as f:
            user_config = yaml.safe_load(f)

        # Deep merge user config with defaults
        _config = _deep_merge(defaults, user_config or {})
        logger.info(f"Loaded configuration from {config_path}")
    except Exception as e:
        logger.error(f"Error loading config: {e}, using defaults")
        _config = defaults

    return _config


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def get_config(section: str | None = None) -> dict[str, Any]:
    """
    Get configuration, optionally for a specific section.

    Args:
        section: Optional section name (e.g., "binance", "trading")

    Returns:
        Configuration dictionary or section dictionary
    """
    if _config is None:
        load_config()

    # At this point _config is guaranteed to be loaded (not None)
    assert _config is not None

    if section:
        return _config.get(section, {})  # type: ignore[no-any-return]

    return _config


def reload_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Force reload configuration from file."""
    global _config
    _config = None
    return load_config(config_path)


# Load on import
load_config()
