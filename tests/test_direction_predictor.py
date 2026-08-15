"""
Tests for direction_predictor.py using real API calls (no mocks).
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from binance_feed import calculate_order_book_imbalance, get_klines, get_order_book
from direction_predictor import (
    DirectionPredictor,
    build_features,
    calculate_bollinger_bands,
    calculate_macd,
    calculate_rsi,
    calculate_volume_delta,
    calculate_vwap,
    create_target,
    prepare_training_data,
)


class TestIndicators:
    """Test technical indicator calculations."""

    def test_rsi_calculation(self):
        """Test RSI returns valid values between 0 and 100."""
        prices = pd.Series(
            [
                100,
                102,
                101,
                103,
                105,
                104,
                106,
                108,
                107,
                109,
                110,
                112,
                111,
                113,
                115,
                114,
                116,
                118,
                117,
                119,
            ]
        )
        rsi = calculate_rsi(prices, period=5)
        assert rsi.notna().sum() > 0
        valid_rsi = rsi.dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_macd_calculation(self):
        """Test MACD returns three series."""
        prices = pd.Series([100 + i * 0.5 for i in range(50)])
        macd, signal, hist = calculate_macd(prices)
        assert len(macd) == len(prices)
        assert len(signal) == len(prices)
        assert len(hist) == len(prices)

    def test_bollinger_bands(self):
        """Test Bollinger Bands returns upper, middle, lower."""
        prices = pd.Series([100 + np.random.randn() for _ in range(50)])
        upper, middle, lower = calculate_bollinger_bands(prices)
        assert len(upper) == len(prices)
        # First 19 values are NaN due to rolling window
        valid = upper.notna()
        assert (upper[valid] >= middle[valid]).all()
        assert (middle[valid] >= lower[valid]).all()

    def test_vwap_calculation(self):
        """Test VWAP calculation."""
        df = pd.DataFrame(
            {
                "high": [101, 102, 103, 102, 104],
                "low": [99, 100, 101, 100, 102],
                "close": [100, 101, 102, 101, 103],
                "volume": [1000, 1500, 1200, 1800, 1600],
            }
        )
        vwap = calculate_vwap(df)
        assert len(vwap) == len(df)
        assert vwap.notna().all()

    def test_volume_delta(self):
        """Test volume delta calculation."""
        df = pd.DataFrame({"volume": [1000, 1500, 1200], "taker_buy_volume": [600, 800, 500]})
        delta = calculate_volume_delta(df)
        # delta = buy_volume - sell_volume = taker_buy_volume - (volume - taker_buy_volume)
        # = 2 * taker_buy_volume - volume
        expected = [200, 100, -200]  # 2*600-1000, 2*800-1500, 2*500-1200
        assert list(delta.values) == expected


class TestFeatureEngineering:
    """Test feature building."""

    def test_build_features_returns_dataframe(self):
        """Test build_features returns DataFrame with expected columns."""
        df = pd.DataFrame(
            {
                "open": [100, 101, 102, 101, 103] * 10,
                "high": [101, 102, 103, 102, 104] * 10,
                "low": [99, 100, 101, 100, 102] * 10,
                "close": [100, 101, 102, 101, 103] * 10,
                "volume": [1000] * 50,
                "quote_volume": [100000] * 50,
                "trades": [100] * 50,
                "taker_buy_volume": [600] * 50,
                "taker_buy_quote_volume": [60000] * 50,
            },
            index=pd.date_range("2024-01-01", periods=50, freq="1min"),
        )

        features = build_features(df, order_book_imbalance=0.1)
        assert isinstance(features, pd.DataFrame)
        assert len(features) == len(df)
        assert "rsi_14" in features.columns
        assert "macd" in features.columns
        assert "bb_upper" in features.columns
        assert "vwap_deviation" in features.columns
        assert "ob_imbalance" in features.columns

    def test_create_target(self):
        """Test target creation with Up/Down/Flat."""
        df = pd.DataFrame({"close": [100, 101, 102, 101, 100, 99, 98, 99, 100, 101]})
        target = create_target(df, horizon=2, threshold=0.005)
        assert set(target.unique()).issubset({-1, 0, 1})

    def test_prepare_training_data(self):
        """Test training data preparation."""
        klines = get_klines(limit=200)
        ob = get_order_book(limit=20)
        imbalance = calculate_order_book_imbalance(ob)

        X, y = prepare_training_data(klines, imbalance)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)
        assert len(X) > 0
        assert set(y.unique()).issubset({-1, 0, 1})


class TestDirectionPredictor:
    """Test DirectionPredictor model training and prediction."""

    def test_train_all_models(self):
        """Test training all models on real data."""
        klines = get_klines(limit=500)
        ob = get_order_book(limit=20)
        imbalance = calculate_order_book_imbalance(ob)

        X, y = prepare_training_data(klines, imbalance)

        predictor = DirectionPredictor()
        results = predictor.train_all(X, y)

        assert "logistic" in results
        assert "rf" in results
        assert "xgb" in results
        assert "ensemble" in results
        assert predictor.best_model_name is not None
        assert predictor.best_sharpe > -np.inf

    def test_save_and_load_model(self):
        """Test model serialization."""
        klines = get_klines(limit=300)
        ob = get_order_book(limit=20)
        imbalance = calculate_order_book_imbalance(ob)

        X, y = prepare_training_data(klines, imbalance)

        predictor = DirectionPredictor()
        predictor.train_all(X, y)

        # Save
        test_path = "models/test_direction_model.pkl"
        predictor.save(test_path)
        assert os.path.exists(test_path)

        # Load
        loaded = DirectionPredictor.load(test_path)
        assert loaded.best_model_name == predictor.best_model_name
        assert loaded.best_sharpe == predictor.best_sharpe
        assert loaded.feature_names == predictor.feature_names

        os.remove(test_path)

    def test_predict_live(self):
        """Test live prediction on recent data."""
        klines = get_klines(limit=200)
        ob = get_order_book(limit=20)
        imbalance = calculate_order_book_imbalance(ob)

        df = pd.DataFrame(klines)
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df = df[
            [
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_volume",
                "trades",
                "taker_buy_volume",
                "taker_buy_quote_volume",
            ]
        ]

        predictor = DirectionPredictor.load("models/direction_model.pkl")
        result = predictor.predict_live(df, imbalance)

        assert "prediction" in result
        assert "direction" in result
        assert "confidence" in result
        assert result["direction"] in ["UP", "DOWN", "FLAT"]
        assert 0 <= result["confidence"] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
