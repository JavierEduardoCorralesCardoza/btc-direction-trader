"""
Tests for binance_feed.py using real API calls (no mocks).
"""

import sys

import pytest

sys.path.insert(0, "/workspace/project/src")

from binance_feed import (
    SYMBOL,
    calculate_order_book_imbalance,
    get_current_price,
    get_klines,
    get_klines_as_dataframe,
    get_order_book,
)


class TestBinanceFeed:
    """Test Binance public API endpoints with real data."""

    def test_get_current_price_returns_float(self):
        """Test that current price returns a valid float."""
        price = get_current_price()
        assert isinstance(price, float)
        assert price > 0
        # BTC price should be in reasonable range
        assert 1000 < price < 200000

    def test_get_klines_returns_list_of_dicts(self):
        """Test that klines returns proper structure."""
        klines = get_klines(limit=10)
        assert isinstance(klines, list)
        assert len(klines) == 10

        for k in klines:
            assert isinstance(k, dict)
            assert "open_time" in k
            assert "open" in k
            assert "high" in k
            assert "low" in k
            assert "close" in k
            assert "volume" in k
            assert "close_time" in k
            assert "quote_volume" in k
            assert "trades" in k
            assert "taker_buy_volume" in k
            assert "taker_buy_quote_volume" in k

            # All numeric values should be positive
            assert k["open"] > 0
            assert k["high"] > 0
            assert k["low"] > 0
            assert k["close"] > 0
            assert k["volume"] >= 0

    def test_klines_chronological_order(self):
        """Test that klines are returned in chronological order."""
        klines = get_klines(limit=20)
        for i in range(1, len(klines)):
            assert klines[i]["open_time"] > klines[i - 1]["open_time"]

    def test_get_order_book_structure(self):
        """Test order book returns bids and asks."""
        ob = get_order_book(limit=20)
        assert "bids" in ob
        assert "asks" in ob
        assert "last_update_id" in ob

        assert len(ob["bids"]) == 20
        assert len(ob["asks"]) == 20

        # Bids should be descending (highest first)
        for i in range(1, len(ob["bids"])):
            assert ob["bids"][i][0] <= ob["bids"][i - 1][0]

        # Asks should be ascending (lowest first)
        for i in range(1, len(ob["asks"])):
            assert ob["asks"][i][0] >= ob["asks"][i - 1][0]

        # Best bid < best ask (spread)
        assert ob["bids"][0][0] < ob["asks"][0][0]

    def test_order_book_imbalance_range(self):
        """Test that imbalance is between -1 and 1."""
        ob = get_order_book(limit=20)
        imbalance = calculate_order_book_imbalance(ob)
        assert -1.0 <= imbalance <= 1.0

    def test_order_book_imbalance_zero_volume(self):
        """Test imbalance returns 0 when bid and ask volumes are zero."""
        empty_ob = {"bids": [], "asks": [], "last_update_id": 0}
        imbalance = calculate_order_book_imbalance(empty_ob)
        assert imbalance == 0.0

    def test_get_klines_with_time_params(self):
        """Test get_klines with start_time and end_time parameters."""
        import time

        end_time = int(time.time() * 1000)
        start_time = end_time - (60 * 60 * 1000)  # 1 hour ago
        klines = get_klines(limit=10, start_time=start_time, end_time=end_time)
        assert isinstance(klines, list)
        assert len(klines) <= 10
        for k in klines:
            assert k["open_time"] >= start_time
            assert k["close_time"] <= end_time

    def test_get_klines_as_dataframe(self):
        """Test DataFrame conversion."""
        df = get_klines_as_dataframe(limit=50)
        assert isinstance(df, __import__("pandas").DataFrame)
        assert len(df) == 50
        assert list(df.columns) == [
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
        assert df.index.name == "timestamp"

    def test_symbol_constant(self):
        """Test SYMBOL constant is correct."""
        assert SYMBOL == "BTCUSDT"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
