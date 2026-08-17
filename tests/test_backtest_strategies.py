#!/usr/bin/env python3
"""
Tests for backtest_strategies.py
"""

import os
import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from scripts.backtest_strategies import BacktestEngine, SimulatedMarket


class TestSimulatedMarket:
    """Tests for SimulatedMarket class."""

    def test_initialization_up_market(self):
        """Test market initialization when target > current (UP market)."""
        market = SimulatedMarket(
            market_id="test_1",
            question="Will BTC be above $50000 in 5 minutes?",
            current_price=50000.0,
            target_price=51000.0,  # Above current
            expiry_minutes=5,
            spread_bps=200,
        )

        assert market.market_id == "test_1"
        assert market.current_price == 50000.0
        assert market.target_price == 51000.0
        assert market.expiry_minutes == 5
        assert market.spread_bps == 200

        # For UP market: YES = price goes up
        # base_prob should be < 0.5 since target > current
        assert 0.1 <= market.yes_price <= 0.9
        assert 0.1 <= market.no_price <= 0.9
        # yes_price should be lower for UP market (harder to reach)
        assert market.yes_price < market.no_price

    def test_initialization_down_market(self):
        """Test market initialization when target < current (DOWN market)."""
        market = SimulatedMarket(
            market_id="test_2",
            question="Will BTC be above $49000 in 5 minutes?",
            current_price=50000.0,
            target_price=49000.0,  # Below current
            expiry_minutes=5,
            spread_bps=200,
        )

        # For DOWN market: YES = price goes down (target below current)
        # base_prob should be > 0.5 since target < current
        assert market.yes_price > market.no_price

    def test_initialization_atm_market(self):
        """Test market initialization when target == current (ATM)."""
        market = SimulatedMarket(
            market_id="test_3",
            question="Will BTC be above $50000 in 5 minutes?",
            current_price=50000.0,
            target_price=50000.0,
            expiry_minutes=5,
            spread_bps=200,
        )

        # ATM should be roughly 50/50
        assert abs(market.yes_price - 0.5) < 0.1
        assert abs(market.no_price - 0.5) < 0.1

    def test_to_opportunity_up_prediction(self):
        """Test to_opportunity with UP prediction."""
        market = SimulatedMarket(
            market_id="test_4",
            question="Will BTC be above $50000 in 5 minutes?",
            current_price=50000.0,
            target_price=51000.0,
            expiry_minutes=5,
            spread_bps=200,
        )

        predictor_result = {"prediction": 1, "confidence": 0.7}  # UP
        opp = market.to_opportunity(predictor_result)

        assert opp["market_id"] == "test_4"
        assert opp["yes_price"] == market.yes_price
        assert opp["no_price"] == market.no_price
        assert "edge_analysis" in opp
        assert opp["edge_analysis"]["predictor_direction"] == 1
        assert opp["edge_analysis"]["predictor_confidence"] == 0.7
        # For UP prediction on UP market: favored_side = YES
        assert opp["edge_analysis"]["favored_side"] == "YES"
        assert opp["edge_analysis"]["market_price"] == market.yes_price
        # Fair prob = confidence for UP
        assert opp["edge_analysis"]["fair_prob"] == 0.7

    def test_to_opportunity_down_prediction(self):
        """Test to_opportunity with DOWN prediction."""
        market = SimulatedMarket(
            market_id="test_5",
            question="Will BTC be above $49000 in 5 minutes?",
            current_price=50000.0,
            target_price=49000.0,
            expiry_minutes=5,
            spread_bps=200,
        )

        predictor_result = {"prediction": -1, "confidence": 0.6}  # DOWN
        opp = market.to_opportunity(predictor_result)

        # For DOWN prediction on DOWN market: favored_side = YES
        assert opp["edge_analysis"]["favored_side"] == "YES"
        assert opp["edge_analysis"]["market_price"] == market.yes_price
        # Fair prob = 1 - confidence for DOWN
        assert opp["edge_analysis"]["fair_prob"] == 0.4

    def test_to_opportunity_flat_prediction(self):
        """Test to_opportunity with FLAT prediction."""
        market = SimulatedMarket(
            market_id="test_6",
            question="Will BTC be above $50000 in 5 minutes?",
            current_price=50000.0,
            target_price=50000.0,
            expiry_minutes=5,
            spread_bps=200,
        )

        predictor_result = {"prediction": 0, "confidence": 0.5}  # FLAT
        opp = market.to_opportunity(predictor_result)

        assert opp["edge_analysis"]["favored_side"] is None
        assert opp["edge_analysis"]["market_price"] == 0.5
        assert opp["edge_analysis"]["fair_prob"] == 0.5
        assert opp["edge_analysis"]["edge_bps"] == 0.0
        assert opp["edge_analysis"]["has_edge"] is False

    def test_edge_calculation_positive(self):
        """Test edge calculation when fair_prob > market_price."""
        market = SimulatedMarket(
            market_id="test_7",
            question="Test",
            current_price=50000.0,
            target_price=51000.0,
            expiry_minutes=5,
            spread_bps=200,
        )

        # High confidence UP prediction on UP market -> should have positive edge
        predictor_result = {"prediction": 1, "confidence": 0.9}
        opp = market.to_opportunity(predictor_result)

        assert opp["edge_analysis"]["edge_bps"] > 0
        assert bool(opp["edge_analysis"]["has_edge"]) is True

    def test_edge_calculation_negative(self):
        """Test edge calculation when fair_prob < market_price."""
        market = SimulatedMarket(
            market_id="test_8",
            question="Test",
            current_price=50000.0,
            target_price=51000.0,
            expiry_minutes=5,
            spread_bps=200,
        )

        # Low confidence UP prediction on UP market -> negative edge
        predictor_result = {"prediction": 1, "confidence": 0.3}
        opp = market.to_opportunity(predictor_result)

        assert opp["edge_analysis"]["edge_bps"] < 0
        assert bool(opp["edge_analysis"]["has_edge"]) is False


class TestBacktestEngine:
    """Tests for BacktestEngine class."""

    @pytest.fixture
    def sample_klines(self):
        """Create sample klines DataFrame for testing."""
        dates = pd.date_range("2024-01-01", periods=100, freq="1min")
        data = {
            "open": np.random.uniform(49000, 51000, 100),
            "high": np.random.uniform(50000, 52000, 100),
            "low": np.random.uniform(48000, 50000, 100),
            "close": np.random.uniform(49000, 51000, 100),
            "volume": np.random.uniform(10, 100, 100),
            "quote_volume": np.random.uniform(500000, 5000000, 100),
            "trades": np.random.randint(100, 1000, 100),
            "taker_buy_volume": np.random.uniform(5, 50, 100),
            "taker_buy_quote_volume": np.random.uniform(250000, 2500000, 100),
        }
        # Ensure high >= close >= low
        for i in range(100):
            data["high"][i] = max(data["high"][i], data["close"][i])
            data["low"][i] = min(data["low"][i], data["close"][i])

        df = pd.DataFrame(data, index=dates)
        return df

    @pytest.fixture
    def mock_predictor(self):
        """Create a mock predictor."""
        predictor = MagicMock()
        predictor.predict_live.return_value = {
            "prediction": 1,  # UP
            "confidence": 0.6,
            "probabilities": [0.2, 0.2, 0.6],
        }
        return predictor

    def test_engine_initialization(self, sample_klines, mock_predictor):
        """Test BacktestEngine initialization."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
            initial_bankroll=10000.0,
            max_positions=3,
            market_spread_bps=200,
            step_minutes=5,
        )

        assert engine.initial_bankroll == 10000.0
        assert engine.bankroll == 10000.0
        assert engine.max_positions == 3
        assert engine.market_spread_bps == 200
        assert engine.step_minutes == 5
        assert len(engine.open_positions) == 0
        assert len(engine.closed_trades) == 0
        assert len(engine.equity_curve) == 0
        assert len(engine.strategy_stats) == 6  # 6 strategies

    def test_simulate_market_at_time(self, sample_klines, mock_predictor):
        """Test simulate_market_at_time method."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
        )

        timestamp = sample_klines.index[10]
        current_price = float(sample_klines.iloc[10]["close"])
        predictor_result = {"prediction": 1, "confidence": 0.6}

        market = engine.simulate_market_at_time(timestamp, current_price, predictor_result)

        assert market.market_id.startswith("sim_")
        assert market.current_price == current_price
        assert market.target_price == current_price  # ATM market
        assert market.expiry_minutes == 5
        assert market.spread_bps == 200

    def test_get_future_price(self, sample_klines, mock_predictor):
        """Test get_future_price method."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
            step_minutes=5,
        )

        timestamp = sample_klines.index[10]
        future_price = engine.get_future_price(timestamp)

        # Should return price at timestamp + 5 minutes
        expected_idx = 15
        assert future_price == float(sample_klines.iloc[expected_idx]["close"])

    def test_get_future_price_out_of_bounds(self, sample_klines, mock_predictor):
        """Test get_future_price when future is out of bounds."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
            step_minutes=5,
        )

        # Near the end of data
        timestamp = sample_klines.index[-3]
        future_price = engine.get_future_price(timestamp)

        # Should return None since future index would be out of bounds
        assert future_price is None

    def test_resolve_position_win(self, sample_klines, mock_predictor):
        """Test resolve_position when position wins."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
        )

        # Create a market where target > current (UP market)
        market = SimulatedMarket(
            market_id="test_market",
            question="Will BTC go up?",
            current_price=50000.0,
            target_price=51000.0,
            expiry_minutes=5,
        )

        position = {
            "market": market,
            "side": "YES",  # Bet on price going up
            "size": 100.0,
            "entry_price": 0.45,  # Bought YES at 0.45
            "entry_time": pd.Timestamp("2024-01-01 00:10:00"),
            "expiry_time": pd.Timestamp("2024-01-01 00:15:00"),
        }

        # Future price > target_price -> YES wins
        pnl = engine.resolve_position(position, future_price=52000.0)

        # Won: (1 - entry_price) * size = (1 - 0.45) * 100 = 55
        assert abs(pnl - 55.0) < 1e-9

    def test_resolve_position_loss(self, sample_klines, mock_predictor):
        """Test resolve_position when position loses."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
        )

        market = SimulatedMarket(
            market_id="test_market",
            question="Will BTC go up?",
            current_price=50000.0,
            target_price=51000.0,
            expiry_minutes=5,
        )

        position = {
            "market": market,
            "side": "YES",
            "size": 100.0,
            "entry_price": 0.45,
            "entry_time": pd.Timestamp("2024-01-01 00:10:00"),
            "expiry_time": pd.Timestamp("2024-01-01 00:15:00"),
        }

        # Future price < target_price -> YES loses
        pnl = engine.resolve_position(position, future_price=50000.0)

        # Lost: -entry_price * size = -0.45 * 100 = -45
        assert pnl == -45.0

    def test_resolve_position_no_side_win(self, sample_klines, mock_predictor):
        """Test resolve_position for NO side winning."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
        )

        market = SimulatedMarket(
            market_id="test_market",
            question="Will BTC go up?",
            current_price=50000.0,
            target_price=51000.0,
            expiry_minutes=5,
        )

        position = {
            "market": market,
            "side": "NO",  # Bet on price NOT going up
            "size": 100.0,
            "entry_price": 0.55,  # Bought NO at 0.55
            "entry_time": pd.Timestamp("2024-01-01 00:10:00"),
            "expiry_time": pd.Timestamp("2024-01-01 00:15:00"),
        }

        # Future price < target_price -> NO wins
        pnl = engine.resolve_position(position, future_price=50000.0)

        # Won: (1 - entry_price) * size = (1 - 0.55) * 100 = 45
        assert abs(pnl - 45.0) < 1e-9

    def test_generate_results_empty(self, sample_klines, mock_predictor):
        """Test generate_results with no trades."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
        )

        results = engine.generate_results()

        assert "summary" in results
        assert "strategies" in results
        assert "equity_curve" in results
        assert "trades" in results
        assert results["summary"]["total_trades"] == 0
        assert results["summary"]["total_pnl"] == 0.0
        assert results["summary"]["roi_pct"] == 0.0

    def test_run_backtest_short(self, sample_klines, mock_predictor):
        """Test running a short backtest."""
        engine = BacktestEngine(
            klines_df=sample_klines,
            predictor=mock_predictor,
            initial_bankroll=10000.0,
            max_positions=2,
            step_minutes=5,
        )

        # Run only 2 steps
        results = engine.run_backtest(start_idx=0, max_steps=2)

        assert "summary" in results
        assert "strategies" in results
        assert results["summary"]["steps_simulated"] == 2
        assert results["summary"]["initial_bankroll"] == 10000.0


class TestBacktestIntegration:
    """Integration tests using real data (if available)."""

    def test_load_or_fetch_data_structure(self):
        """Test load_or_fetch_data returns proper DataFrame structure (uses real cache if exists)."""
        from scripts.backtest_strategies import load_or_fetch_data

        # This will use the real cached file if it exists, or fetch from Binance
        # Just verify the structure of the returned DataFrame
        df = load_or_fetch_data(1, use_cached=True)  # 1 day for quick test

        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "open" in df.columns
        assert "high" in df.columns
        assert "low" in df.columns
        assert "close" in df.columns
        assert "volume" in df.columns
        assert isinstance(df.index, pd.DatetimeIndex)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
