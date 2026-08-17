#!/usr/bin/env python3
"""
Tests for backtest_strategies.py
"""

import json
import os
import sys
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from scripts.backtest_strategies import BacktestEngine, SimulatedMarket, save_results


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


class TestBacktestHelpers:
    """Tests for helper functions in backtest_strategies.py."""

    def test_convert_numpy_types(self):
        """Test conversion of numpy types to Python types."""
        # Access the internal convert function via save_results's closure
        # We'll test by calling save_results with various numpy types
        from scripts.backtest_strategies import save_results

        # The convert function is nested, so we test through save_results
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_file = f.name

        try:
            # Test with various numpy types
            test_data = {
                "int_val": np.int64(42),
                "float_val": np.float64(3.14),
                "bool_val": np.bool_(True),
                "array_val": np.array([1, 2, 3]),
                "timestamp_val": pd.Timestamp("2024-01-01 12:00:00"),
                "nested": {
                    "int_val": np.int32(100),
                    "list_val": [np.float32(1.5), np.float32(2.5)],
                },
            }
            save_results(test_data, temp_file)

            with open(temp_file) as f:
                loaded = json.load(f)

            assert loaded["int_val"] == 42
            assert loaded["float_val"] == 3.14
            assert loaded["bool_val"] is True
            assert loaded["array_val"] == [1, 2, 3]
            assert loaded["timestamp_val"] == "2024-01-01T12:00:00"
            assert loaded["nested"]["int_val"] == 100
            assert loaded["nested"]["list_val"] == [1.5, 2.5]
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def test_save_results_creates_directory(self):
        """Test save_results creates output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "subdir", "results.json")
            test_data = {"summary": {"roi_pct": 5.5}, "trades": []}
            save_results(test_data, output_file)

            assert os.path.exists(output_file)
            with open(output_file) as f:
                loaded = json.load(f)
            assert loaded["summary"]["roi_pct"] == 5.5

    def test_save_results_overwrites_existing(self):
        """Test save_results overwrites existing file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_file = f.name
            json.dump({"old": "data"}, f)

        try:
            save_results({"new": "data"}, temp_file)
            with open(temp_file) as f:
                loaded = json.load(f)
            assert loaded == {"new": "data"}
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)


class TestPrintResults:
    """Tests for print_results function."""

    def test_print_results_runs_without_error(self, capsys):
        """Test print_results executes without error."""
        from scripts.backtest_strategies import print_results

        results = {
            "summary": {
                "initial_bankroll": 10000.0,
                "final_bankroll": 10500.0,
                "total_pnl": 500.0,
                "roi_pct": 5.0,
                "total_trades": 10,
                "winning_trades": 6,
                "win_rate": 0.6,
                "total_volume": 100000.0,
                "sharpe_ratio": 1.5,
                "max_drawdown_pct": 2.5,
                "steps_simulated": 100,
            },
            "strategies": {
                "EdgeOnly": {
                    "trades": 5,
                    "wins": 3,
                    "win_rate": 0.6,
                    "total_pnl": 300.0,
                    "avg_pnl_per_trade": 60.0,
                    "total_size": 50000.0,
                    "roi_pct": 3.0,
                },
                "DirectionConfirmed": {
                    "trades": 3,
                    "wins": 2,
                    "win_rate": 0.67,
                    "total_pnl": 150.0,
                    "avg_pnl_per_trade": 50.0,
                    "total_size": 30000.0,
                    "roi_pct": 1.5,
                },
            },
        }

        print_results(results)
        captured = capsys.readouterr()
        assert "BACKTEST RESULTS" in captured.out
        assert "EdgeOnly" in captured.out
        assert "$10,500.00" in captured.out
        assert "Best Strategy" in captured.out

    def test_print_results_empty_strategies(self, capsys):
        """Test print_results with no trades."""
        from scripts.backtest_strategies import print_results

        results = {
            "summary": {
                "initial_bankroll": 10000.0,
                "final_bankroll": 10000.0,
                "total_pnl": 0.0,
                "roi_pct": 0.0,
                "total_trades": 0,
                "winning_trades": 0,
                "win_rate": 0.0,
                "total_volume": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "steps_simulated": 10,
            },
            "strategies": {
                "EdgeOnly": {
                    "trades": 0,
                    "wins": 0,
                    "win_rate": 0.0,
                    "total_pnl": 0.0,
                    "avg_pnl_per_trade": 0.0,
                    "total_size": 0.0,
                    "roi_pct": 0.0,
                },
            },
        }

        print_results(results)
        captured = capsys.readouterr()
        assert "BACKTEST RESULTS" in captured.out
        assert "0" in captured.out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
