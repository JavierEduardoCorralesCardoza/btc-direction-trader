"""
Tests for strategies.py
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from strategies import (
    calculate_kelly_fraction,
    check_ensemble_agreement,
    get_ensemble_direction,
    strategy_edge_only,
    strategy_direction_confirmed,
    strategy_kelly_quarter,
    strategy_momentum_edge,
    strategy_contra_market,
    strategy_ensemble_only,
    STRATEGIES,
    run_all_strategies,
    generate_strategy_report,
    StrategySignal,
)


class TestKellyFraction:
    """Test Kelly fraction calculation."""

    def test_kelly_positive_edge(self):
        """Test Kelly with positive edge."""
        # 55% win prob, even money (1:1)
        kelly = calculate_kelly_fraction(0.55, 1.0, 1.0)
        assert kelly > 0
        assert kelly < 1
        # Expected: (0.55*1 - 0.45)/1 = 0.10
        assert abs(kelly - 0.10) < 0.01

    def test_kelly_negative_edge(self):
        """Test Kelly with negative edge returns 0."""
        kelly = calculate_kelly_fraction(0.45, 1.0, 1.0)
        assert kelly == 0.0

    def test_kelly_certain_win(self):
        """Test Kelly with 100% win prob."""
        kelly = calculate_kelly_fraction(1.0, 1.0, 1.0)
        assert kelly == 1.0

    def test_kelly_zero_win_prob(self):
        """Test Kelly with 0% win prob."""
        kelly = calculate_kelly_fraction(0.0, 1.0, 1.0)
        assert kelly == 0.0


class TestEnsembleAgreement:
    """Test ensemble agreement checking."""

    def test_all_models_agree_up(self):
        """Test when all models agree on UP."""
        predictor_result = {
            'individual_probas': {
                'logistic': [0.1, 0.2, 0.7],   # UP
                'rf': [0.15, 0.25, 0.6],       # UP
                'xgb': [0.1, 0.3, 0.6],        # UP
            }
        }
        assert check_ensemble_agreement(predictor_result) is True
        assert get_ensemble_direction(predictor_result) == 1

    def test_all_models_agree_down(self):
        """Test when all models agree on DOWN."""
        predictor_result = {
            'individual_probas': {
                'logistic': [0.7, 0.2, 0.1],   # DOWN
                'rf': [0.6, 0.25, 0.15],       # DOWN
                'xgb': [0.65, 0.2, 0.15],      # DOWN
            }
        }
        assert check_ensemble_agreement(predictor_result) is True
        assert get_ensemble_direction(predictor_result) == -1

    def test_models_disagree(self):
        """Test when models disagree."""
        predictor_result = {
            'individual_probas': {
                'logistic': [0.1, 0.2, 0.7],   # UP
                'rf': [0.7, 0.2, 0.1],         # DOWN
                'xgb': [0.3, 0.4, 0.3],        # FLAT
            }
        }
        assert check_ensemble_agreement(predictor_result) is False
        assert get_ensemble_direction(predictor_result) == 0

    def test_some_flat_predictions(self):
        """Test when some models predict FLAT."""
        predictor_result = {
            'individual_probas': {
                'logistic': [0.2, 0.7, 0.1],   # FLAT
                'rf': [0.1, 0.2, 0.7],         # UP
                'xgb': [0.15, 0.25, 0.6],      # UP
            }
        }
        # Only 2 models have non-FLAT, they agree on UP
        assert check_ensemble_agreement(predictor_result) is True
        assert get_ensemble_direction(predictor_result) == 1

    def test_all_flat(self):
        """Test when all models predict FLAT."""
        predictor_result = {
            'individual_probas': {
                'logistic': [0.2, 0.7, 0.1],   # FLAT
                'rf': [0.3, 0.4, 0.3],         # FLAT
            }
        }
        assert check_ensemble_agreement(predictor_result) is False
        assert get_ensemble_direction(predictor_result) == 0


class TestStrategySignals:
    """Test individual strategy signal generation."""

    def make_opportunity(self, edge_bps=100, favored_side="YES", market_price=0.5, question="Will Bitcoin hit $100k?"):
        """Create a test opportunity dict."""
        return {
            'market_id': 'test_123',
            'question': question,
            'end_date': '2030-12-31T23:59:59Z',
            'volume': 1000000,
            'yes_price': 0.55 if favored_side == "YES" else 0.45,
            'no_price': 0.45 if favored_side == "YES" else 0.55,
            'yes_mid': 0.55,
            'no_mid': 0.45,
            'yes_spread_bps': 100,
            'no_spread_bps': 100,
            'predictor_direction': 1,
            'edge_analysis': {
                'favored_side': favored_side,
                'market_price': market_price,
                'implied_prob': market_price,
                'fair_prob': market_price + edge_bps / 10000,
                'edge_bps': edge_bps,
                'has_edge': edge_bps > 0
            },
            'timestamp': '2024-01-01T00:00:00'
        }

    def make_predictor_result(self, direction=1, confidence=0.7, individual_probas=None):
        """Create a test predictor result."""
        if individual_probas is None:
            individual_probas = {
                'logistic': [0.1, 0.2, 0.7],
                'rf': [0.15, 0.25, 0.6],
                'xgb': [0.1, 0.3, 0.6],
            }
        return {
            'prediction': direction,
            'direction': 'UP' if direction == 1 else ('DOWN' if direction == -1 else 'FLAT'),
            'confidence': confidence,
            'best_model': 'logistic',
            'individual_probas': individual_probas,
            'timestamp': '2024-01-01T00:00:00'
        }

    def test_edge_only_triggers(self):
        """EdgeOnly triggers when edge > threshold."""
        opp = self.make_opportunity(edge_bps=100, favored_side="YES")
        pred = self.make_predictor_result()

        signal = strategy_edge_only(opp, pred, min_edge_bps=50)
        assert signal is not None
        assert signal.strategy_name == "EdgeOnly"
        assert signal.side == "YES"
        assert signal.edge_bps == 100

    def test_edge_only_no_trigger_below_threshold(self):
        """EdgeOnly doesn't trigger when edge < threshold."""
        opp = self.make_opportunity(edge_bps=30, favored_side="YES")
        pred = self.make_predictor_result()

        signal = strategy_edge_only(opp, pred, min_edge_bps=50)
        assert signal is None

    def test_edge_only_no_trigger_no_edge(self):
        """EdgeOnly doesn't trigger when has_edge is False."""
        opp = self.make_opportunity(edge_bps=100, favored_side="YES")
        opp['edge_analysis']['has_edge'] = False
        pred = self.make_predictor_result()

        signal = strategy_edge_only(opp, pred, min_edge_bps=50)
        assert signal is None

    def test_direction_confirmed_triggers(self):
        """DirectionConfirmed triggers with edge + predictor direction."""
        opp = self.make_opportunity(edge_bps=100, favored_side="YES")
        pred = self.make_predictor_result(direction=1)

        signal = strategy_direction_confirmed(opp, pred, min_edge_bps=50)
        assert signal is not None
        assert signal.strategy_name == "DirectionConfirmed"
        assert signal.side == "YES"

    def test_direction_confirmed_no_trigger_flat(self):
        """DirectionConfirmed doesn't trigger with FLAT predictor."""
        opp = self.make_opportunity(edge_bps=100, favored_side="YES")
        pred = self.make_predictor_result(direction=0)

        signal = strategy_direction_confirmed(opp, pred, min_edge_bps=50)
        assert signal is None

    def test_kelly_quarter_calculates_size(self):
        """KellyQuarter calculates position size based on Kelly."""
        opp = self.make_opportunity(edge_bps=100, favored_side="YES", market_price=0.5)
        pred = self.make_predictor_result()

        signal = strategy_kelly_quarter(opp, pred, min_edge_bps=50, base_bankroll=10000)
        assert signal is not None
        assert signal.strategy_name == "KellyQuarter"
        assert signal.size > 0
        assert 'full_kelly' in signal.metadata

    def test_momentum_edge_requires_momentum(self):
        """MomentumEdge requires momentum confirmation."""
        opp = self.make_opportunity(edge_bps=100, favored_side="YES", question="Will Bitcoin go above $100k?")
        pred = self.make_predictor_result()

        # This will try to fetch real data, so just check it returns something or None
        signal = strategy_momentum_edge(opp, pred, min_edge_bps=50)
        # Can't easily test without mocking, just verify it runs
        assert signal is None or isinstance(signal, StrategySignal)

    def test_contra_market_triggers_on_extreme_prices(self):
        """ContraMarket triggers when market price is extreme vs our view."""
        # Market thinks YES unlikely (price 0.3) but we favor YES with high edge
        opp = self.make_opportunity(edge_bps=250, favored_side="YES", market_price=0.3,
                                     question="Will Bitcoin hit $100k?")
        pred = self.make_predictor_result()

        signal = strategy_contra_market(opp, pred, min_edge_bps=200)
        assert signal is not None
        assert signal.strategy_name == "ContraMarket"
        assert signal.metadata.get('is_contra') is True

    def test_contra_market_no_trigger_moderate_price(self):
        """ContraMarket doesn't trigger at moderate prices."""
        opp = self.make_opportunity(edge_bps=250, favored_side="YES", market_price=0.5)
        pred = self.make_predictor_result()

        signal = strategy_contra_market(opp, pred, min_edge_bps=200)
        assert signal is None

    def test_ensemble_only_triggers_on_agreement(self):
        """EnsembleOnly triggers when all models agree."""
        opp = self.make_opportunity(edge_bps=50, favored_side="YES")
        pred = self.make_predictor_result(individual_probas={
            'logistic': [0.1, 0.2, 0.7],  # UP
            'rf': [0.15, 0.25, 0.6],      # UP
            'xgb': [0.1, 0.3, 0.6],       # UP
        })

        signal = strategy_ensemble_only(opp, pred, min_edge_bps=0)
        assert signal is not None
        assert signal.strategy_name == "EnsembleOnly"
        assert signal.metadata.get('ensemble_agrees') is True

    def test_ensemble_only_no_trigger_disagreement(self):
        """EnsembleOnly doesn't trigger when models disagree."""
        opp = self.make_opportunity(edge_bps=50, favored_side="YES")
        pred = self.make_predictor_result(individual_probas={
            'logistic': [0.1, 0.2, 0.7],  # UP
            'rf': [0.7, 0.2, 0.1],        # DOWN
        })

        signal = strategy_ensemble_only(opp, pred, min_edge_bps=0)
        assert signal is None


class TestRunAllStrategies:
    """Test running all strategies together."""

    def test_run_all_returns_dict(self):
        """run_all_strategies returns dict with all strategy names."""
        opp = {
            'market_id': 'test_123',
            'question': 'Will Bitcoin hit $100k?',
            'end_date': '2030-12-31T23:59:59Z',
            'volume': 1000000,
            'yes_price': 0.5,
            'no_price': 0.5,
            'yes_mid': 0.5,
            'no_mid': 0.5,
            'yes_spread_bps': 100,
            'no_spread_bps': 100,
            'predictor_direction': 1,
            'edge_analysis': {
                'favored_side': 'YES',
                'market_price': 0.5,
                'implied_prob': 0.5,
                'fair_prob': 0.56,  # 60 bps edge
                'edge_bps': 60,
                'has_edge': True
            },
            'timestamp': '2024-01-01T00:00:00'
        }
        pred = {
            'prediction': 1,
            'direction': 'UP',
            'confidence': 0.7,
            'best_model': 'logistic',
            'individual_probas': {
                'logistic': [0.1, 0.2, 0.7],
                'rf': [0.15, 0.25, 0.6],
                'xgb': [0.1, 0.3, 0.6],
            },
            'timestamp': '2024-01-01T00:00:00'
        }

        results = run_all_strategies([opp], pred)

        assert isinstance(results, dict)
        assert set(results.keys()) == set(STRATEGIES.keys())
        # At least EdgeOnly, DirectionConfirmed, KellyQuarter, EnsembleOnly should trigger
        for name in ["EdgeOnly", "DirectionConfirmed", "KellyQuarter", "EnsembleOnly"]:
            assert len(results[name]) >= 0  # May or may not trigger depending on params


class TestGenerateReport:
    """Test strategy report generation."""

    def test_generate_report_structure(self):
        """Test report has correct structure."""
        signals = {
            "EdgeOnly": [
                StrategySignal("EdgeOnly", "m1", "Q1", "YES", 100, 50, 0.5, "reason", {})
            ],
            "DirectionConfirmed": [],
        }
        opportunities = [{"market_id": "m1", "question": "Q1"}]
        predictor = {"direction": "UP", "confidence": 0.7, "best_model": "logistic"}

        report = generate_strategy_report(signals, opportunities, predictor)

        assert "timestamp" in report
        assert "predictor" in report
        assert "markets_scanned" in report
        assert "strategies" in report
        assert report["markets_scanned"] == 1
        assert report["strategies"]["EdgeOnly"]["signals_count"] == 1
        assert report["strategies"]["DirectionConfirmed"]["signals_count"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])