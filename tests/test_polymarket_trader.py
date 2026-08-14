"""
Tests for polymarket_trader.py using real API calls (no mocks).
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from polymarket_trader import (
    fetch_gamma_markets,
    fetch_gamma_events,
    is_btc_market,
    parse_market,
    filter_active_btc_markets,
    fetch_order_book,
    calculate_mid_price,
    calculate_spread_bps,
    get_market_edge,
    scan_markets,
    get_pnl_summary,
    Market,
    OrderBook,
    GAMMA_API,
    CLOB_API
)


class TestGammaAPI:
    """Test Gamma API endpoints with real data."""

    def test_fetch_gamma_markets_returns_list(self):
        """Test that markets endpoint returns a list."""
        markets = fetch_gamma_markets(limit=10)
        assert isinstance(markets, list)
        # API might return limited data in test env, but should be a list

    def test_fetch_gamma_markets_structure(self):
        """Test market structure if any markets returned."""
        markets = fetch_gamma_markets(limit=20)
        if markets:
            market = markets[0]
            assert "id" in market
            assert "question" in market
            assert "slug" in market
            assert "active" in market
            assert "closed" in market

    def test_fetch_gamma_events(self):
        """Test events endpoint."""
        events = fetch_gamma_events(limit=10)
        assert isinstance(events, list)
        if events:
            event = events[0]
            assert "id" in event
            assert "title" in event or "name" in event


class TestMarketParsing:
    """Test market parsing and filtering."""

    def test_is_btc_market_detects_bitcoin(self):
        """Test BTC market detection."""
        btc_market = {
            "question": "Will Bitcoin hit $100k in 2024?",
            "slug": "bitcoin-100k-2024",
            "category": "crypto",
            "tags": ["bitcoin", "crypto"]
        }
        assert is_btc_market(btc_market) is True

    def test_is_btc_market_detects_btc(self):
        """Test BTC market detection with BTC ticker."""
        btc_market = {
            "question": "Will BTC price exceed $50k?",
            "slug": "btc-50k",
            "category": "crypto",
            "tags": []
        }
        assert is_btc_market(btc_market) is True

    def test_is_btc_market_detects_eth(self):
        """Test ETH market detection."""
        eth_market = {
            "question": "Will Ethereum reach $5k?",
            "slug": "eth-5k",
            "category": "crypto",
            "tags": ["ethereum"]
        }
        assert is_btc_market(eth_market) is True

    def test_is_btc_market_rejects_politics(self):
        """Test non-crypto market rejection."""
        politics_market = {
            "question": "Will Trump win 2024?",
            "slug": "trump-2024",
            "category": "politics",
            "tags": ["election"]
        }
        assert is_btc_market(politics_market) is False

    def test_parse_market_valid(self):
        """Test parsing valid market data."""
        # Use a future date (year 2030) to avoid expiry filtering
        raw = {
            "id": "12345",
            "question": "Will Bitcoin hit $100k?",
            "slug": "btc-100k",
            "endDate": "2030-12-31T23:59:59Z",
            "active": True,
            "closed": False,
            "volume": "1000000",
            "outcomes": ["Yes", "No"],
            "outcomePrices": ["0.55", "0.45"],
            "clobTokenIds": ["token_yes", "token_no"],
            "conditionId": "cond_123",
            "category": "crypto",
            "tags": ["bitcoin"]
        }
        market = parse_market(raw)
        assert market is not None
        assert market.id == "12345"
        assert market.yes_price == 0.55
        assert market.no_price == 0.45
        assert abs(market.spread - 10.0) < 0.01  # 10 percentage points
        assert market.yes_token_id == "token_yes"
        assert market.no_token_id == "token_no"

    def test_parse_market_invalid_returns_none(self):
        """Test parsing invalid market returns None."""
        raw = {
            "id": "12345",
            "question": "Test",
            # missing required fields
        }
        market = parse_market(raw)
        assert market is None


class TestMarketFiltering:
    """Test market filtering logic."""

    def test_filter_active_btc_markets(self):
        """Test filtering for active BTC markets."""
        # Create mock markets with future dates
        raw_markets = [
            {
                "id": "1",
                "question": "Will Bitcoin hit $100k?",
                "slug": "btc-100k",
                "endDate": "2030-12-31T23:59:59Z",
                "active": True,
                "closed": False,
                "volume": "1000000",
                "outcomes": ["Yes", "No"],
            "outcomePrices": ["0.55", "0.45"],
                "clobTokenIds": ["token_yes", "token_no"],
                "conditionId": "cond_1",
                "category": "crypto",
                "tags": ["bitcoin"]
            },
            {
                "id": "2",
                "question": "Will Trump win?",
                "slug": "trump-win",
                "endDate": "2030-12-31T23:59:59Z",
                "active": True,
                "closed": False,
                "volume": "1000000",
                "outcomePrices": ["0.5", "0.5"],
                "clobTokenIds": ["token_yes", "token_no"],
                "conditionId": "cond_2",
                "category": "politics",
                "tags": ["election"]
            },
            {
                "id": "3",
                "question": "Will Bitcoin hit $200k?",
                "slug": "btc-200k",
                "endDate": "2030-12-31T23:59:59Z",
                "active": False,  # inactive
                "closed": False,
                "volume": "1000000",
                "outcomes": ["Yes", "No"],
            "outcomePrices": ["0.55", "0.45"],
                "clobTokenIds": ["token_yes", "token_no"],
                "conditionId": "cond_3",
                "category": "crypto",
                "tags": ["bitcoin"]
            }
        ]

        filtered = filter_active_btc_markets(raw_markets, max_spread_pct=5.0, min_hours_to_expiry=1.0)
        # Only first market should pass (active, BTC, spread=10% > 5% so actually none pass)
        # Wait, spread is 10% which exceeds max_spread_pct=5%
        # Let's adjust
        filtered = filter_active_btc_markets(raw_markets, max_spread_pct=15.0, min_hours_to_expiry=1.0)
        assert len(filtered) == 1
        assert filtered[0].id == "1"


class TestOrderBook:
    """Test order book fetching and calculations."""

    def test_calculate_mid_price(self):
        """Test mid price calculation."""
        ob = OrderBook(
            token_id="test",
            bids=[[0.50, 100], [0.49, 200]],
            asks=[[0.51, 100], [0.52, 200]],
            timestamp=int(time.time() * 1000),
            min_order_size=1,
            tick_size=0.001
        )
        mid = calculate_mid_price(ob)
        assert mid == 0.505

    def test_calculate_spread_bps(self):
        """Test spread in basis points."""
        ob = OrderBook(
            token_id="test",
            bids=[[0.50, 100]],
            asks=[[0.51, 100]],
            timestamp=int(time.time() * 1000),
            min_order_size=1,
            tick_size=0.001
        )
        spread_bps = calculate_spread_bps(ob)
        # spread = 0.01, mid = 0.505, bps = (0.01/0.505)*10000 ≈ 198
        assert spread_bps is not None
        assert 190 < spread_bps < 210

    def test_calculate_mid_price_empty_book(self):
        """Test mid price with empty book."""
        ob = OrderBook(
            token_id="test",
            bids=[],
            asks=[],
            timestamp=int(time.time() * 1000),
            min_order_size=1,
            tick_size=0.001
        )
        mid = calculate_mid_price(ob)
        assert mid is None


class TestEdgeCalculation:
    """Test edge calculation."""

    def test_get_market_edge_up_market(self):
        """Test edge for up market with UP prediction."""
        market = Market(
            id="1",
            question="Will Bitcoin price go above $100k?",
            slug="btc-above-100k",
            end_date_iso="2030-12-31T23:59:59Z",
            active=True,
            closed=False,
            volume=1000000,
            spread=1.0,
            yes_price=0.50,
            no_price=0.50,
            yes_token_id="yes_1",
            no_token_id="no_1",
            condition_id="cond_1",
            category="crypto",
            tags=["bitcoin"]
        )
        edge = get_market_edge(market, predictor_direction=1)  # UP
        assert edge["favored_side"] == "YES"
        assert edge["has_edge"] is True
        assert edge["edge_bps"] > 0

    def test_get_market_edge_down_market(self):
        """Test edge for down market with DOWN prediction."""
        market = Market(
            id="1",
            question="Will Bitcoin price drop below $50k?",
            slug="btc-below-50k",
            end_date_iso="2030-12-31T23:59:59Z",
            active=True,
            closed=False,
            volume=1000000,
            spread=1.0,
            yes_price=0.50,
            no_price=0.50,
            yes_token_id="yes_1",
            no_token_id="no_1",
            condition_id="cond_1",
            category="crypto",
            tags=["bitcoin"]
        )
        edge = get_market_edge(market, predictor_direction=-1)  # DOWN
        assert edge["favored_side"] == "YES"
        assert edge["has_edge"] is True

    def test_get_market_edge_flat(self):
        """Test edge for FLAT prediction."""
        market = Market(
            id="1",
            question="Will Bitcoin hit $100k?",
            slug="btc-100k",
            end_date_iso="2030-12-31T23:59:59Z",
            active=True,
            closed=False,
            volume=1000000,
            spread=1.0,
            yes_price=0.50,
            no_price=0.50,
            yes_token_id="yes_1",
            no_token_id="no_1",
            condition_id="cond_1",
            category="crypto",
            tags=["bitcoin"]
        )
        edge = get_market_edge(market, predictor_direction=0)  # FLAT
        assert edge["favored_side"] is None
        assert edge["has_edge"] is False


class TestPaperTrading:
    """Test paper trading functionality."""

    def test_get_pnl_summary_empty(self):
        """Test PnL summary with no trades."""
        summary = get_pnl_summary()
        assert summary["total_pnl"] == 0
        assert summary["open_count"] == 0
        assert summary["closed_count"] == 0

    def test_scan_markets_returns_list(self):
        """Test scan_markets returns a list."""
        opps = scan_markets(predictor_direction=1)
        assert isinstance(opps, list)


# Import time for timestamp tests
import time

if __name__ == "__main__":
    pytest.main([__file__, "-v"])