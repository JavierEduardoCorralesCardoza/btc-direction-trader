"""
Polymarket Paper Trader for BTC markets.
Uses public Gamma API and CLOB API (no auth required).
"""

import requests
import json
import time
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path

# API Endpoints
GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

# Paper trading data file
PAPER_TRADES_FILE = "data/paper_trades.jsonl"


@dataclass
class Market:
    """Polymarket market representation."""
    id: str
    question: str
    slug: str
    end_date_iso: str
    active: bool
    closed: bool
    volume: float
    spread: float
    yes_price: float
    no_price: float
    yes_token_id: str
    no_token_id: str
    condition_id: str
    category: str
    tags: List[str]


@dataclass
class OrderBook:
    """Order book from CLOB API."""
    token_id: str
    bids: List[List[float]]  # [[price, size], ...]
    asks: List[List[float]]
    timestamp: int
    min_order_size: float
    tick_size: float


@dataclass
class PaperTrade:
    """Paper trade record."""
    timestamp: str
    market_id: str
    market_question: str
    side: str  # "YES" or "NO"
    price: float
    size: float
    edge_bps: float  # edge in basis points
    model: str
    strategy: str
    status: str = "OPEN"  # OPEN, CLOSED, RESOLVED
    pnl: float = 0.0
    resolved_price: Optional[float] = None
    resolved_at: Optional[str] = None


def fetch_gamma_markets(
    limit: int = 500,
    closed: bool = False,
    active: bool = True
) -> List[Dict[str, Any]]:
    """
    Fetch markets from Gamma API.

    Args:
        limit: Maximum number of markets to fetch
        closed: Filter by closed status
        active: Filter by active status

    Returns:
        List of market dictionaries
    """
    url = f"{GAMMA_API}/markets"
    params = {
        "limit": limit,
        "closed": str(closed).lower(),
        "active": str(active).lower(),
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def fetch_gamma_events(limit: int = 100) -> List[Dict[str, Any]]:
    """Fetch events from Gamma API."""
    url = f"{GAMMA_API}/events"
    params = {"limit": limit}
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def is_btc_market(market: Dict[str, Any]) -> bool:
    """
    Check if a market is related to Bitcoin/BTC.

    Args:
        market: Market dictionary from Gamma API

    Returns:
        True if market is BTC-related
    """
    question = market.get("question", "").lower()
    slug = market.get("slug", "").lower()
    category = market.get("category", "").lower()
    tags = [t.lower() for t in market.get("tags", [])]

    btc_keywords = ["bitcoin", "btc", "crypto", "ethereum", "eth"]
    # Check question, slug, category, and tags
    for keyword in btc_keywords:
        if keyword in question or keyword in slug or keyword in category or keyword in tags:
            return True

    # Also check outcomes for crypto terms
    outcomes = market.get("outcomes", [])
    for outcome in outcomes:
        outcome_lower = outcome.lower()
        for keyword in btc_keywords:
            if keyword in outcome_lower:
                return True

    return False


def parse_market(market: Dict[str, Any]) -> Optional[Market]:
    """
    Parse raw market data into Market object.

    Returns None if market is missing required fields.
    """
    try:
        # Get prices from outcomes
        outcomes = market.get("outcomes", [])
        outcome_prices = market.get("outcomePrices", [])

        if len(outcomes) < 2 or len(outcome_prices) < 2:
            return None

        # Parse prices (they come as strings)
        yes_price = float(outcome_prices[0]) if outcome_prices[0] else 0.5
        no_price = float(outcome_prices[1]) if outcome_prices[1] else 0.5

        # Calculate spread
        spread = abs(yes_price - no_price) * 100  # in percentage points

        # Get token IDs from clobTokenIds
        clob_token_ids = market.get("clobTokenIds", [])
        yes_token_id = clob_token_ids[0] if len(clob_token_ids) > 0 else ""
        no_token_id = clob_token_ids[1] if len(clob_token_ids) > 1 else ""

        # Parse end date
        end_date_iso = market.get("endDate", "")
        if end_date_iso:
            end_date_iso = end_date_iso.replace("Z", "+00:00")

        return Market(
            id=str(market.get("id", "")),
            question=market.get("question", ""),
            slug=market.get("slug", ""),
            end_date_iso=end_date_iso,
            active=market.get("active", False),
            closed=market.get("closed", False),
            volume=float(market.get("volume", 0)),
            spread=spread,
            yes_price=yes_price,
            no_price=no_price,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
            condition_id=market.get("conditionId", ""),
            category=market.get("category", ""),
            tags=market.get("tags", [])
        )
    except (KeyError, ValueError, IndexError) as e:
        return None


def filter_active_btc_markets(
    markets: List[Dict[str, Any]],
    max_spread_pct: float = 5.0,
    min_hours_to_expiry: float = 1.0
) -> List[Market]:
    """
    Filter markets for active BTC markets with tight spread and sufficient time to expiry.

    Args:
        markets: Raw markets from Gamma API
        max_spread_pct: Maximum spread in percentage points
        min_hours_to_expiry: Minimum hours until market expiry

    Returns:
        List of filtered Market objects
    """
    filtered = []
    now = datetime.now().astimezone()

    for raw_market in markets:
        market = parse_market(raw_market)
        if market is None:
            continue

        # Must be active and not closed
        if not market.active or market.closed:
            continue

        # Must be BTC-related
        if not is_btc_market(raw_market):
            continue

        # Check spread
        if market.spread >= max_spread_pct:
            continue

        # Check time to expiry
        try:
            end_date = datetime.fromisoformat(market.end_date_iso)
            if end_date.tzinfo is None:
                end_date = end_date.replace(tzinfo=now.tzinfo)
            hours_to_expiry = (end_date - now).total_seconds() / 3600
            if hours_to_expiry < min_hours_to_expiry:
                continue
        except (ValueError, TypeError):
            continue

        # Must have token IDs for CLOB
        if not market.yes_token_id or not market.no_token_id:
            continue

        filtered.append(market)

    return filtered


def fetch_order_book(token_id: str) -> Optional[OrderBook]:
    """
    Fetch order book for a token from CLOB API.

    Args:
        token_id: The token ID (outcome token)

    Returns:
        OrderBook object or None if failed
    """
    url = f"{CLOB_API}/book"
    params = {"token_id": token_id}

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        return OrderBook(
            token_id=token_id,
            bids=[[float(p), float(s)] for p, s in data.get("bids", [])],
            asks=[[float(p), float(s)] for p, s in data.get("asks", [])],
            timestamp=data.get("timestamp", int(time.time() * 1000)),
            min_order_size=float(data.get("min_order_size", 1)),
            tick_size=float(data.get("tick_size", 0.001))
        )
    except (requests.RequestException, ValueError, KeyError):
        return None


def calculate_mid_price(order_book: OrderBook) -> Optional[float]:
    """Calculate mid price from order book."""
    if not order_book.bids or not order_book.asks:
        return None

    best_bid = order_book.bids[0][0] if order_book.bids else 0
    best_ask = order_book.asks[0][0] if order_book.asks else 0

    if best_bid <= 0 or best_ask <= 0:
        return None

    return (best_bid + best_ask) / 2


def calculate_spread_bps(order_book: OrderBook) -> Optional[float]:
    """Calculate spread in basis points."""
    if not order_book.bids or not order_book.asks:
        return None

    best_bid = order_book.bids[0][0]
    best_ask = order_book.asks[0][0]

    if best_bid <= 0:
        return None

    mid = (best_bid + best_ask) / 2
    spread = best_ask - best_bid
    return (spread / mid) * 10000  # basis points


def get_market_edge(market: Market, predictor_direction: int) -> Dict[str, Any]:
    """
    Calculate edge for a market based on predictor direction.

    Args:
        market: Market object
        predictor_direction: 1 (UP), -1 (DOWN), 0 (FLAT)

    Returns:
        Dictionary with edge analysis for YES and NO sides
    """
    # For binary markets (YES/NO), we need to map direction to outcome
    # This depends on the market question phrasing
    question = market.question.lower()

    # Simple heuristic: if question asks "will price go up" or "price above X"
    up_keywords = ["above", "hit", "reach", "exceed", "surpass", "go up", "rise", "increase"]
    down_keywords = ["below", "under", "drop", "fall", "decrease", "go down"]

    is_up_market = any(kw in question for kw in up_keywords)
    is_down_market = any(kw in question for kw in down_keywords)

    # Map predictor to market side
    if predictor_direction == 1:  # UP
        if is_up_market:
            favored_side = "YES"
            favored_price = market.yes_price
        else:
            favored_side = "NO"
            favored_price = market.no_price
    elif predictor_direction == -1:  # DOWN
        if is_down_market:
            favored_side = "YES"
            favored_price = market.yes_price
        else:
            favored_side = "NO"
            favored_price = market.no_price
    else:  # FLAT
        # For flat, no clear edge
        favored_side = None
        favored_price = None

    # Calculate implied probability and fair value
    # Fair probability based on predictor confidence (simplified)
    if favored_side and favored_price:
        # Simple edge: if we believe true prob is 55% and market is 50%, edge = 5%
        implied_prob = favored_price
        fair_prob = 0.55  # Assume 55% confidence when predictor agrees
        edge_bps = (fair_prob - implied_prob) * 10000

        return {
            "favored_side": favored_side,
            "market_price": favored_price,
            "implied_prob": implied_prob,
            "fair_prob": fair_prob,
            "edge_bps": edge_bps,
            "has_edge": edge_bps > 0
        }

    return {
        "favored_side": None,
        "edge_bps": 0,
        "has_edge": False
    }


def save_paper_trade(trade: PaperTrade):
    """Append paper trade to JSONL file."""
    os.makedirs(os.path.dirname(PAPER_TRADES_FILE), exist_ok=True)

    with open(PAPER_TRADES_FILE, "a") as f:
        f.write(json.dumps(asdict(trade)) + "\n")


def load_paper_trades() -> List[PaperTrade]:
    """Load all paper trades from JSONL file."""
    trades = []
    if not os.path.exists(PAPER_TRADES_FILE):
        return trades

    with open(PAPER_TRADES_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                trades.append(PaperTrade(**data))

    return trades


def update_paper_trades_pnl():
    """
    Update PnL for open paper trades by checking market resolution.
    This would be called periodically (e.g., hourly).
    """
    trades = load_paper_trades()
    updated = False

    for trade in trades:
        if trade.status != "OPEN":
            continue

        # Fetch market resolution from Gamma API
        url = f"{GAMMA_API}/markets/{trade.market_id}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                market_data = response.json()
                if market_data.get("closed", False):
                    # Market resolved - calculate PnL
                    outcomes = market_data.get("outcomes", [])
                    outcome_prices = market_data.get("outcomePrices", [])

                    # Determine winning outcome
                    resolved_price = 0.0
                    if trade.side == "YES" and len(outcome_prices) > 0:
                        resolved_price = float(outcome_prices[0])
                    elif trade.side == "NO" and len(outcome_prices) > 1:
                        resolved_price = float(outcome_prices[1])

                    # PnL: (resolved_price - entry_price) * size
                    # If YES wins, resolved_price = 1.0, else 0.0
                    # For binary markets, winning outcome pays 1.0, losing pays 0.0
                    if resolved_price > 0.5:  # Our side won
                        trade.pnl = (1.0 - trade.price) * trade.size
                    else:  # Our side lost
                        trade.pnl = (0.0 - trade.price) * trade.size

                    trade.status = "RESOLVED"
                    trade.resolved_price = resolved_price
                    trade.resolved_at = datetime.now().isoformat()
                    updated = True

        except requests.RequestException:
            continue

    if updated:
        # Rewrite file with updated trades
        os.makedirs(os.path.dirname(PAPER_TRADES_FILE), exist_ok=True)
        with open(PAPER_TRADES_FILE, "w") as f:
            for trade in trades:
                f.write(json.dumps(asdict(trade)) + "\n")


def get_pnl_summary() -> Dict[str, Any]:
    """Get summary of paper trading PnL."""
    trades = load_paper_trades()

    total_pnl = sum(t.pnl for t in trades)
    open_trades = [t for t in trades if t.status == "OPEN"]
    closed_trades = [t for t in trades if t.status == "RESOLVED"]

    won = [t for t in closed_trades if t.pnl > 0]
    lost = [t for t in closed_trades if t.pnl < 0]

    return {
        "total_pnl": total_pnl,
        "open_count": len(open_trades),
        "closed_count": len(closed_trades),
        "won_count": len(won),
        "lost_count": len(lost),
        "win_rate": len(won) / len(closed_trades) if closed_trades else 0,
        "total_volume": sum(t.size * t.price for t in trades),
        "avg_edge_bps": sum(t.edge_bps for t in trades) / len(trades) if trades else 0
    }


def scan_markets(
    predictor_direction: int = 0,
    max_spread_pct: float = 5.0,
    min_hours_to_expiry: float = 1.0
) -> List[Dict[str, Any]]:
    """
    Scan Polymarket for BTC markets and calculate edges.

    Args:
        predictor_direction: 1=UP, -1=DOWN, 0=FLAT from direction predictor
        max_spread_pct: Maximum spread in percentage points
        min_hours_to_expiry: Minimum hours until expiry

    Returns:
        List of market opportunities with edge analysis
    """
    # Fetch markets from Gamma API
    raw_markets = fetch_gamma_markets(limit=500, closed=False, active=True)

    # Filter for active BTC markets
    btc_markets = filter_active_btc_markets(
        raw_markets,
        max_spread_pct=max_spread_pct,
        min_hours_to_expiry=min_hours_to_expiry
    )

    opportunities = []

    for market in btc_markets:
        # Fetch order books for both sides
        yes_ob = fetch_order_book(market.yes_token_id)
        no_ob = fetch_order_book(market.no_token_id)

        if not yes_ob or not no_ob:
            continue

        # Calculate mid prices and spreads
        yes_mid = calculate_mid_price(yes_ob)
        no_mid = calculate_mid_price(no_ob)
        yes_spread_bps = calculate_spread_bps(yes_ob)
        no_spread_bps = calculate_spread_bps(no_ob)

        # Get edge based on predictor
        edge_analysis = get_market_edge(market, predictor_direction)

        opportunity = {
            "market_id": market.id,
            "question": market.question,
            "end_date": market.end_date_iso,
            "volume": market.volume,
            "category": market.category,
            "yes_price": market.yes_price,
            "no_price": market.no_price,
            "yes_mid": yes_mid,
            "no_mid": no_mid,
            "yes_spread_bps": yes_spread_bps,
            "no_spread_bps": no_spread_bps,
            "predictor_direction": predictor_direction,
            "edge_analysis": edge_analysis,
            "timestamp": datetime.now().isoformat()
        }

        opportunities.append(opportunity)

    return opportunities


def place_paper_trade(
    market: Market,
    side: str,
    size: float,
    edge_bps: float,
    model: str,
    strategy: str
) -> PaperTrade:
    """
    Place a paper trade.

    Args:
        market: Market object
        side: "YES" or "NO"
        size: Position size in dollars
        edge_bps: Expected edge in basis points
        model: Model name used for prediction
        strategy: Strategy name

    Returns:
        PaperTrade object
    """
    price = market.yes_price if side == "YES" else market.no_price

    trade = PaperTrade(
        timestamp=datetime.now().isoformat(),
        market_id=market.id,
        market_question=market.question,
        side=side,
        price=price,
        size=size,
        edge_bps=edge_bps,
        model=model,
        strategy=strategy
    )

    save_paper_trade(trade)
    return trade


if __name__ == "__main__":
    # Quick test
    print("Testing Polymarket trader...")

    print("\nFetching markets from Gamma API...")
    markets = fetch_gamma_markets(limit=50)
    print(f"Got {len(markets)} markets")

    print("\nFiltering for BTC markets...")
    btc_markets = filter_active_btc_markets(markets)
    print(f"Found {len(btc_markets)} BTC markets")

    for m in btc_markets[:5]:
        print(f"  {m.question[:80]}... (spread={m.spread:.2f}%, volume=${m.volume:,.0f})")

    if btc_markets:
        print("\nFetching order book for first market...")
        ob = fetch_order_book(btc_markets[0].yes_token_id)
        if ob:
            print(f"  Bids: {len(ob.bids)}, Asks: {len(ob.asks)}")
            mid = calculate_mid_price(ob)
            spread = calculate_spread_bps(ob)
            print(f"  Mid: {mid:.4f}, Spread: {spread:.1f} bps")

    print("\nScanning for opportunities...")
    opps = scan_markets(predictor_direction=1)
    print(f"Found {len(opps)} opportunities")

    print("\nPaper trades file:", PAPER_TRADES_FILE)
    print("PnL Summary:", get_pnl_summary())