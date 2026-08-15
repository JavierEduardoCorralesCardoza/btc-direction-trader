"""
Trading strategies for Polymarket paper trading.
Implements 6 different strategies to compare performance.
"""

import json
import os

# Import from existing modules
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from binance_feed import get_klines_as_dataframe


@dataclass
class StrategySignal:
    """Signal from a strategy for a specific market."""

    strategy_name: str
    market_id: str
    market_question: str
    side: str  # "YES", "NO", or "NONE"
    size: float  # Position size in dollars
    edge_bps: float
    confidence: float
    reason: str
    metadata: dict[str, Any]


STRATEGY_COMPARISON_FILE = "data/strategy_comparison.json"


def calculate_kelly_fraction(win_prob: float, win_payout: float, loss_payout: float = 1.0) -> float:
    """
    Calculate Kelly fraction for binary outcome.

    Args:
        win_prob: Probability of winning (0-1)
        win_payout: Payout if win (e.g., if you buy at 0.5 and win, payout = 1.0)
        loss_payout: Loss if lose (typically -1.0 * stake)

    Returns:
        Kelly fraction (0-1)
    """
    if win_prob <= 0 or win_payout <= 0:
        return 0.0

    # For binary bet: f = (bp - q) / b where b = net odds, p = win prob, q = 1-p
    # Here: buy at price P, if win get 1.0, if lose get 0.0
    # Net profit if win = (1 - P) * size, loss = P * size
    # So b = (1-P)/P
    b = win_payout / loss_payout if loss_payout > 0 else 0
    p = win_prob
    q = 1 - p

    kelly = (b * p - q) / b if b > 0 else 0
    return max(0.0, min(kelly, 1.0))  # Cap at 100%


def get_momentum_signal(df: pd.DataFrame, lookback: int = 3) -> float:
    """
    Calculate momentum from last N 5-minute candles.
    Returns: positive for up momentum, negative for down.
    """
    if len(df) < lookback:
        return 0.0

    # Resample to 5m if needed (assuming 1m data)
    if len(df) > 100:
        # Already have enough 1m data, compute 5m returns
        close_5m = df["close"].iloc[::5]  # Every 5th minute
    else:
        close_5m = df["close"]

    if len(close_5m) < lookback:
        return 0.0

    recent_returns = close_5m.pct_change().tail(lookback)
    mean_return: float = float(recent_returns.mean())
    return mean_return


def check_ensemble_agreement(predictor_result: dict[str, Any]) -> bool:
    """
    Check if all models agree on direction (non-FLAT).
    """
    individual = predictor_result.get("individual_probas", {})
    if not individual:
        return False

    directions = []
    for _model_name, probas in individual.items():
        # probas is [p_down, p_flat, p_up]
        pred_idx = probas.index(max(probas))
        pred_dir = pred_idx - 1  # Map 0,1,2 to -1,0,1
        if pred_dir != 0:  # Not FLAT
            directions.append(pred_dir)

    if not directions:
        return False

    # All non-FLAT predictions must agree
    return all(d == directions[0] for d in directions)


def get_ensemble_direction(predictor_result: dict[str, Any]) -> int:
    """Get the agreed direction from ensemble (1=UP, -1=DOWN, 0=FLAT/NO_AGREEMENT)."""
    individual = predictor_result.get("individual_probas", {})
    if not individual:
        return 0

    directions: list[int] = []
    for _model_name, probas in individual.items():
        pred_idx = probas.index(max(probas))
        pred_dir = pred_idx - 1
        if pred_dir != 0:
            directions.append(pred_dir)

    if not directions:
        return 0

    if all(d == directions[0] for d in directions):
        return int(directions[0])
    return 0


# ============================================================
# STRATEGY IMPLEMENTATIONS
# ============================================================


def strategy_edge_only(
    opportunity: dict[str, Any],
    predictor_result: dict[str, Any],
    min_edge_bps: float = 50.0,
    base_size: float = 100.0,
) -> StrategySignal | None:
    """
    Strategy 1: EdgeOnly
    Bet when edge > 50 bps regardless of direction.
    """
    edge_analysis = opportunity.get("edge_analysis", {})
    edge_bps = edge_analysis.get("edge_bps", 0)
    has_edge = edge_analysis.get("has_edge", False)
    favored_side = edge_analysis.get("favored_side")

    if has_edge and edge_bps > min_edge_bps and favored_side:
        return StrategySignal(
            strategy_name="EdgeOnly",
            market_id=opportunity["market_id"],
            market_question=opportunity["question"],
            side=favored_side,
            size=base_size,
            edge_bps=edge_bps,
            confidence=0.5,  # Neutral confidence
            reason=f"Edge {edge_bps:.1f} bps > {min_edge_bps} bps threshold",
            metadata={"min_edge_bps": min_edge_bps},
        )
    return None


def strategy_direction_confirmed(
    opportunity: dict[str, Any],
    predictor_result: dict[str, Any],
    min_edge_bps: float = 50.0,
    base_size: float = 100.0,
) -> StrategySignal | None:
    """
    Strategy 2: DirectionConfirmed
    Edge > 50 bps AND predictor confirms direction (non-FLAT).
    """
    edge_analysis = opportunity.get("edge_analysis", {})
    edge_bps = edge_analysis.get("edge_bps", 0)
    has_edge = edge_analysis.get("has_edge", False)
    favored_side = edge_analysis.get("favored_side")

    predictor_dir = predictor_result.get("prediction", 0)

    if has_edge and edge_bps > min_edge_bps and favored_side and predictor_dir != 0:
        # Check if predictor direction matches the market edge direction
        # (edge_analysis already maps predictor direction to favored_side)
        return StrategySignal(
            strategy_name="DirectionConfirmed",
            market_id=opportunity["market_id"],
            market_question=opportunity["question"],
            side=favored_side,
            size=base_size,
            edge_bps=edge_bps,
            confidence=predictor_result.get("confidence", 0.5),
            reason=f"Edge {edge_bps:.1f} bps + predictor confirms {predictor_result.get('direction')}",
            metadata={"min_edge_bps": min_edge_bps, "predictor_direction": predictor_dir},
        )
    return None


def strategy_kelly_quarter(
    opportunity: dict[str, Any],
    predictor_result: dict[str, Any],
    min_edge_bps: float = 50.0,
    base_bankroll: float = 10000.0,
    kelly_fraction: float = 0.25,  # 25% Kelly
) -> StrategySignal | None:
    """
    Strategy 3: KellyQuarter
    Size = 25% of Kelly fraction based on edge.
    """
    edge_analysis = opportunity.get("edge_analysis", {})
    edge_bps = edge_analysis.get("edge_bps", 0)
    has_edge = edge_analysis.get("has_edge", False)
    favored_side = edge_analysis.get("favored_side")
    market_price = edge_analysis.get("market_price", 0.5)

    if has_edge and edge_bps > min_edge_bps and favored_side:
        # Estimate win probability from edge
        # If edge_bps = (fair_prob - market_price) * 10000
        # Then fair_prob = market_price + edge_bps/10000
        fair_prob = edge_analysis.get("fair_prob", 0.55)

        # For binary market: buy at market_price, win pays 1.0, lose pays 0.0
        # Net odds b = (1 - market_price) / market_price
        # But Kelly formula: f = (p * b - q) / b where q = 1-p
        # Simplified: f = p - q/b = p - (1-p) * market_price / (1-market_price)

        kelly_full = calculate_kelly_fraction(
            win_prob=fair_prob, win_payout=1.0 - market_price, loss_payout=market_price
        )

        kelly_size = base_bankroll * kelly_full * kelly_fraction

        return StrategySignal(
            strategy_name="KellyQuarter",
            market_id=opportunity["market_id"],
            market_question=opportunity["question"],
            side=favored_side,
            size=max(kelly_size, 1.0),  # Minimum $1
            edge_bps=edge_bps,
            confidence=predictor_result.get("confidence", 0.5),
            reason=f"Kelly {kelly_fraction * 100:.0f}%: full_kelly={kelly_full:.3f}, size=${kelly_size:.2f}",
            metadata={
                "kelly_fraction": kelly_fraction,
                "full_kelly": kelly_full,
                "fair_prob": fair_prob,
                "market_price": market_price,
            },
        )
    return None


def strategy_momentum_edge(
    opportunity: dict[str, Any],
    predictor_result: dict[str, Any],
    min_edge_bps: float = 50.0,
    base_size: float = 100.0,
    momentum_threshold: float = 0.001,  # 0.1% per 5m candle
) -> StrategySignal | None:
    """
    Strategy 4: MomentumEdge
    Edge > 50 bps + momentum in last 3 5m candles.
    """
    edge_analysis = opportunity.get("edge_analysis", {})
    edge_bps = edge_analysis.get("edge_bps", 0)
    has_edge = edge_analysis.get("has_edge", False)
    favored_side = edge_analysis.get("favored_side")

    if not (has_edge and edge_bps > min_edge_bps and favored_side):
        return None

    # Fetch recent price data for momentum check
    try:
        df = get_klines_as_dataframe(interval="1m", limit=20)  # Last 20 minutes
        momentum = get_momentum_signal(df, lookback=3)

        # For momentum to confirm:
        # - UP market (favored YES on up-market) needs positive momentum
        # - DOWN market needs negative momentum
        question = opportunity["question"].lower()
        is_up_market = any(
            kw in question
            for kw in ["above", "hit", "reach", "exceed", "surpass", "go up", "rise", "increase"]
        )
        is_down_market = any(
            kw in question for kw in ["below", "under", "drop", "fall", "decrease", "go down"]
        )

        momentum_confirms = False
        if is_up_market and favored_side == "YES":
            momentum_confirms = momentum > momentum_threshold
        elif is_down_market and favored_side == "YES":
            momentum_confirms = momentum < -momentum_threshold
        elif is_up_market and favored_side == "NO":
            momentum_confirms = momentum < -momentum_threshold
        elif is_down_market and favored_side == "NO":
            momentum_confirms = momentum > momentum_threshold

        if momentum_confirms:
            return StrategySignal(
                strategy_name="MomentumEdge",
                market_id=opportunity["market_id"],
                market_question=opportunity["question"],
                side=favored_side,
                size=base_size,
                edge_bps=edge_bps,
                confidence=predictor_result.get("confidence", 0.5),
                reason=f"Edge {edge_bps:.1f} bps + momentum {momentum:.4f} confirms",
                metadata={"momentum": momentum, "momentum_threshold": momentum_threshold},
            )
    except Exception:
        pass

    return None


def strategy_contra_market(
    opportunity: dict[str, Any],
    predictor_result: dict[str, Any],
    min_edge_bps: float = 200.0,
    base_size: float = 50.0,  # Smaller size for contrarian
) -> StrategySignal | None:
    """
    Strategy 5: ContraMarket
    Edge > 200 bps AGAINST the market (contrarian).
    This means betting against the current market price when we have strong conviction.
    """
    edge_analysis = opportunity.get("edge_analysis", {})
    edge_bps = edge_analysis.get("edge_bps", 0)
    has_edge = edge_analysis.get("has_edge", False)
    favored_side = edge_analysis.get("favored_side")
    market_price = edge_analysis.get("market_price", 0.5)

    # For contra: we need HIGH edge (strong conviction) but we're going against
    # the "market consensus" - i.e., when market_price is extreme but we disagree
    if has_edge and edge_bps > min_edge_bps and favored_side:
        # Check if we're going against market flow
        # If market_price > 0.6 (market thinks YES likely) but we favor NO, that's contra
        # Or if market_price < 0.4 (market thinks NO likely) but we favor YES

        is_contra = False
        if favored_side == "YES" and market_price < 0.4:
            is_contra = True  # Market pessimistic, we're optimistic
        elif favored_side == "NO" and market_price > 0.6:
            is_contra = True  # Market optimistic, we're pessimistic

        if is_contra:
            return StrategySignal(
                strategy_name="ContraMarket",
                market_id=opportunity["market_id"],
                market_question=opportunity["question"],
                side=favored_side,
                size=base_size,
                edge_bps=edge_bps,
                confidence=predictor_result.get("confidence", 0.5),
                reason=f"Contra: edge {edge_bps:.1f} bps vs market price {market_price:.2f}",
                metadata={"market_price": market_price, "is_contra": True},
            )
    return None


def strategy_ensemble_only(
    opportunity: dict[str, Any],
    predictor_result: dict[str, Any],
    min_edge_bps: float = 0.0,  # Any positive edge
    base_size: float = 100.0,
) -> StrategySignal | None:
    """
    Strategy 6: EnsembleOnly
    All models agree on direction (non-FLAT) AND edge > 0.
    """
    edge_analysis = opportunity.get("edge_analysis", {})
    edge_bps = edge_analysis.get("edge_bps", 0)
    has_edge = edge_analysis.get("has_edge", False)
    favored_side = edge_analysis.get("favored_side")

    # Check ensemble agreement
    ensemble_agrees = check_ensemble_agreement(predictor_result)
    ensemble_dir = get_ensemble_direction(predictor_result)

    if ensemble_agrees and has_edge and edge_bps > min_edge_bps and favored_side:
        return StrategySignal(
            strategy_name="EnsembleOnly",
            market_id=opportunity["market_id"],
            market_question=opportunity["question"],
            side=favored_side,
            size=base_size,
            edge_bps=edge_bps,
            confidence=predictor_result.get("confidence", 0.5),
            reason=f"All models agree on {['DOWN', 'FLAT', 'UP'][ensemble_dir + 1]}, edge={edge_bps:.1f} bps",
            metadata={"ensemble_direction": ensemble_dir, "ensemble_agrees": True},
        )
    return None


# ============================================================
# STRATEGY REGISTRY AND RUNNER
# ============================================================

StrategyFunc = Callable[
    [dict[str, Any], dict[str, Any]],
    StrategySignal | None,
]

STRATEGIES: dict[str, StrategyFunc] = {
    "EdgeOnly": strategy_edge_only,
    "DirectionConfirmed": strategy_direction_confirmed,
    "KellyQuarter": strategy_kelly_quarter,
    "MomentumEdge": strategy_momentum_edge,
    "ContraMarket": strategy_contra_market,
    "EnsembleOnly": strategy_ensemble_only,
}


def run_all_strategies(
    opportunities: list[dict[str, Any]], predictor_result: dict[str, Any]
) -> dict[str, list[StrategySignal]]:
    """
    Run all strategies on current opportunities.

    Returns:
        Dict mapping strategy_name to list of signals
    """
    all_signals: dict[str, list[StrategySignal]] = {name: [] for name in STRATEGIES}

    for opp in opportunities:
        for name, strategy_fn in STRATEGIES.items():
            signal = strategy_fn(opp, predictor_result)
            if signal:
                all_signals[name].append(signal)

    return all_signals


def save_strategy_comparison(comparison_data: dict[str, Any]) -> None:
    """Save strategy comparison results to JSON."""
    os.makedirs(os.path.dirname(STRATEGY_COMPARISON_FILE), exist_ok=True)

    # Load existing data
    existing: dict[str, Any] = {}
    if os.path.exists(STRATEGY_COMPARISON_FILE):
        with open(STRATEGY_COMPARISON_FILE) as f:
            existing = json.load(f)

    # Append new comparison
    timestamp = datetime.now().isoformat()
    if "history" not in existing:
        existing["history"] = []

    existing["history"].append({"timestamp": timestamp, "data": comparison_data})

    # Keep last 100 entries
    existing["history"] = existing["history"][-100:]
    existing["last_updated"] = timestamp

    with open(STRATEGY_COMPARISON_FILE, "w") as f:
        json.dump(existing, f, indent=2)


def load_strategy_comparison() -> dict[str, Any]:
    """Load strategy comparison history."""
    if not os.path.exists(STRATEGY_COMPARISON_FILE):
        return {"history": []}

    with open(STRATEGY_COMPARISON_FILE) as f:
        data: dict[str, Any] = json.load(f)
        return data


def generate_strategy_report(
    signals_by_strategy: dict[str, list[StrategySignal]],
    opportunities: list[dict[str, Any]],
    predictor_result: dict[str, Any],
) -> dict[str, Any]:
    """Generate comparison report for current scan."""
    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "predictor": {
            "direction": predictor_result.get("direction"),
            "confidence": predictor_result.get("confidence"),
            "best_model": predictor_result.get("best_model"),
        },
        "markets_scanned": len(opportunities),
        "strategies": {},
    }

    for name, signals in signals_by_strategy.items():
        report["strategies"][name] = {
            "signals_count": len(signals),
            "total_edge_bps": sum(s.edge_bps for s in signals),
            "avg_edge_bps": sum(s.edge_bps for s in signals) / len(signals) if signals else 0,
            "total_size": sum(s.size for s in signals),
            "signals": [
                {
                    "market_id": s.market_id,
                    "question": s.market_question[:80],
                    "side": s.side,
                    "size": s.size,
                    "edge_bps": s.edge_bps,
                    "reason": s.reason,
                }
                for s in signals
            ],
        }

    return report


if __name__ == "__main__":
    # Quick test
    print("Testing strategies module...")

    # Test Kelly calculation
    kelly = calculate_kelly_fraction(0.55, 1.0, 1.0)
    print(f"Kelly fraction (55% win, 1:1 payout): {kelly:.4f}")

    kelly2 = calculate_kelly_fraction(0.6, 1.0, 1.0)
    print(f"Kelly fraction (60% win, 1:1 payout): {kelly2:.4f}")

    print("\nStrategies available:", list(STRATEGIES.keys()))
