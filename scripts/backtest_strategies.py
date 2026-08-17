#!/usr/bin/env python3
"""
Strategy Backtest Script

Backtests the 6 trading strategies against historical Binance data
to validate which strategy performs best before live paper trading.

Simulates Polymarket markets based on historical BTC price movements
and evaluates strategy PnL, win rate, Sharpe ratio, etc.
"""

import argparse
import json
import os
import sys
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.binance_feed import (
    calculate_order_book_imbalance,
    get_klines_last_30_days,
)
from src.config import get_config
from src.direction_predictor import (
    MODEL_PATH,
    DirectionPredictor,
)
from src.strategies import (
    STRATEGIES,
    StrategySignal,
    run_all_strategies,
)

# Load configuration
_backtest_config = get_config("backtest") or {}
DEFAULT_LOOKBACK_DAYS = _backtest_config.get("lookback_days", 7)
DEFAULT_STEP_MINUTES = _backtest_config.get("step_minutes", 5)
DEFAULT_INITIAL_BANKROLL = _backtest_config.get("initial_bankroll", 10000.0)
DEFAULT_MAX_POSITIONS = _backtest_config.get("max_positions", 3)
DEFAULT_MARKET_SPREAD_BPS = _backtest_config.get("market_spread_bps", 200)  # 2% spread


class SimulatedMarket:
    """Simulates a Polymarket market for a given price and time."""

    def __init__(
        self,
        market_id: str,
        question: str,
        current_price: float,
        target_price: float,
        expiry_minutes: int,
        spread_bps: float = 200,
    ):
        self.market_id = market_id
        self.question = question
        self.current_price = current_price
        self.target_price = target_price
        self.expiry_minutes = expiry_minutes
        self.spread_bps = spread_bps

        # Simulate market prices (YES/NO) based on distance to target
        # If target > current: YES = bet on price going up
        # Market price reflects implied probability
        distance_pct = (target_price - current_price) / current_price

        # Base probability from distance (simplified)
        # For UP market (target > current): YES = price goes up, prob < 0.5
        # For DOWN market (target < current): YES = price goes down, prob > 0.5
        # Formula: base_prob = 0.5 - distance_pct * 10 works for both
        base_prob = 0.5 - distance_pct * 10  # Rough heuristic

        base_prob = np.clip(base_prob, 0.1, 0.9)

        # Apply spread
        half_spread = spread_bps / 10000 / 2
        self.yes_price = base_prob + half_spread
        self.no_price = (1 - base_prob) + half_spread

        # Normalize
        total = self.yes_price + self.no_price
        self.yes_price /= total
        self.no_price /= total

    def to_opportunity(self, predictor_result: dict[str, Any]) -> dict[str, Any]:
        """Convert to opportunity format expected by strategies."""
        predictor_dir = predictor_result.get("prediction", 0)
        predictor_conf = predictor_result.get("confidence", 0.5)

        # Fair probability from predictor
        if predictor_dir == 1:  # UP
            fair_prob = predictor_conf
        elif predictor_dir == -1:  # DOWN
            fair_prob = 1 - predictor_conf
        else:
            fair_prob = 0.5

        # Determine which side is favored
        if predictor_dir == 1:
            favored_side = "YES" if self.target_price > self.current_price else "NO"
            market_price = self.yes_price if favored_side == "YES" else self.no_price
        elif predictor_dir == -1:
            favored_side = "YES" if self.target_price < self.current_price else "NO"
            market_price = self.yes_price if favored_side == "YES" else self.no_price
        else:
            favored_side = None
            market_price = 0.5

        # Edge calculation
        edge_bps = (fair_prob - market_price) * 10000
        has_edge = edge_bps > 0

        return {
            "market_id": self.market_id,
            "question": self.question,
            "yes_price": self.yes_price,
            "no_price": self.no_price,
            "mid_price": (self.yes_price + self.no_price) / 2,
            "spread_bps": self.spread_bps,
            "expiry_minutes": self.expiry_minutes,
            "edge_analysis": {
                "edge_bps": edge_bps,
                "has_edge": has_edge,
                "favored_side": favored_side,
                "fair_prob": fair_prob,
                "market_price": market_price,
                "predictor_direction": predictor_dir,
                "predictor_confidence": predictor_conf,
            },
        }


class BacktestEngine:
    """Runs strategy backtest on historical data."""

    def __init__(
        self,
        klines_df: pd.DataFrame,
        predictor: DirectionPredictor,
        initial_bankroll: float = 10000.0,
        max_positions: int = 3,
        market_spread_bps: float = 200,
        step_minutes: int = 5,
    ):
        self.klines_df = klines_df
        self.predictor = predictor
        self.initial_bankroll = initial_bankroll
        self.bankroll = initial_bankroll
        self.max_positions = max_positions
        self.market_spread_bps = market_spread_bps
        self.step_minutes = step_minutes

        # Track positions and trades
        self.open_positions: list[dict[str, Any]] = []
        self.closed_trades: list[dict[str, Any]] = []
        self.equity_curve: list[dict[str, Any]] = []

        # Strategy performance tracking
        self.strategy_stats: dict[str, dict[str, Any]] = {
            name: {"trades": 0, "wins": 0, "total_pnl": 0.0, "total_size": 0.0}
            for name in STRATEGIES.keys()
        }

    def simulate_market_at_time(
        self, timestamp: pd.Timestamp, current_price: float, predictor_result: dict[str, Any]
    ) -> SimulatedMarket:
        """Create a simulated market at the given timestamp."""
        # Create market: "Will BTC be above current_price in X minutes?"
        # This is a simple at-the-money market
        target_price = current_price

        market_id = f"sim_{int(timestamp.timestamp())}"
        question = f"Will BTC be above ${current_price:,.0f} in {self.step_minutes} minutes?"

        return SimulatedMarket(
            market_id=market_id,
            question=question,
            current_price=current_price,
            target_price=target_price,
            expiry_minutes=self.step_minutes,
            spread_bps=self.market_spread_bps,
        )

    def get_future_price(self, timestamp: pd.Timestamp) -> float | None:
        """Get the price at expiry (step_minutes later)."""
        expiry = timestamp + timedelta(minutes=self.step_minutes)
        # Find the closest kline
        future_klines = self.klines_df[self.klines_df.index >= expiry]
        if len(future_klines) > 0:
            return float(future_klines.iloc[0]["close"])
        return None

    def resolve_position(self, position: dict[str, Any], future_price: float) -> float:
        """Resolve a position and return PnL."""
        market = position["market"]
        side: str = position["side"]
        size: float = position["size"]
        entry_price: float = position["entry_price"]

        # Determine outcome
        if market.target_price > market.current_price:
            # Market was "price goes UP"
            outcome_yes = future_price > market.target_price
        else:
            # Market was "price goes DOWN"
            outcome_yes = future_price < market.target_price

        won = outcome_yes if side == "YES" else not outcome_yes

        # PnL: if won, get (1 - entry_price) * size; if lost, lose entry_price * size
        if won:
            pnl = (1.0 - entry_price) * size
        else:
            pnl = -entry_price * size

        return float(pnl)

    def run_backtest(self, start_idx: int = 0, max_steps: int | None = None) -> dict[str, Any]:
        """Run the backtest simulation."""
        print(f"Starting backtest from index {start_idx}...")
        print(f"Total klines: {len(self.klines_df)}")
        print(f"Step: {self.step_minutes} minutes, Max positions: {self.max_positions}")
        print(f"Initial bankroll: ${self.initial_bankroll:,.2f}")
        print(f"Market spread: {self.market_spread_bps} bps")

        end_idx = len(self.klines_df) - self.step_minutes
        if max_steps:
            end_idx = min(end_idx, start_idx + max_steps * self.step_minutes)

        step_count = 0
        for idx in range(start_idx, end_idx, self.step_minutes):
            if step_count % 100 == 0:
                print(
                    f"  Step {step_count}: idx={idx}, bankroll=${self.bankroll:,.2f}, open_positions={len(self.open_positions)}"
                )

            timestamp = self.klines_df.index[idx]
            current_price = float(self.klines_df.iloc[idx]["close"])

            # Get historical data up to this point for feature building
            historical_df = self.klines_df.iloc[: idx + 1]

            # Get prediction from loaded model (it calls build_features internally)
            try:
                predictor_result = self.predictor.predict_live(
                    historical_df, order_book_imbalance=0.0
                )

            except Exception as e:
                print(f"    Error getting prediction: {e}")
                continue

            # Create simulated market
            market = self.simulate_market_at_time(timestamp, current_price, predictor_result)
            opportunity = market.to_opportunity(predictor_result)

            # Run strategies
            signals_by_strategy = run_all_strategies([opportunity], predictor_result)

            # Execute signals (respecting max positions)
            total_signals = sum(len(s) for s in signals_by_strategy.values())
            if total_signals > 0 and len(self.open_positions) < self.max_positions:
                # Collect all signals and sort by edge
                all_signals: list[StrategySignal] = []
                for signals in signals_by_strategy.values():
                    all_signals.extend(signals)

                # Sort by edge descending
                all_signals.sort(key=lambda s: s.edge_bps, reverse=True)

                # Take top signals up to max_positions
                for signal in all_signals[: self.max_positions - len(self.open_positions)]:
                    # Determine entry price based on side
                    entry_price = market.yes_price if signal.side == "YES" else market.no_price

                    position = {
                        "market": market,
                        "signal": signal,
                        "side": signal.side,
                        "size": signal.size,
                        "entry_price": entry_price,
                        "entry_time": timestamp,
                        "expiry_time": timestamp + timedelta(minutes=self.step_minutes),
                        "strategy": signal.strategy_name,
                    }
                    self.open_positions.append(position)

                    # Update strategy stats
                    self.strategy_stats[signal.strategy_name]["trades"] += 1
                    self.strategy_stats[signal.strategy_name]["total_size"] += signal.size

            # Resolve expired positions
            new_open = []
            for pos in self.open_positions:
                if timestamp >= pos["expiry_time"]:
                    future_price = self.get_future_price(pos["entry_time"])
                    if future_price is not None:
                        pnl = self.resolve_position(pos, future_price)
                        self.bankroll += pnl

                        won = pnl > 0
                        self.closed_trades.append(
                            {
                                "entry_time": pos["entry_time"].isoformat(),
                                "exit_time": timestamp.isoformat(),
                                "strategy": pos["strategy"],
                                "side": pos["side"],
                                "size": pos["size"],
                                "entry_price": pos["entry_price"],
                                "exit_price": future_price,
                                "pnl": pnl,
                                "won": won,
                                "market_question": pos["market"].question,
                            }
                        )

                        # Update strategy stats
                        stats = self.strategy_stats[pos["strategy"]]
                        stats["total_pnl"] += pnl
                        if won:
                            stats["wins"] += 1
                    else:
                        # Could not resolve, keep open
                        new_open.append(pos)
                else:
                    new_open.append(pos)

            self.open_positions = new_open

            # Record equity
            self.equity_curve.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "bankroll": self.bankroll,
                    "open_positions": len(self.open_positions),
                }
            )

            step_count += 1

        # Resolve any remaining open positions at the end
        print(f"\nResolving {len(self.open_positions)} remaining open positions...")
        final_timestamp = self.klines_df.index[-1]
        final_price = float(self.klines_df.iloc[-1]["close"])

        for pos in self.open_positions:
            pnl = self.resolve_position(pos, final_price)
            self.bankroll += pnl
            won = pnl > 0
            self.closed_trades.append(
                {
                    "entry_time": pos["entry_time"].isoformat(),
                    "exit_time": final_timestamp.isoformat(),
                    "strategy": pos["strategy"],
                    "side": pos["side"],
                    "size": pos["size"],
                    "entry_price": pos["entry_price"],
                    "exit_price": final_price,
                    "pnl": pnl,
                    "won": won,
                    "market_question": pos["market"].question,
                }
            )
            stats = self.strategy_stats[pos["strategy"]]
            stats["total_pnl"] += pnl
            if won:
                stats["wins"] += 1

        return self.generate_results()

    def generate_results(self) -> dict[str, Any]:
        """Generate comprehensive backtest results."""
        total_trades = len(self.closed_trades)
        winning_trades = sum(1 for t in self.closed_trades if t["won"])
        total_pnl = sum(t["pnl"] for t in self.closed_trades)
        total_volume = sum(t["size"] for t in self.closed_trades)

        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        roi = (self.bankroll - self.initial_bankroll) / self.initial_bankroll * 100

        # Calculate Sharpe ratio from equity curve
        if len(self.equity_curve) > 1:
            returns = pd.Series([e["bankroll"] for e in self.equity_curve]).pct_change().dropna()
            if returns.std() > 0:
                sharpe = returns.mean() / returns.std() * np.sqrt(252 * 24 * 60 / self.step_minutes)
            else:
                sharpe = 0
        else:
            sharpe = 0

        # Max drawdown
        equity_values = [e["bankroll"] for e in self.equity_curve]
        if equity_values:
            peak = equity_values[0]
            max_dd = 0
            for val in equity_values:
                if val > peak:
                    peak = val
                dd = (peak - val) / peak * 100
                if dd > max_dd:
                    max_dd = dd
        else:
            max_dd = 0

        # Per-strategy results
        strategy_results = {}
        for name, stats in self.strategy_stats.items():
            trades = stats["trades"]
            if trades > 0:
                strategy_results[name] = {
                    "trades": trades,
                    "wins": stats["wins"],
                    "win_rate": stats["wins"] / trades,
                    "total_pnl": stats["total_pnl"],
                    "avg_pnl_per_trade": stats["total_pnl"] / trades,
                    "total_size": stats["total_size"],
                    "roi_pct": stats["total_pnl"] / self.initial_bankroll * 100,
                }
            else:
                strategy_results[name] = {
                    "trades": 0,
                    "wins": 0,
                    "win_rate": 0,
                    "total_pnl": 0,
                    "avg_pnl_per_trade": 0,
                    "total_size": 0,
                    "roi_pct": 0,
                }

        return {
            "summary": {
                "initial_bankroll": self.initial_bankroll,
                "final_bankroll": self.bankroll,
                "total_pnl": total_pnl,
                "roi_pct": roi,
                "total_trades": total_trades,
                "winning_trades": winning_trades,
                "win_rate": win_rate,
                "total_volume": total_volume,
                "sharpe_ratio": sharpe,
                "max_drawdown_pct": max_dd,
                "steps_simulated": len(self.equity_curve),
            },
            "strategies": strategy_results,
            "equity_curve": self.equity_curve[-100:],  # Last 100 points
            "trades": self.closed_trades[-50:],  # Last 50 trades
        }


def load_or_fetch_data(lookback_days: int, use_cached: bool = True) -> pd.DataFrame:
    """Load historical klines data."""
    cache_file = f"data/klines_{lookback_days}d.parquet"

    if use_cached and os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}...")
        df = pd.read_parquet(cache_file)
        print(f"Loaded {len(df)} klines")
        return df

    print(f"Fetching {lookback_days} days of 1m klines from Binance...")
    klines = get_klines_last_30_days("1m")  # Always fetches 30 days, we'll slice
    print(f"Got {len(klines)} klines")

    # Convert to DataFrame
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

    # Slice to requested lookback days
    if lookback_days < 30:
        cutoff = df.index[-1] - timedelta(days=lookback_days)
        df = df[df.index >= cutoff]
        print(f"Sliced to last {lookback_days} days: {len(df)} klines")

    # Cache for future runs
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    df.to_parquet(cache_file)
    print(f"Cached to {cache_file}")

    return df


def load_predictor(model_path: str = MODEL_PATH) -> DirectionPredictor:
    """Load the trained predictor model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run direction_predictor.py first."
        )

    print(f"Loading model from {model_path}...")
    predictor = DirectionPredictor.load(model_path)
    print(f"Loaded model: {predictor.best_model_name} (Sharpe: {predictor.best_sharpe:.4f})")
    return predictor


def save_results(results: dict[str, Any], output_file: str) -> None:
    """Save backtest results to JSON."""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Convert numpy types to Python types for JSON serialization
    def convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    results = convert(results)

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_file}")


def print_results(results: dict[str, Any]) -> None:
    """Print formatted backtest results."""
    summary = results["summary"]
    strategies = results["strategies"]

    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"Initial Bankroll: ${summary['initial_bankroll']:,.2f}")
    print(f"Final Bankroll:   ${summary['final_bankroll']:,.2f}")
    print(f"Total PnL:        ${summary['total_pnl']:,.2f}")
    print(f"ROI:              {summary['roi_pct']:.2f}%")
    print(f"Total Trades:     {summary['total_trades']}")
    print(f"Winning Trades:   {summary['winning_trades']}")
    print(f"Win Rate:         {summary['win_rate']:.2%}")
    print(f"Total Volume:     ${summary['total_volume']:,.2f}")
    print(f"Sharpe Ratio:     {summary['sharpe_ratio']:.4f}")
    print(f"Max Drawdown:     {summary['max_drawdown_pct']:.2f}%")
    print(f"Steps Simulated:  {summary['steps_simulated']}")

    print("\n" + "-" * 60)
    print("PER-STRATEGY PERFORMANCE")
    print("-" * 60)
    print(
        f"{'Strategy':<20} {'Trades':>8} {'Wins':>6} {'Win%':>7} {'PnL':>12} {'Avg PnL':>10} {'ROI%':>8}"
    )
    print("-" * 60)

    # Sort by total PnL
    sorted_strategies = sorted(strategies.items(), key=lambda x: x[1]["total_pnl"], reverse=True)

    for name, stats in sorted_strategies:
        print(
            f"{name:<20} {stats['trades']:>8} {stats['wins']:>6} "
            f"{stats['win_rate']:>6.1%} ${stats['total_pnl']:>11,.2f} "
            f"${stats['avg_pnl_per_trade']:>9,.2f} {stats['roi_pct']:>7.2f}%"
        )

    print("-" * 60)

    # Best strategy
    best = sorted_strategies[0]
    print(
        f"\nBest Strategy: {best[0]} (PnL: ${best[1]['total_pnl']:,.2f}, ROI: {best[1]['roi_pct']:.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest trading strategies on historical data")
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help=f"Days of historical data (default: {DEFAULT_LOOKBACK_DAYS})",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=DEFAULT_STEP_MINUTES,
        help=f"Step size in minutes (default: {DEFAULT_STEP_MINUTES})",
    )
    parser.add_argument(
        "--bankroll",
        type=float,
        default=DEFAULT_INITIAL_BANKROLL,
        help=f"Initial bankroll (default: {DEFAULT_INITIAL_BANKROLL})",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=DEFAULT_MAX_POSITIONS,
        help=f"Max concurrent positions (default: {DEFAULT_MAX_POSITIONS})",
    )
    parser.add_argument(
        "--spread",
        type=float,
        default=DEFAULT_MARKET_SPREAD_BPS,
        help=f"Market spread in bps (default: {DEFAULT_MARKET_SPREAD_BPS})",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Maximum steps to simulate (for quick testing)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=_backtest_config.get("model_path", MODEL_PATH),
        help=f"Path to trained model (default: {_backtest_config.get('model_path', MODEL_PATH)})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=_backtest_config.get("output_file", "data/backtest_results.json"),
        help="Output file for results",
    )
    parser.add_argument("--no-cache", action="store_true", help="Don't use cached klines data")
    parser.add_argument(
        "--train-model",
        action="store_true",
        default=_backtest_config.get("train_model", False),
        help="Train model from scratch before backtest",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("BTC DIRECTION TRADER - STRATEGY BACKTEST")
    print("=" * 60)

    # Load data
    klines_df = load_or_fetch_data(args.days, use_cached=not args.no_cache)

    # Load or train predictor
    if args.train_model:
        print("\nTraining model from scratch...")
        from src.binance_feed import get_order_book
        from src.direction_predictor import run_backtest as run_predictor_backtest

        # Use last 30 days for training
        all_klines = get_klines_last_30_days("1m")
        ob = get_order_book(limit=20)
        imbalance = calculate_order_book_imbalance(ob)
        run_predictor_backtest(all_klines, imbalance)

    predictor = load_predictor(args.model)

    # Run backtest
    engine = BacktestEngine(
        klines_df=klines_df,
        predictor=predictor,
        initial_bankroll=args.bankroll,
        max_positions=args.max_positions,
        market_spread_bps=args.spread,
        step_minutes=args.step,
    )

    results = engine.run_backtest(max_steps=args.max_steps)

    # Print and save results
    print_results(results)
    save_results(results, args.output)

    print("\nBacktest complete!")


if __name__ == "__main__":
    main()
