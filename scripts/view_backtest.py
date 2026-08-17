#!/usr/bin/env python3
"""
Utility script to view backtest results.
Reads data/backtest_results.json and displays formatted output.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def format_timestamp(ts: str) -> str:
    """Format ISO timestamp for display."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ts


def print_summary(summary: dict) -> None:
    """Print backtest summary."""
    print(f"\n{'='*60}")
    print("BACKTEST SUMMARY")
    print(f"{'='*60}")
    print(f"Initial Bankroll:     ${summary['initial_bankroll']:>12.2f}")
    print(f"Final Bankroll:       ${summary['final_bankroll']:>12.2f}")
    print(f"Total PnL:            ${summary['total_pnl']:>12.2f}")
    print(f"ROI:                  {summary['roi_pct']:>11.2f}%")
    print(f"Total Trades:         {summary['total_trades']:>12}")
    print(f"Winning Trades:       {summary['winning_trades']:>12}")
    print(f"Win Rate:             {summary['win_rate']:>11.1%}")
    print(f"Total Volume:         ${summary['total_volume']:>12.2f}")
    print(f"Sharpe Ratio:         {summary['sharpe_ratio']:>12.2f}")
    print(f"Max Drawdown:         {summary['max_drawdown_pct']:>11.2f}%")
    print(f"Steps Simulated:      {summary['steps_simulated']:>12}")


def print_strategy_breakdown(strategies: dict) -> None:
    """Print strategy breakdown."""
    print(f"\n{'='*90}")
    print("STRATEGY BREAKDOWN")
    print(f"{'='*90}")
    print(
        f"{'Strategy':<22}  {'Trades':>6}  {'Wins':>5}  {'Win%':>6}  {'Volume':>10}  {'PnL':>10}  {'ROI%':>7}"
    )
    print("-" * 90)

    for strategy, stats in sorted(
        strategies.items(), key=lambda x: x[1]["total_pnl"], reverse=True
    ):
        trades = stats["trades"]
        wins = stats["wins"]
        win_rate = (wins / trades * 100) if trades > 0 else 0
        volume = stats["total_size"]
        pnl = stats["total_pnl"]
        roi = stats["roi_pct"]

        print(
            f"{strategy:<22}  {trades:>6}  {wins:>5}  {win_rate:>5.1f}%  "
            f"${volume:>9.2f}  ${pnl:>9.2f}  {roi:>6.2f}%"
        )


def print_equity_curve(equity_curve: list[dict], limit: int | None = None) -> None:
    """Print equity curve."""
    if not equity_curve:
        return

    display_curve = equity_curve[-limit:] if limit else equity_curve

    print(f"\n{'='*70}")
    print(f"EQUITY CURVE ({len(display_curve)} of {len(equity_curve)} points)")
    print(f"{'='*70}")
    print(f"{'Timestamp':<20}  {'Bankroll':>12}  {'Open Pos':>8}")
    print("-" * 70)

    for point in display_curve:
        ts = format_timestamp(point["timestamp"])
        bankroll = point["bankroll"]
        open_pos = point["open_positions"]
        print(f"{ts:<20}  ${bankroll:>11.2f}  {open_pos:>8}")


def print_trades(trades: list[dict], limit: int | None = None) -> None:
    """Print individual trades."""
    if not trades:
        return

    display_trades = trades[-limit:] if limit else trades

    print(f"\n{'='*100}")
    print(f"TRADES ({len(display_trades)} of {len(trades)} total)")
    print(f"{'='*100}")
    print(
        f"{'#':>3}  {'Entry Time':<20}  {'Exit Time':<20}  {'Strategy':<18}  {'Side':<4}  "
        f"{'Size':>8}  {'Entry Px':>8}  {'Exit Px':>8}  {'PnL':>10}  {'Won'}"
    )
    print("-" * 100)

    for i, trade in enumerate(display_trades, 1):
        entry_ts = format_timestamp(trade["entry_time"])
        exit_ts = format_timestamp(trade["exit_time"])
        strategy = trade["strategy"][:16]
        side = trade["side"]
        size = trade["size"]
        entry_price = trade["entry_price"]
        exit_price = trade["exit_price"]
        pnl = trade["pnl"]
        won = "✓" if trade["won"] else "✗"

        print(
            f"{i:>3}  {entry_ts:<20}  {exit_ts:<20}  {strategy:<18}  {side:<4}  "
            f"${size:>7.2f}  {entry_price:>8.4f}  {exit_price:>8.4f}  ${pnl:>9.2f}  {won}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="View backtest results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results-file",
        type=str,
        default="data/backtest_results.json",
        help="Path to backtest results JSON file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Number of recent trades/equity points to display (0 for all)",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip summary",
    )
    parser.add_argument(
        "--no-strategies",
        action="store_true",
        help="Skip strategy breakdown",
    )
    parser.add_argument(
        "--no-equity",
        action="store_true",
        help="Skip equity curve",
    )
    parser.add_argument(
        "--no-trades",
        action="store_true",
        help="Skip trade details",
    )

    args = parser.parse_args()

    results_file = Path(args.results_file)
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        print("Run the backtest script first to generate results.")
        sys.exit(1)

    with open(results_file) as f:
        data = json.load(f)

    if not args.no_summary:
        print_summary(data["summary"])

    if not args.no_strategies:
        print_strategy_breakdown(data["strategies"])

    if not args.no_equity:
        print_equity_curve(
            data.get("equity_curve", []), limit=args.limit if args.limit > 0 else None
        )

    if not args.no_trades:
        print_trades(data.get("trades", []), limit=args.limit if args.limit > 0 else None)


if __name__ == "__main__":
    main()
