#!/usr/bin/env python3
"""
Utility script to view paper trades and PnL summary.
Reads data/paper_trades.jsonl and displays formatted output.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from polymarket_trader import PaperTrade, get_pnl_summary, load_paper_trades


def format_timestamp(ts: str) -> str:
    """Format ISO timestamp for display."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ts


def print_trades(trades: list[PaperTrade], limit: int | None = None) -> None:
    """Print trades in a formatted table."""
    if not trades:
        print("No trades found.")
        return

    display_trades = trades[-limit:] if limit else trades

    print(f"\n{'='*120}")
    print(f"PAPER TRADES ({len(display_trades)} of {len(trades)} total)")
    print(f"{'='*120}")

    # Header
    print(
        f"{'#':>3}  {'Timestamp':<20}  {'Market':<35}  {'Side':<4}  {'Price':>8}  {'Size':>8}  {'Edge(bps)':>9}  {'Strategy':<20}  {'Status'}"
    )
    print("-" * 120)

    for i, trade in enumerate(display_trades, 1):
        market_q = trade.market_question[:33]
        side = trade.side
        price = trade.price
        size = trade.size
        edge = trade.edge_bps
        strategy = trade.strategy[:18]
        status = trade.status
        timestamp = format_timestamp(trade.timestamp)

        print(
            f"{i:>3}  {timestamp:<20}  {market_q:<35}  {side:<4}  {price:>8.4f}  "
            f"${size:>7.2f}  {edge:>9.1f}  {strategy:<20}  {status}"
        )


def print_pnl_summary() -> None:
    """Print PnL summary."""
    summary = get_pnl_summary()

    print(f"\n{'='*60}")
    print("PNL SUMMARY")
    print(f"{'='*60}")
    print(f"Total PnL:        ${summary['total_pnl']:>10.2f}")
    print(f"Open positions:   {summary['open_count']:>10}")
    print(f"Closed positions: {summary['closed_count']:>10}")
    print(f"Win rate:         {summary['win_rate']:>9.1%}")
    print(f"Total volume:     ${summary['total_volume']:>10.2f}")
    print(f"Realized PnL:     ${summary['realized_pnl']:>10.2f}")
    print(f"Unrealized PnL:   ${summary['unrealized_pnl']:>10.2f}")


def print_strategy_breakdown(trades: list[PaperTrade]) -> None:
    """Print PnL breakdown by strategy."""
    if not trades:
        return

    strategy_stats: dict[str, dict] = {}

    for trade in trades:
        strategy = trade.strategy
        pnl = trade.pnl
        status = trade.status

        if strategy not in strategy_stats:
            strategy_stats[strategy] = {
                "total_pnl": 0.0,
                "total_volume": 0.0,
                "trade_count": 0,
                "wins": 0,
                "losses": 0,
                "open": 0,
            }

        stats = strategy_stats[strategy]
        stats["trade_count"] += 1
        stats["total_volume"] += trade.size

        if status == "CLOSED" or status == "RESOLVED":
            stats["total_pnl"] += pnl
            if pnl > 0:
                stats["wins"] += 1
            else:
                stats["losses"] += 1
        else:
            stats["open"] += 1

    print(f"\n{'='*80}")
    print("STRATEGY BREAKDOWN (closed trades only)")
    print(f"{'='*80}")
    print(f"{'Strategy':<22}  {'Trades':>6}  {'Volume':>10}  {'PnL':>10}  {'Win%':>6}  {'Open':>4}")
    print("-" * 80)

    for strategy, stats in sorted(
        strategy_stats.items(), key=lambda x: x[1]["total_pnl"], reverse=True
    ):
        closed = stats["wins"] + stats["losses"]
        win_pct = (stats["wins"] / closed * 100) if closed > 0 else 0
        print(
            f"{strategy:<22}  {stats['trade_count']:>6}  ${stats['total_volume']:>9.2f}  "
            f"${stats['total_pnl']:>9.2f}  {win_pct:>5.1f}%  {stats['open']:>4}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="View paper trades and PnL summary",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--trades-file",
        type=str,
        default="data/paper_trades.jsonl",
        help="Path to paper trades JSONL file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of recent trades to display (0 for all)",
    )
    parser.add_argument(
        "--no-pnl",
        action="store_true",
        help="Skip PnL summary",
    )
    parser.add_argument(
        "--no-strategy",
        action="store_true",
        help="Skip strategy breakdown",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        help="Filter trades by strategy name",
    )
    parser.add_argument(
        "--status",
        type=str,
        choices=["OPEN", "CLOSED"],
        help="Filter trades by status",
    )

    args = parser.parse_args()

    trades_file = Path(args.trades_file)
    if not trades_file.exists():
        print(f"Trades file not found: {trades_file}")
        print("Run the trading loop first to generate paper trades.")
        sys.exit(1)

    # Temporarily override the default file path
    import polymarket_trader

    original_file = polymarket_trader.PAPER_TRADES_FILE
    polymarket_trader.PAPER_TRADES_FILE = str(trades_file)

    trades = load_paper_trades()

    # Restore original file path
    polymarket_trader.PAPER_TRADES_FILE = original_file

    # Apply filters
    if args.strategy:
        trades = [t for t in trades if t.strategy == args.strategy]
    if args.status:
        trades = [t for t in trades if t.status == args.status]

    if not trades:
        print("No trades match the specified filters.")
        return

    print_trades(trades, limit=args.limit if args.limit > 0 else None)

    if not args.no_pnl:
        print_pnl_summary()

    if not args.no_strategy:
        print_strategy_breakdown(trades)


if __name__ == "__main__":
    main()
