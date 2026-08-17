#!/usr/bin/env python3
"""
Trading Loop for BTC Direction Trader.
Runs every 5 minutes to scan markets and place paper trades.
Updates PnL every hour.
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from binance_feed import (
    calculate_order_book_imbalance,
    get_current_price,
    get_klines_as_dataframe,
    get_order_book,
)
from config import get_config, load_config
from direction_predictor import DirectionPredictor
from notifications import (
    notify_cycle_complete,
    notify_pnl_update,
    notify_trade_placed,
)
from polymarket_trader import (
    Market,
    PaperTrade,
    get_pnl_summary,
    place_paper_trade,
    scan_markets,
    update_paper_trades_pnl,
)
from strategies import (
    generate_strategy_report,
    run_all_strategies,
    save_strategy_comparison,
)

# Configuration defaults (will be overridden by config.yaml after load_config is called)
DEFAULT_SCAN_INTERVAL = 300  # 5 minutes
DEFAULT_PNL_UPDATE_INTERVAL = 3600  # 1 hour
DEFAULT_MIN_EDGE_BPS = 50.0
DEFAULT_BASE_TRADE_SIZE = 100.0  # dollars
DEFAULT_MAX_TRADES_PER_CYCLE = 3
DEFAULT_LOG_FILE = "logs/trading_loop.log"


# Logger (configured in main())
logger = logging.getLogger(__name__)


class TradingLoop:
    """Main trading loop controller."""

    def __init__(
        self,
        scan_interval: int = DEFAULT_SCAN_INTERVAL,
        pnl_update_interval: int = DEFAULT_PNL_UPDATE_INTERVAL,
        max_trades_per_cycle: int = DEFAULT_MAX_TRADES_PER_CYCLE,
        dry_run: bool = False,
    ):
        self.running = False
        self.predictor: DirectionPredictor | None = None
        self.last_pnl_update: float = 0.0
        self.cycle_count = 0
        self.total_trades_placed = 0
        self.scan_interval = scan_interval
        self.pnl_update_interval = pnl_update_interval
        self.max_trades_per_cycle = max_trades_per_cycle
        self.dry_run = dry_run

        # Health check config
        health_config = get_config("health_check")
        self.health_check_enabled = health_config.get("enabled", True)
        self.health_check_file = health_config.get("file_path", "logs/health_check.json")
        self.health_check_max_age = health_config.get("max_age_seconds", 600)

        # Load predictor
        self.load_predictor()

        # Signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum: int, frame: Any) -> None:
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.running = False

    def load_predictor(self) -> None:
        """Load the trained direction predictor."""
        try:
            model_path = "models/direction_model.pkl"
            if os.path.exists(model_path):
                self.predictor = DirectionPredictor.load(model_path)
                assert self.predictor is not None
                logger.info(
                    f"Loaded predictor: best_model={self.predictor.best_model_name}, "
                    f"best_sharpe={self.predictor.best_sharpe:.4f}"
                )
            else:
                logger.warning(f"Model not found at {model_path}, will run without predictor")
                self.predictor = None
        except Exception as e:
            logger.error(f"Failed to load predictor: {e}")
            self.predictor = None

    def get_prediction(self) -> dict[str, Any]:
        """Get direction prediction from the model."""
        if not self.predictor:
            return {
                "prediction": 0,
                "direction": "FLAT",
                "confidence": 0.0,
                "best_model": "none",
                "individual_probas": {},
            }

        # Type narrowing for mypy
        predictor = self.predictor
        assert predictor is not None

        try:
            # Get recent klines for feature building
            df = get_klines_as_dataframe(interval="1m", limit=200)

            # Get order book imbalance
            ob = get_order_book(limit=20)
            imbalance = calculate_order_book_imbalance(ob)

            # Make prediction
            result: dict[str, Any] = predictor.predict_live(df, imbalance)
            return result
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {
                "prediction": 0,
                "direction": "FLAT",
                "confidence": 0.0,
                "best_model": "error",
                "individual_probas": {},
            }

    def scan_and_trade(self, predictor_result: dict[str, Any]) -> list[dict[str, Any]]:
        """Scan markets and place trades based on strategy signals."""
        predictor_direction = predictor_result.get("prediction", 0)

        logger.info(
            f"Scanning markets with predictor direction: {predictor_result.get('direction')} "
            f"(confidence: {predictor_result.get('confidence', 0):.2%})"
        )

        # Scan for opportunities
        try:
            opportunities = scan_markets(
                predictor_direction=predictor_direction, max_spread_pct=5.0, min_hours_to_expiry=1.0
            )
        except Exception as e:
            logger.error(f"Market scan failed: {e}")
            return []

        if not opportunities:
            logger.info("No active BTC markets found matching criteria")
            return []

        logger.info(f"Found {len(opportunities)} active BTC market(s)")

        # Run all strategies
        signals_by_strategy = run_all_strategies(opportunities, predictor_result)

        # Generate and save comparison report
        report = generate_strategy_report(signals_by_strategy, opportunities, predictor_result)
        save_strategy_comparison(report)

        # Log strategy summary
        for name, signals in signals_by_strategy.items():
            if signals:
                logger.info(
                    f"  {name}: {len(signals)} signal(s), "
                    f"total_edge={sum(s.edge_bps for s in signals):.1f}bps, "
                    f"total_size=${sum(s.size for s in signals):.2f}"
                )

        # Collect all valid signals (flatten)
        all_signals = []
        for signals in signals_by_strategy.values():
            all_signals.extend(signals)

        if not all_signals:
            logger.info("No strategy generated trade signals")
            return []

        # Sort by edge_bps descending, take top N
        all_signals.sort(key=lambda s: s.edge_bps, reverse=True)
        selected_signals = all_signals[: self.max_trades_per_cycle]

        # Place paper trades
        placed_trades = []
        for trade_signal in selected_signals:
            # Find the market object
            market_data = next(
                (o for o in opportunities if o["market_id"] == trade_signal.market_id), None
            )
            if not market_data:
                continue

            market = Market(
                id=market_data["market_id"],
                question=market_data["question"],
                slug="",
                end_date_iso=market_data["end_date"],
                active=True,
                closed=False,
                volume=market_data["volume"],
                spread=abs(market_data["yes_price"] - market_data["no_price"]) * 100,
                yes_price=market_data["yes_price"],
                no_price=market_data["no_price"],
                yes_token_id="",
                no_token_id="",
                condition_id="",
                category=market_data.get("category", ""),
                tags=[],
            )

            if self.dry_run:
                # Get price from market for logging
                trade_price = market.yes_price if trade_signal.side == "YES" else market.no_price
                logger.info(
                    f"[DRY RUN] Would place trade: "
                    f"{trade_signal.strategy_name} | {trade_signal.side} {trade_signal.market_question[:60]}... | "
                    f"${trade_signal.size:.2f} @ {trade_price:.4f} | edge={trade_signal.edge_bps:.1f}bps | "
                    f"reason: {trade_signal.reason}"
                )
                # Create a mock trade for tracking
                mock_trade: PaperTrade = PaperTrade(
                    timestamp=datetime.now().isoformat(),
                    market_id=market.id,
                    market_question=market.question,
                    side=trade_signal.side,
                    price=trade_price,
                    size=trade_signal.size,
                    edge_bps=trade_signal.edge_bps,
                    model=trade_signal.strategy_name,
                    strategy=trade_signal.strategy_name,
                    status="OPEN",
                )
                placed_trades.append({"trade": mock_trade, "signal": trade_signal})
                self.total_trades_placed += 1
                # Notify trade placed (dry run)
                notify_trade_placed(
                    {
                        "mode": "dry_run",
                        "strategy": trade_signal.strategy_name,
                        "market_id": market.id,
                        "market_question": market.question[:100],
                        "side": trade_signal.side,
                        "size": trade_signal.size,
                        "price": trade_price,
                        "edge_bps": trade_signal.edge_bps,
                        "reason": trade_signal.reason,
                        "cycle": self.cycle_count,
                    }
                )
            else:
                try:
                    placed_trade = place_paper_trade(
                        market=market,
                        side=trade_signal.side,
                        size=trade_signal.size,
                        edge_bps=trade_signal.edge_bps,
                        model=trade_signal.strategy_name,
                        strategy=trade_signal.strategy_name,
                    )
                    placed_trades.append({"trade": placed_trade, "signal": trade_signal})
                    self.total_trades_placed += 1
                    logger.info(
                        f"PLACED TRADE #{self.total_trades_placed}: "
                        f"{trade_signal.strategy_name} | {trade_signal.side} {trade_signal.market_question[:60]}... | "
                        f"${trade_signal.size:.2f} @ {placed_trade.price:.4f} | edge={trade_signal.edge_bps:.1f}bps | "
                        f"reason: {trade_signal.reason}"
                    )
                    # Notify trade placed (live)
                    notify_trade_placed(
                        {
                            "mode": "live",
                            "strategy": trade_signal.strategy_name,
                            "market_id": market.id,
                            "market_question": market.question[:100],
                            "side": trade_signal.side,
                            "size": trade_signal.size,
                            "price": placed_trade.price,
                            "edge_bps": trade_signal.edge_bps,
                            "reason": trade_signal.reason,
                            "cycle": self.cycle_count,
                        }
                    )
                except Exception as e:
                    logger.error(f"Failed to place trade: {e}")

        return placed_trades

    def update_pnl(self) -> None:
        """Update PnL for open positions."""
        logger.info("Updating PnL for open positions...")
        try:
            update_paper_trades_pnl()
            summary = get_pnl_summary()
            logger.info(
                f"PnL Update: total=${summary['total_pnl']:.2f} | "
                f"open={summary['open_count']} | closed={summary['closed_count']} | "
                f"win_rate={summary['win_rate']:.1%} | "
                f"total_volume=${summary['total_volume']:.2f}"
            )
            # Notify PnL update
            notify_pnl_update(
                {
                    "total_pnl": summary["total_pnl"],
                    "open_positions": summary["open_count"],
                    "closed_positions": summary["closed_count"],
                    "win_rate": summary["win_rate"],
                    "total_volume": summary["total_volume"],
                    "realized_pnl": summary.get("realized_pnl", 0),
                    "unrealized_pnl": summary.get("unrealized_pnl", 0),
                    "cycle": self.cycle_count,
                }
            )
        except Exception as e:
            logger.error(f"PnL update failed: {e}")

    def run_cycle(self) -> None:
        """Run one trading cycle."""
        self.cycle_count += 1
        cycle_start = time.time()

        logger.info(f"\n{'='*60}")
        logger.info(f"CYCLE #{self.cycle_count} STARTED at {datetime.now().strftime('%H:%M:%S')}")
        logger.info(f"{'='*60}")

        # 1. Get current BTC price
        try:
            price = get_current_price()
            logger.info(f"Current BTC price: ${price:,.2f}")
        except Exception as e:
            logger.error(f"Failed to get price: {e}")
            price = 0

        # 2. Get direction prediction
        predictor_result = self.get_prediction()
        logger.info(
            f"Prediction: {predictor_result.get('direction')} "
            f"(confidence: {predictor_result.get('confidence', 0):.2%}) "
            f"[model: {predictor_result.get('best_model')}]"
        )

        # 3. Scan markets and place trades
        placed_trades = self.scan_and_trade(predictor_result)

        # 4. Update PnL if interval elapsed
        now = time.time()
        if now - self.last_pnl_update >= self.pnl_update_interval:
            self.update_pnl()
            self.last_pnl_update = now

        # Log cycle summary
        elapsed = time.time() - cycle_start
        logger.info(
            f"CYCLE #{self.cycle_count} COMPLETED in {elapsed:.1f}s | "
            f"Trades placed: {len(placed_trades)} | "
            f"Total trades: {self.total_trades_placed}"
        )

        # Notify cycle complete
        notify_cycle_complete(
            {
                "cycle": self.cycle_count,
                "duration_seconds": round(elapsed, 1),
                "trades_placed": len(placed_trades),
                "total_trades": self.total_trades_placed,
                "btc_price": price,
                "prediction": predictor_result.get("direction"),
                "confidence": predictor_result.get("confidence", 0),
                "best_model": predictor_result.get("best_model"),
            }
        )

        # Write health check file
        self.write_health_check(
            price=price,
            prediction=predictor_result.get("direction") or "FLAT",
            confidence=predictor_result.get("confidence", 0),
            best_model=predictor_result.get("best_model") or "none",
            trades_placed=len(placed_trades),
            duration_seconds=round(elapsed, 1),
        )

    def write_health_check(
        self,
        price: float,
        prediction: str,
        confidence: float,
        best_model: str,
        trades_placed: int,
        duration_seconds: float,
    ) -> None:
        """Write health check file with current status."""
        if not self.health_check_enabled:
            return

        try:
            os.makedirs(os.path.dirname(self.health_check_file), exist_ok=True)
            health_data = {
                "timestamp": datetime.now().isoformat(),
                "cycle": self.cycle_count,
                "status": "healthy",
                "btc_price": price,
                "prediction": prediction,
                "confidence": confidence,
                "best_model": best_model,
                "trades_placed_this_cycle": trades_placed,
                "total_trades_placed": self.total_trades_placed,
                "cycle_duration_seconds": duration_seconds,
                "dry_run": self.dry_run,
            }
            with open(self.health_check_file, "w") as f:
                json.dump(health_data, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to write health check file: {e}")

    def run(self) -> None:
        """Main loop."""
        self.running = True
        self.last_pnl_update = time.time()

        logger.info("=" * 60)
        logger.info("BTC DIRECTION TRADER - PAPER TRADING LOOP STARTED")
        mode = "DRY RUN" if self.dry_run else "LIVE"
        logger.info(f"Mode: {mode}")
        logger.info(
            f"Scan interval: {self.scan_interval}s | PnL update: {self.pnl_update_interval}s"
        )
        logger.info("=" * 60)

        # Run initial PnL update
        self.update_pnl()

        while self.running:
            try:
                self.run_cycle()
            except Exception as e:
                logger.error(f"Cycle error: {e}")

            # Sleep until next cycle
            if self.running:
                logger.info(f"Sleeping {self.scan_interval}s until next cycle...")
                time.sleep(self.scan_interval)

        logger.info("Trading loop stopped")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="BTC Direction Trader - Paper Trading Loop",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--scan-interval",
        type=int,
        default=DEFAULT_SCAN_INTERVAL,
        help="Seconds between market scans (default: 300 = 5 minutes)",
    )
    parser.add_argument(
        "--pnl-update-interval",
        type=int,
        default=DEFAULT_PNL_UPDATE_INTERVAL,
        help="Seconds between PnL updates (default: 3600 = 1 hour)",
    )
    parser.add_argument(
        "--max-trades-per-cycle",
        type=int,
        default=DEFAULT_MAX_TRADES_PER_CYCLE,
        help="Maximum trades to place per scan cycle",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without placing actual paper trades (simulation only)",
    )
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit")
    parser.add_argument("--log-file", type=str, default=DEFAULT_LOG_FILE, help="Path to log file")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()

    # Load configuration from specified config file
    load_config(args.config)

    # Get config values after loading
    trading_config = get_config("trading")
    logging_config = get_config("logging")

    scan_interval = trading_config.get("scan_interval_seconds", DEFAULT_SCAN_INTERVAL)
    pnl_update_interval = trading_config.get(
        "pnl_update_interval_seconds", DEFAULT_PNL_UPDATE_INTERVAL
    )
    max_trades_per_cycle = trading_config.get("max_trades_per_cycle", DEFAULT_MAX_TRADES_PER_CYCLE)
    log_file = logging_config.get("file", DEFAULT_LOG_FILE)
    log_level = logging_config.get("level", "INFO")

    # Override with CLI args if provided (they have priority over config file)
    if args.scan_interval != DEFAULT_SCAN_INTERVAL:
        scan_interval = args.scan_interval
    if args.pnl_update_interval != DEFAULT_PNL_UPDATE_INTERVAL:
        pnl_update_interval = args.pnl_update_interval
    if args.max_trades_per_cycle != DEFAULT_MAX_TRADES_PER_CYCLE:
        max_trades_per_cycle = args.max_trades_per_cycle
    if args.log_file != DEFAULT_LOG_FILE:
        log_file = args.log_file
    if args.log_level != "INFO":
        log_level = args.log_level

    # Setup logging
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, log_level),
        format=logging_config.get("format", "%(asctime)s | %(levelname)-8s | %(message)s"),
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    loop = TradingLoop(
        scan_interval=scan_interval,
        pnl_update_interval=pnl_update_interval,
        max_trades_per_cycle=max_trades_per_cycle,
        dry_run=args.dry_run,
    )

    if args.once:
        loop.run_cycle()
    else:
        loop.run()


if __name__ == "__main__":
    main()
