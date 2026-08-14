#!/usr/bin/env python3
"""
Trading Loop for BTC Direction Trader.
Runs every 5 minutes to scan markets and place paper trades.
Updates PnL every hour.
"""

import sys
import os
import time
import signal
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from binance_feed import (
    get_current_price,
    get_klines_as_dataframe,
    get_order_book,
    calculate_order_book_imbalance
)
from direction_predictor import DirectionPredictor, build_features
from polymarket_trader import (
    scan_markets,
    place_paper_trade,
    update_paper_trades_pnl,
    get_pnl_summary,
    Market,
    filter_active_btc_markets,
    fetch_gamma_markets,
    fetch_order_book,
    calculate_mid_price,
    get_market_edge,
    parse_market,
)
from strategies import run_all_strategies, generate_strategy_report, save_strategy_comparison


# Configuration
SCAN_INTERVAL_SECONDS = 300  # 5 minutes
PNL_UPDATE_INTERVAL_SECONDS = 3600  # 1 hour
MIN_EDGE_BPS = 50
BASE_TRADE_SIZE = 100.0  # dollars
MAX_TRADES_PER_CYCLE = 3
LOG_FILE = "logs/trading_loop.log"


# Setup logging
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class TradingLoop:
    """Main trading loop controller."""

    def __init__(self):
        self.running = False
        self.predictor = None
        self.last_pnl_update = 0
        self.cycle_count = 0
        self.total_trades_placed = 0

        # Load predictor
        self.load_predictor()

        # Signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.running = False

    def load_predictor(self):
        """Load the trained direction predictor."""
        try:
            model_path = "models/direction_model.pkl"
            if os.path.exists(model_path):
                self.predictor = DirectionPredictor.load(model_path)
                logger.info(f"Loaded predictor: best_model={self.predictor.best_model_name}, "
                          f"best_sharpe={self.predictor.best_sharpe:.4f}")
            else:
                logger.warning(f"Model not found at {model_path}, will run without predictor")
                self.predictor = None
        except Exception as e:
            logger.error(f"Failed to load predictor: {e}")
            self.predictor = None

    def get_prediction(self) -> Dict[str, Any]:
        """Get direction prediction from the model."""
        if not self.predictor:
            return {
                'prediction': 0,
                'direction': 'FLAT',
                'confidence': 0.0,
                'best_model': 'none',
                'individual_probas': {}
            }

        try:
            # Get recent klines for feature building
            df = get_klines_as_dataframe(interval="1m", limit=200)

            # Get order book imbalance
            ob = get_order_book(limit=20)
            imbalance = calculate_order_book_imbalance(ob)

            # Make prediction
            result = self.predictor.predict_live(df, imbalance)
            return result
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {
                'prediction': 0,
                'direction': 'FLAT',
                'confidence': 0.0,
                'best_model': 'error',
                'individual_probas': {}
            }

    def scan_and_trade(self, predictor_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Scan markets and place trades based on strategy signals."""
        predictor_direction = predictor_result.get('prediction', 0)

        logger.info(f"Scanning markets with predictor direction: {predictor_result.get('direction')} "
                   f"(confidence: {predictor_result.get('confidence', 0):.2%})")

        # Scan for opportunities
        try:
            opportunities = scan_markets(
                predictor_direction=predictor_direction,
                max_spread_pct=5.0,
                min_hours_to_expiry=1.0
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
                logger.info(f"  {name}: {len(signals)} signal(s), "
                          f"total_edge={sum(s.edge_bps for s in signals):.1f}bps, "
                          f"total_size=${sum(s.size for s in signals):.2f}")

        # Collect all valid signals (flatten)
        all_signals = []
        for signals in signals_by_strategy.values():
            all_signals.extend(signals)

        if not all_signals:
            logger.info("No strategy generated trade signals")
            return []

        # Sort by edge_bps descending, take top N
        all_signals.sort(key=lambda s: s.edge_bps, reverse=True)
        selected_signals = all_signals[:MAX_TRADES_PER_CYCLE]

        # Place paper trades
        placed_trades = []
        for signal in selected_signals:
            # Find the market object
            market_data = next((o for o in opportunities if o['market_id'] == signal.market_id), None)
            if not market_data:
                continue

            market = Market(
                id=market_data['market_id'],
                question=market_data['question'],
                slug="",
                end_date_iso=market_data['end_date'],
                active=True,
                closed=False,
                volume=market_data['volume'],
                spread=abs(market_data['yes_price'] - market_data['no_price']) * 100,
                yes_price=market_data['yes_price'],
                no_price=market_data['no_price'],
                yes_token_id="",
                no_token_id="",
                condition_id="",
                category=market_data.get('category', ''),
                tags=[]
            )

            try:
                trade = place_paper_trade(
                    market=market,
                    side=signal.side,
                    size=signal.size,
                    edge_bps=signal.edge_bps,
                    model=signal.strategy_name,
                    strategy=signal.strategy_name
                )
                placed_trades.append({
                    'trade': trade,
                    'signal': signal
                })
                self.total_trades_placed += 1
                logger.info(f"PLACED TRADE #{self.total_trades_placed}: "
                          f"{signal.strategy_name} | {signal.side} {signal.market_question[:60]}... | "
                          f"${signal.size:.2f} @ {trade.price:.4f} | edge={signal.edge_bps:.1f}bps | "
                          f"reason: {signal.reason}")
            except Exception as e:
                logger.error(f"Failed to place trade: {e}")

        return placed_trades

    def update_pnl(self):
        """Update PnL for open positions."""
        logger.info("Updating PnL for open positions...")
        try:
            update_paper_trades_pnl()
            summary = get_pnl_summary()
            logger.info(f"PnL Update: total=${summary['total_pnl']:.2f} | "
                       f"open={summary['open_count']} | closed={summary['closed_count']} | "
                       f"win_rate={summary['win_rate']:.1%} | "
                       f"total_volume=${summary['total_volume']:.2f}")
        except Exception as e:
            logger.error(f"PnL update failed: {e}")

    def run_cycle(self):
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
        logger.info(f"Prediction: {predictor_result.get('direction')} "
                   f"(confidence: {predictor_result.get('confidence', 0):.2%}) "
                   f"[model: {predictor_result.get('best_model')}]")

        # 3. Scan markets and place trades
        placed_trades = self.scan_and_trade(predictor_result)

        # 4. Update PnL if interval elapsed
        now = time.time()
        if now - self.last_pnl_update >= PNL_UPDATE_INTERVAL_SECONDS:
            self.update_pnl()
            self.last_pnl_update = now

        # Log cycle summary
        elapsed = time.time() - cycle_start
        logger.info(f"CYCLE #{self.cycle_count} COMPLETED in {elapsed:.1f}s | "
                   f"Trades placed: {len(placed_trades)} | "
                   f"Total trades: {self.total_trades_placed}")

    def run(self):
        """Main loop."""
        self.running = True
        self.last_pnl_update = time.time()

        logger.info("="*60)
        logger.info("BTC DIRECTION TRADER - PAPER TRADING LOOP STARTED")
        logger.info(f"Scan interval: {SCAN_INTERVAL_SECONDS}s | PnL update: {PNL_UPDATE_INTERVAL_SECONDS}s")
        logger.info("="*60)

        # Run initial PnL update
        self.update_pnl()

        while self.running:
            try:
                self.run_cycle()
            except Exception as e:
                logger.error(f"Cycle error: {e}")

            # Sleep until next cycle
            if self.running:
                logger.info(f"Sleeping {SCAN_INTERVAL_SECONDS}s until next cycle...")
                time.sleep(SCAN_INTERVAL_SECONDS)

        logger.info("Trading loop stopped")


def main():
    """Entry point."""
    loop = TradingLoop()
    loop.run()


if __name__ == "__main__":
    main()