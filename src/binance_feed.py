"""
Binance public API feed for BTCUSDT data.
No API key required - uses public endpoints only.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import time
from datetime import datetime
from typing import Any

import pandas as pd
import requests

from config import get_config

# Load config
_config = get_config("binance")
BASE_URL = "https://api.binance.com/api/v3"
SYMBOL = _config.get("symbol", "BTCUSDT")
DEFAULT_INTERVAL = _config.get("klines_interval", "1m")
DEFAULT_LIMIT = _config.get("klines_limit", 1000)
ORDER_BOOK_LIMIT = _config.get("order_book_limit", 20)
LOOKBACK_DAYS = _config.get("lookback_days", 30)


def get_current_price() -> float:
    """
    Get current BTC price from Binance.

    Returns:
        Current price as float
    """
    url = f"{BASE_URL}/ticker/price"
    params = {"symbol": SYMBOL}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
    return float(data["price"])


def get_klines(
    interval: str = DEFAULT_INTERVAL,
    limit: int = DEFAULT_LIMIT,
    start_time: int | None = None,
    end_time: int | None = None,
) -> list[dict[str, Any]]:
    """
    Get kline/candlestick data from Binance.

    Args:
        interval: Kline interval (1m, 5m, 1h, etc.)
        limit: Number of klines to return (max 1000)
        start_time: Start time in milliseconds
        end_time: End time in milliseconds

    Returns:
        List of kline dictionaries
    """
    url = f"{BASE_URL}/klines"
    params = {"symbol": SYMBOL, "interval": interval, "limit": limit}
    if start_time:
        params["startTime"] = start_time
    if end_time:
        params["endTime"] = end_time

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    klines = []
    for k in data:
        klines.append(
            {
                "open_time": k[0],
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "close_time": k[6],
                "quote_volume": float(k[7]),
                "trades": k[8],
                "taker_buy_volume": float(k[9]),
                "taker_buy_quote_volume": float(k[10]),
            }
        )
    return klines


def get_klines_last_30_days(interval: str = DEFAULT_INTERVAL) -> list[dict[str, Any]]:
    """
    Get 1m klines for the last 30 days by paginating through the API.
    Binance limits to 1000 klines per request, so we need multiple calls.

    Args:
        interval: Kline interval

    Returns:
        List of all klines for the last 30 days
    """
    all_klines = []
    end_time = int(time.time() * 1000)
    start_time = end_time - (LOOKBACK_DAYS * 24 * 60 * 60 * 1000)

    while start_time < end_time:
        klines = get_klines(interval=interval, limit=1000, start_time=start_time, end_time=end_time)

        if not klines:
            break

        all_klines.extend(klines)

        # Next batch starts after the last kline
        start_time = klines[-1]["close_time"] + 1

        # Rate limiting: 1200 weight per minute, klines costs 1-10 weight
        time.sleep(0.1)

    return all_klines


def get_order_book(limit: int = ORDER_BOOK_LIMIT) -> dict[str, Any]:
    """
    Get order book depth from Binance.

    Args:
        limit: Number of price levels (5, 10, 20, 50, 100, 500, 1000, 5000)

    Returns:
        Dictionary with bids and asks
    """
    url = f"{BASE_URL}/depth"
    params = {"symbol": SYMBOL, "limit": limit}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    return {
        "bids": [[float(price), float(qty)] for price, qty in data["bids"]],
        "asks": [[float(price), float(qty)] for price, qty in data["asks"]],
        "last_update_id": data["lastUpdateId"],
    }


def calculate_order_book_imbalance(order_book: dict[str, Any]) -> float:
    """
    Calculate order book imbalance: (bid_volume - ask_volume) / (bid_volume + ask_volume)

    Args:
        order_book: Order book from get_order_book()

    Returns:
        Imbalance ratio between -1 and 1
    """
    bid_volume = sum(qty for _, qty in order_book["bids"])
    ask_volume = sum(qty for _, qty in order_book["asks"])

    if bid_volume + ask_volume == 0:
        return 0.0

    imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
    return float(imbalance)


def get_klines_as_dataframe(
    interval: str = DEFAULT_INTERVAL, limit: int = DEFAULT_LIMIT
) -> pd.DataFrame:
    """
    Get klines as a pandas DataFrame with proper datetime index.

    Args:
        interval: Kline interval
        limit: Number of klines

    Returns:
        DataFrame with OHLCV data
    """
    klines = get_klines(interval=interval, limit=limit)
    df = pd.DataFrame(klines)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df[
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


if __name__ == "__main__":
    # Quick test
    print("Testing Binance feed...")
    price = get_current_price()
    print(f"Current BTC price: ${price:,.2f}")

    klines = get_klines(limit=5)
    print("\nLast 5 klines:")
    for k in klines:
        dt = datetime.fromtimestamp(k["open_time"] / 1000)
        print(
            f"  {dt}: O={k['open']:.2f} H={k['high']:.2f} L={k['low']:.2f} C={k['close']:.2f} V={k['volume']:.4f}"
        )

    ob = get_order_book(limit=10)
    print("\nOrder book (top 10):")
    print(f"  Best bid: {ob['bids'][0][0]:.2f} @ {ob['bids'][0][1]:.4f}")
    print(f"  Best ask: {ob['asks'][0][0]:.2f} @ {ob['asks'][0][1]:.4f}")
    imbalance = calculate_order_book_imbalance(ob)
    print(f"  Imbalance: {imbalance:.4f}")
