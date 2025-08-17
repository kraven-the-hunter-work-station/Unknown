"""
Binance API Client
Handles all interactions with Binance API
"""

import requests
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any

from utils.logger import setup_logger

logger = setup_logger(__name__)

def fetch_binance_data(symbol: str, interval: str = "1h", limit: int = 500, market: str = "spot") -> Optional[pd.DataFrame]:
    """
    Fetch historical candlestick data from Binance
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Time interval (e.g., '1h', '4h', '1d')
        limit: Number of candles to fetch
        market: Market type ('spot' or 'futures')
    
    Returns:
        DataFrame with OHLCV data or None if failed
    """
    try:
        # Determine API endpoint based on market type
        if market == "futures":
            base_url = "https://fapi.binance.com/fapi/v1/klines"
        else:
            base_url = "https://api.binance.com/api/v3/klines"
        
        # Prepare request parameters
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': min(limit, 1000)  # Binance limit is 1000
        }
        
        # Make API request
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if not data:
            logger.warning(f"No data received for {symbol}")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        # Process data
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.set_index('timestamp')
        
        # Convert price columns to float
        price_columns = ['open', 'high', 'low', 'close', 'volume']
        for col in price_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Sort by timestamp and remove duplicates
        df = df.sort_index().drop_duplicates()
        
        logger.info(f"Successfully fetched {len(df)} candles for {symbol} ({interval})")
        return df
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed for {symbol}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error fetching data for {symbol}: {e}")
        return None
    
def get_current_price(symbol: str, market: str = "spot") -> Optional[float]:
    """
    Get current price for a symbol
    
    Args:
        symbol: Trading pair symbol
        market: Market type ('spot' or 'futures')
    
    Returns:
        Current price or None if failed
    """
    try:
        if market == "futures":
            url = "https://fapi.binance.com/fapi/v1/ticker/price"
        else:
            url = "https://api.binance.com/api/v3/ticker/price"
        
        params = {'symbol': symbol}
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        price = float(data['price'])
        logger.info(f"Current price for {symbol}: {price}")
        return price
        
    except Exception as e:
        logger.error(f"Error getting current price for {symbol}: {e}")
        return None
    
def get_24hr_stats(symbol: str, market: str = "spot") -> Optional[Dict]:
    """
    Get 24-hour statistics for a symbol
    
    Args:
        symbol: Trading pair symbol
        market: Market type ('spot' or 'futures')
    
    Returns:
        Dictionary with 24hr stats or None if failed
    """
    try:
        if market == "futures":
            url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
        else:
            url = "https://api.binance.com/api/v3/ticker/24hr"
        
        params = {'symbol': symbol}
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Extract relevant statistics
        stats = {
            'symbol': data['symbol'],
            'price_change': float(data['priceChange']),
            'price_change_percent': float(data['priceChangePercent']),
            'weighted_avg_price': float(data['weightedAvgPrice']),
            'prev_close_price': float(data['prevClosePrice']),
            'last_price': float(data['lastPrice']),
            'volume': float(data['volume']),
            'quote_volume': float(data['quoteVolume']),
            'high_price': float(data['highPrice']),
            'low_price': float(data['lowPrice']),
            'count': int(data['count'])
        }
        
        logger.info(f"24hr stats for {symbol}: {stats['price_change_percent']:.2f}% change")
        return stats
            
    except Exception as e:
        logger.error(f"Error getting 24hr stats for {symbol}: {e}")
        return None
