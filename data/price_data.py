"""
Price Data Management Module
Handles fetching, processing, and managing price data from various sources
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import time
import json

def fetch_historical_data(symbol, interval="1h", limit=50, market="spot"):
    """
    Fetch historical candlestick data from Binance REST API and format with pandas.
    For large datasets (>1000), makes multiple API calls to get complete historical data.
    """
    if market.lower() == "spot":
        base_url = "https://api.binance.com/api/v3/klines"
    elif market.lower() == "futures":
        base_url = "https://fapi.binance.com/fapi/v1/klines"
    else:
        raise ValueError("Market must be 'spot' or 'futures'")
    
    # Binance API maximum limit per request is 1000
    max_limit_per_request = 1000
    all_data = []
    
    try:
        if limit <= max_limit_per_request:
            # Single request for small datasets
            params = {
                "symbol": symbol.upper(),
                "interval": interval,
                "limit": limit
            }
            
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            all_data.extend(data)
            
        else:
            # Multiple requests for large datasets
            remaining_limit = limit
            end_time = None
            request_count = 0
            
            print(f"📊 Fetching {limit} candles in multiple requests (max 1000 per request)...")
            
            while remaining_limit > 0 and request_count < 50:  # Safety limit of 50 requests
                current_limit = min(remaining_limit, max_limit_per_request)
                
                params = {
                    "symbol": symbol.upper(),
                    "interval": interval,
                    "limit": current_limit
                }
                
                # Add endTime for historical data (going backwards)
                if end_time:
                    params["endTime"] = end_time
                
                response = requests.get(base_url, params=params)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                
                # Insert at beginning to maintain chronological order
                all_data = data + all_data
                
                # Set end_time to the earliest timestamp minus 1ms for next request
                end_time = int(data[0][0]) - 1
                remaining_limit -= len(data)
                request_count += 1
                
                print(f"   📥 Fetched {len(data)} candles (batch {request_count})")
                
                # Break if we got less data than requested (reached beginning of available data)
                if len(data) < current_limit:
                    break
        
        if not all_data:
            print(f"❌ No data received for {symbol}")
            return None
        
        # Convert to pandas DataFrame
        df = pd.DataFrame(all_data, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades_count', 
            'taker_buy_base_volume', 'taker_buy_quote_volume', 'ignore'
        ])
        
        # Convert timestamps to proper datetime format
        # Binance timestamps are in UTC, convert to system local time
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True).dt.tz_convert(None)
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms', utc=True).dt.tz_convert(None)
        
        # Convert price columns to float
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        # Add candle number column (starting from 1, oldest to newest)
        df['candle_no'] = range(1, len(df) + 1)
        
        # Select relevant columns and set datetime index for backtesting
        df_clean = df[['open_time', 'open', 'high', 'low', 'close', 'volume']].copy()
        df_clean.set_index('open_time', inplace=True)
        
        # Rename columns to match backtesting library requirements (capitalized)
        df_clean.rename(columns={
            'open': 'Open',
            'high': 'High', 
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }, inplace=True)
        
        # Add candle number column for display purposes
        df_clean['candle_no'] = range(1, len(df_clean) + 1)
        
        print(f"\n📊 Fetched {len(df_clean)} candles for {symbol} ({market}) - {interval} interval:")
        print(f"   📅 From: {df_clean.index[0]} to {df_clean.index[-1]}")
        print("=" * 80)
        
        # For large datasets, show only summary instead of all data
        if len(df_clean) > 100:
            print(f"📈 Dataset Summary (showing first 5 and last 5 of {len(df_clean)} candles):")
            print("\n🔽 First 5 candles:")
            # Create display dataframe with candle_no first
            display_df = df_clean[['candle_no', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
            display_df.insert(1, 'open_time', df_clean.index.strftime('%Y-%m-%d %H:%M:%S'))
            print(display_df.head(5).to_string(index=False, float_format='%.8f'))
            print("\n🔼 Last 5 candles:")
            print(display_df.tail(5).to_string(index=False, float_format='%.8f'))
        else:
            # Display the full data for small datasets
            pd.set_option('display.max_rows', None)
            pd.set_option('display.width', None)
            pd.set_option('display.max_columns', None)
            display_df = df_clean[['candle_no', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
            display_df.insert(1, 'open_time', df_clean.index.strftime('%Y-%m-%d %H:%M:%S'))
            print(display_df.to_string(index=False, float_format='%.8f'))
        
        print("=" * 80)
        
        # Remove candle_no from the final dataframe for backtesting compatibility
        df_final = df_clean[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        return df_final
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching historical data: {e}")
        return None

def get_available_intervals():
    """
    Return available time intervals for Binance
    """
    return {
        "1": "1m",    # 1 minute
        "2": "3m",    # 3 minutes
        "3": "5m",    # 5 minutes
        "4": "15m",   # 15 minutes
        "5": "30m",   # 30 minutes
        "6": "1h",    # 1 hour
        "7": "2h",    # 2 hours
        "8": "4h",    # 4 hours
        "9": "6h",    # 6 hours
        "10": "8h",   # 8 hours
        "11": "12h",  # 12 hours
        "12": "1d",   # 1 day
        "13": "3d",   # 3 days
        "14": "1w",   # 1 week
        "15": "1M"    # 1 month
    }

def display_interval_menu():
    """
    Display time interval options to user
    """
    intervals = get_available_intervals()
    print("\n⏰ Available Time Intervals:")
    print("-" * 30)
    for key, value in intervals.items():
        interval_name = {
            "1m": "1 Minute", "3m": "3 Minutes", "5m": "5 Minutes", 
            "15m": "15 Minutes", "30m": "30 Minutes", "1h": "1 Hour",
            "2h": "2 Hours", "4h": "4 Hours", "6h": "6 Hours",
            "8h": "8 Hours", "12h": "12 Hours", "1d": "1 Day",
            "3d": "3 Days", "1w": "1 Week", "1M": "1 Month"
        }
        print(f"{key}. {interval_name.get(value, value)}")
    print("-" * 30)

def get_user_interval():
    """
    Get time interval choice from user
    """
    intervals = get_available_intervals()
    
    while True:
        display_interval_menu()
        choice = input("Select time interval (enter number): ").strip()
        
        if choice in intervals:
            selected_interval = intervals[choice]
            print(f"✅ Selected interval: {selected_interval}")
            return selected_interval
        else:
            print("❌ Invalid choice. Please select a valid number.")

def fetch_current_price(symbol, market="spot"):
    """
    Fetch current price data from Binance REST API with multiple price points for accuracy
    """
    if market.lower() == "spot":
        ticker_url = "https://api.binance.com/api/v3/ticker/price"
        stats_url = "https://api.binance.com/api/v3/ticker/24hr"
    elif market.lower() == "futures":
        ticker_url = "https://fapi.binance.com/fapi/v1/ticker/price"
        stats_url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
    else:
        raise ValueError("Market must be 'spot' or 'futures'")
    
    params = {
        "symbol": symbol.upper()
    }
    
    try:
        # Get simple price
        ticker_response = requests.get(ticker_url, params=params)
        ticker_response.raise_for_status()
        ticker_data = ticker_response.json()
        
        # Get 24hr stats for more accurate pricing
        stats_response = requests.get(stats_url, params=params)
        stats_response.raise_for_status()
        stats_data = stats_response.json()
        
        # Use the most recent close price from 24hr stats as it's more accurate
        current_price = float(stats_data.get('lastPrice', ticker_data.get('price')))
        bid_price = float(stats_data.get('bidPrice', 0))
        ask_price = float(stats_data.get('askPrice', 0))
        
        print(f"\n💰 Current {market.upper()} price for {symbol}:")
        print(f"   Last Price: ${current_price:,.8f}")
        if bid_price and ask_price:
            print(f"   Bid Price:  ${bid_price:,.8f}")
            print(f"   Ask Price:  ${ask_price:,.8f}")
            spread = ((ask_price - bid_price) / current_price) * 100
            print(f"   Spread:     {spread:.4f}%")
        
        return {
            'symbol': symbol,
            'price': str(current_price),
            'lastPrice': str(current_price),
            'bidPrice': str(bid_price) if bid_price else None,
            'askPrice': str(ask_price) if ask_price else None,
            'market': market
        }
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching price data: {e}")
        return None

# Keep fetch_price_data for backwards compatibility
def fetch_price_data(symbol, market="spot"):
    """
    Alias for fetch_current_price for backwards compatibility
    """
    return fetch_current_price(symbol, market)

def validate_price_accuracy(symbol, market="spot"):
    """
    Validate price accuracy by comparing multiple endpoints
    """
    print(f"\n🔍 Validating price accuracy for {symbol} ({market})...")
    
    if market.lower() == "spot":
        # Multiple endpoints for cross-validation
        endpoints = {
            "ticker": "https://api.binance.com/api/v3/ticker/price",
            "24hr": "https://api.binance.com/api/v3/ticker/24hr",
            "orderbook": "https://api.binance.com/api/v3/depth"
        }
    elif market.lower() == "futures":
        endpoints = {
            "ticker": "https://fapi.binance.com/fapi/v1/ticker/price",
            "24hr": "https://fapi.binance.com/fapi/v1/ticker/24hr",
            "orderbook": "https://fapi.binance.com/fapi/v1/depth"
        }
    else:
        raise ValueError("Market must be 'spot' or 'futures'")
    
    params = {"symbol": symbol.upper()}
    prices = {}
    
    try:
        # Get ticker price
        response = requests.get(endpoints["ticker"], params=params)
        if response.status_code == 200:
            prices["ticker"] = float(response.json().get("price", 0))
        
        # Get 24hr stats price
        response = requests.get(endpoints["24hr"], params=params)
        if response.status_code == 200:
            prices["24hr"] = float(response.json().get("lastPrice", 0))
        
        # Get orderbook mid price
        response = requests.get(endpoints["orderbook"], params={**params, "limit": 5})
        if response.status_code == 200:
            data = response.json()
            if data.get("bids") and data.get("asks"):
                bid = float(data["bids"][0][0])
                ask = float(data["asks"][0][0])
                prices["orderbook"] = (bid + ask) / 2
        
        if len(prices) >= 2:
            avg_price = sum(prices.values()) / len(prices)
            max_diff = max(abs(price - avg_price) / avg_price * 100 for price in prices.values())
            
            print(f"📊 Price Validation Results:")
            for source, price in prices.items():
                diff = abs(price - avg_price) / avg_price * 100
                print(f"   {source.capitalize()}: ${price:,.8f} ({diff:.3f}% diff)")
            print(f"   Average: ${avg_price:,.8f}")
            print(f"   Max Deviation: {max_diff:.3f}%")
            
            if max_diff > 0.1:  # More than 0.1% difference
                print("⚠️  Warning: Price discrepancy detected!")
            else:
                print("✅ Price accuracy validated")
            
            return avg_price
        else:
            print("❌ Could not validate price accuracy")
            return None
            
    except Exception as e:
        print(f"Error validating price: {e}")
        return None
