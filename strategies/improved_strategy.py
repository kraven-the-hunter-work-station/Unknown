#!/usr/bin/env python3
"""
Improved Strategy - A more active and profitable trading strategy
Based on analysis showing that individual indicators generate good signals
but the hybrid approach is too restrictive.
"""

from indicators.ema_rsi import calculate_ema_rsi
from indicators.macd import calculate_macd
import pandas as pd
import numpy as np

def improved_strategy(data):
    """
    An improved strategy that focuses on trend-following with momentum confirmation.
    Uses a single strong indicator approach rather than requiring multiple confirmations.
    
    :param data: DataFrame with OHLCV data
    :return: 'buy', 'sell', or 'hold'
    """
    
    if len(data) < 50:  # Need enough data for indicators
        return "hold"
    
    # Standardize column names
    df_input = data.copy()
    df_input.columns = df_input.columns.str.title()
    
    try:
        # Calculate indicators
        ema_rsi_df = calculate_ema_rsi(df_input)
        macd_df = calculate_macd(df_input)
        
        if len(ema_rsi_df) < 2 or len(macd_df) < 2:
            return "hold"
        
        # Get latest values
        latest_price = df_input['Close'].iloc[-1]
        prev_price = df_input['Close'].iloc[-2]
        
        # EMA values
        ema_12 = ema_rsi_df['EMA_12'].iloc[-1]
        ema_26 = ema_rsi_df['EMA_26'].iloc[-1]
        prev_ema_12 = ema_rsi_df['EMA_12'].iloc[-2]
        prev_ema_26 = ema_rsi_df['EMA_26'].iloc[-2]
        
        # RSI values
        rsi = ema_rsi_df['RSI_14'].iloc[-1]
        
        # MACD values
        macd_line = macd_df['MACD_12_26_9'].iloc[-1]
        macd_signal = macd_df['MACDs_12_26_9'].iloc[-1]
        macd_histogram = macd_df['MACDh_12_26_9'].iloc[-1]
        prev_macd_histogram = macd_df['MACDh_12_26_9'].iloc[-2]
        
        # Price momentum (short-term trend)
        price_momentum = (latest_price - prev_price) / prev_price
        
        # Calculate trend strength using multiple timeframes
        if len(data) >= 10:
            price_10 = df_input['Close'].iloc[-10]
            trend_10 = (latest_price - price_10) / price_10
        else:
            trend_10 = 0
        
        if len(data) >= 20:
            price_20 = df_input['Close'].iloc[-20]
            trend_20 = (latest_price - price_20) / price_20
        else:
            trend_20 = 0
        
        # BULLISH CONDITIONS
        # Strong bullish signals
        ema_bullish = ema_12 > ema_26 and latest_price > ema_12
        ema_cross_up = ema_12 > ema_26 and prev_ema_12 <= prev_ema_26
        macd_bullish = macd_line > macd_signal and macd_histogram > 0
        macd_improving = macd_histogram > prev_macd_histogram
        rsi_not_overbought = rsi < 75
        price_momentum_positive = price_momentum > 0.001  # 0.1% minimum momentum
        trend_bullish = trend_10 > 0.01 or trend_20 > 0.02  # 1% or 2% trend
        
        # BEARISH CONDITIONS
        # Strong bearish signals
        ema_bearish = ema_12 < ema_26 and latest_price < ema_12
        ema_cross_down = ema_12 < ema_26 and prev_ema_12 >= prev_ema_26
        macd_bearish = macd_line < macd_signal and macd_histogram < 0
        macd_deteriorating = macd_histogram < prev_macd_histogram
        rsi_not_oversold = rsi > 25
        price_momentum_negative = price_momentum < -0.001  # -0.1% minimum momentum
        trend_bearish = trend_10 < -0.01 or trend_20 < -0.02  # -1% or -2% trend
        
        # DECISION LOGIC - More aggressive but controlled
        
        # Strong BUY signals (any of these conditions)
        if ema_cross_up and rsi_not_overbought:
            return "buy"
        elif (ema_bullish and macd_bullish and rsi_not_overbought and 
              (price_momentum_positive or trend_bullish)):
            return "buy"
        elif (macd_improving and ema_bullish and rsi < 60 and trend_bullish):
            return "buy"
        
        # Strong SELL signals (any of these conditions)
        elif ema_cross_down and rsi_not_oversold:
            return "sell"
        elif (ema_bearish and macd_bearish and rsi_not_oversold and 
              (price_momentum_negative or trend_bearish)):
            return "sell"
        elif (macd_deteriorating and ema_bearish and rsi > 40 and trend_bearish):
            return "sell"
        
        # Additional momentum-based signals for more active trading
        elif (rsi < 35 and ema_bullish and macd_improving and trend_10 > 0):
            return "buy"  # Oversold bounce in uptrend
        elif (rsi > 65 and ema_bearish and macd_deteriorating and trend_10 < 0):
            return "sell"  # Overbought correction in downtrend
        
        else:
            return "hold"
            
    except Exception as e:
        print(f"Error in improved_strategy: {e}")
        return "hold"

def improved_strategy_signal(data):
    """
    Wrapper function for compatibility with existing backtesting framework.
    """
    return improved_strategy(data)
