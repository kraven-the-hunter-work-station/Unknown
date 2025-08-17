#!/usr/bin/env python3
"""
Hybrid Strategy - Combines multiple indicator signals for enhanced decision making
"""

import pandas as pd
import numpy as np
from indicators.ema_rsi import calculate_ema, calculate_rsi
from indicators.macd import calculate_macd

def hybrid_strategy(data):
    """
    Combine multiple indicator signals into one decision.
    Uses a more flexible approach with weighted voting and trend confirmation.
    :param data: DataFrame with OHLCV data
    :return: 'buy', 'sell', or 'hold'
    """
    
    # For single-row calls (backward compatibility)
    if len(data) < 50:
        return "hold"
    
    # Get the close price column (handle both lowercase and uppercase)
    close_col = 'close' if 'close' in data.columns else 'Close'
    close_prices = data[close_col]
    
    # Calculate indicators
    try:
        # EMA signals
        ema_12 = calculate_ema(close_prices, 12)
        ema_26 = calculate_ema(close_prices, 26)
        ema_signal = 1 if ema_12.iloc[-1] > ema_26.iloc[-1] else -1
        
        # RSI signals
        rsi = calculate_rsi(close_prices)
        rsi_signal = 1 if rsi.iloc[-1] < 30 else (-1 if rsi.iloc[-1] > 70 else 0)
        
        # MACD signals
        df_macd = data.copy()
        if 'Close' not in df_macd.columns:
            df_macd['Close'] = df_macd[close_col]
        macd_result = calculate_macd(df_macd)
        macd_line = macd_result['MACD_12_26_9'].iloc[-1]
        macd_signal_line = macd_result['MACDs_12_26_9'].iloc[-1]
        macd_signal = 1 if macd_line > macd_signal_line else -1
        
        # Price momentum signal
        if len(close_prices) >= 10:
            recent_close = close_prices.iloc[-1]
            past_close = close_prices.iloc[-10]
            momentum_signal = 1 if recent_close > past_close * 1.02 else (-1 if recent_close < past_close * 0.98 else 0)
        else:
            momentum_signal = 0
        
        # Combine signals with voting
        signals = [ema_signal, rsi_signal, macd_signal, momentum_signal]
        buy_votes = sum(1 for s in signals if s > 0)
        sell_votes = sum(1 for s in signals if s < 0)
        
        # Decision logic
        if buy_votes >= 2 and buy_votes > sell_votes:
            return "buy"
        elif sell_votes >= 2 and sell_votes > buy_votes:
            return "sell"
        else:
            return "hold"
            
    except Exception as e:
        # Fallback to hold if any calculation fails
        return "hold"

def generate_hybrid_signals(data):
    """
    Generate hybrid signals for the entire dataset efficiently.
    :param data: DataFrame with OHLCV data
    :return: DataFrame with signals
    """
    df = data.copy()
    
    # Initialize signal column
    df['signal'] = 0
    
    # Get the close price column
    close_col = 'close' if 'close' in df.columns else 'Close'
    close_prices = df[close_col]
    
    # Calculate all indicators once
    try:
        # EMA
        ema_12 = calculate_ema(close_prices, 12)
        ema_26 = calculate_ema(close_prices, 26)
        
        # RSI
        rsi = calculate_rsi(close_prices)
        
        # MACD
        df_macd = df.copy()
        if 'Close' not in df_macd.columns:
            df_macd['Close'] = df_macd[close_col]
        macd_result = calculate_macd(df_macd)
        
        # Generate signals for each row
        for i in range(50, len(df)):  # Start from row 50 to ensure enough data
            # EMA signal
            ema_signal = 1 if ema_12.iloc[i] > ema_26.iloc[i] else -1
            
            # RSI signal
            rsi_signal = 1 if rsi.iloc[i] < 30 else (-1 if rsi.iloc[i] > 70 else 0)
            
            # MACD signal
            macd_line = macd_result['MACD_12_26_9'].iloc[i]
            macd_signal_line = macd_result['MACDs_12_26_9'].iloc[i]
            macd_signal = 1 if macd_line > macd_signal_line else -1
            
            # Momentum signal
            if i >= 10:
                recent_close = close_prices.iloc[i]
                past_close = close_prices.iloc[i-10]
                momentum_signal = 1 if recent_close > past_close * 1.02 else (-1 if recent_close < past_close * 0.98 else 0)
            else:
                momentum_signal = 0
            
            # Combine signals
            signals = [ema_signal, rsi_signal, macd_signal, momentum_signal]
            buy_votes = sum(1 for s in signals if s > 0)
            sell_votes = sum(1 for s in signals if s < 0)
            
            # Set signal
            if buy_votes >= 2 and buy_votes > sell_votes:
                df.iloc[i, df.columns.get_loc('signal')] = 1
            elif sell_votes >= 2 and sell_votes > buy_votes:
                df.iloc[i, df.columns.get_loc('signal')] = -1
            
    except Exception as e:
        print(f"Error in hybrid signal generation: {e}")
    
    return df