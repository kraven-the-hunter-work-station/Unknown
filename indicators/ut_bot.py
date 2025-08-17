import pandas as pd
import numpy as np

def calculate_ut_bot(df, sensitivity=2.0, atr_period=7, use_heikin_ashi=True, ema_period=200, volume_filter=True, rsi_filter=True):
    """
    Calculates the improved UT Bot Alerts indicator values with enhanced filtering.

    Args:
        df (pd.DataFrame): DataFrame with 'open', 'high', 'low', 'close', 'volume' columns.
        sensitivity (float): The ATR multiplier (Key Value) - optimized default 2.0.
        atr_period (int): The ATR lookback period - optimized default 7.
        use_heikin_ashi (bool): Whether to use Heikin Ashi candles - enabled by default.
        ema_period (int): EMA period for trend filtering - default 200.
        volume_filter (bool): Whether to apply volume confirmation.
        rsi_filter (bool): Whether to apply RSI overbought/oversold filter.

    Returns:
        pd.DataFrame: The original DataFrame with enhanced UT Bot signals and filters.
    """
    df_processed = df.copy()

    # Use Heikin Ashi candles if specified
    if use_heikin_ashi:
        # Calculate Heikin Ashi manually
        ha_close = (df_processed['open'] + df_processed['high'] + df_processed['low'] + df_processed['close']) / 4
        ha_open = pd.Series(index=df_processed.index, dtype=float)
        ha_open.iloc[0] = (df_processed['open'].iloc[0] + df_processed['close'].iloc[0]) / 2
        
        for i in range(1, len(df_processed)):
            ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2
        
        ha_high = pd.concat([df_processed['high'], ha_open, ha_close], axis=1).max(axis=1)
        ha_low = pd.concat([df_processed['low'], ha_open, ha_close], axis=1).min(axis=1)
        
        df_processed['HA_open'] = ha_open
        df_processed['HA_high'] = ha_high
        df_processed['HA_low'] = ha_low
        df_processed['HA_close'] = ha_close
        
        source_close = ha_close
    else:
        source_close = df_processed['close']

    # Calculate ATR manually
    high_low = df_processed['high'] - df_processed['low']
    high_close_prev = abs(df_processed['high'] - df_processed['close'].shift(1))
    low_close_prev = abs(df_processed['low'] - df_processed['close'].shift(1))
    
    true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period).mean()
    
    nloss = sensitivity * atr

    # --- Calculate UT Bot Trailing Stop ---
    # This requires an iterative loop because each value depends on the previous one.
    trailing_stop = [0.0] * len(df)
    
    # Initialize the first trailing stop value properly
    if len(df) > 0 and not pd.isna(nloss.iloc[0]):
        trailing_stop[0] = source_close.iloc[0] - nloss.iloc[0]
    
    for i in range(1, len(df)):
        prev_stop = trailing_stop[i-1]
        
        # Condition 1: In an uptrend
        if source_close.iloc[i] > prev_stop and source_close.iloc[i-1] > prev_stop:
            trailing_stop[i] = max(prev_stop, source_close.iloc[i] - nloss.iloc[i])
        # Condition 2: In a downtrend
        elif source_close.iloc[i] < prev_stop and source_close.iloc[i-1] < prev_stop:
            trailing_stop[i] = min(prev_stop, source_close.iloc[i] + nloss.iloc[i])
        # Condition 3: Trend flip
        elif source_close.iloc[i] > prev_stop:
            trailing_stop[i] = source_close.iloc[i] - nloss.iloc[i]
        else:
            trailing_stop[i] = source_close.iloc[i] + nloss.iloc[i]
            
    df_processed['ut_bot_stop'] = trailing_stop

    # --- Calculate additional indicators for filtering ---
    # EMA for trend direction
    df_processed['ema'] = source_close.ewm(span=ema_period).mean()
    
    # RSI for overbought/oversold conditions
    delta = source_close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_processed['rsi'] = 100 - (100 / (1 + rs))
    
    # Volume moving average for volume filter
    if 'volume' in df.columns and volume_filter:
        df_processed['volume_ma'] = df_processed['volume'].rolling(window=20).mean()
        volume_condition = df_processed['volume'] > df_processed['volume_ma']
    else:
        volume_condition = pd.Series([True] * len(df_processed), index=df_processed.index)
    
    # --- Generate Enhanced Signals ---
    prev_close = source_close.shift(1)
    prev_stop = df_processed['ut_bot_stop'].shift(1)
    current_stop = df_processed['ut_bot_stop']
    
    # Basic crossover signals
    basic_buy_signals = (source_close > prev_stop) & (prev_close <= prev_stop)
    basic_sell_signals = (source_close < prev_stop) & (prev_close >= prev_stop)
    
    # Enhanced filtering conditions
    trend_up = source_close > df_processed['ema']  # Price above EMA for uptrend
    trend_down = source_close < df_processed['ema']  # Price below EMA for downtrend
    
    # RSI conditions to avoid overbought/oversold extremes
    if rsi_filter:
        rsi_buy_ok = df_processed['rsi'] < 70  # Not overbought
        rsi_sell_ok = df_processed['rsi'] > 30  # Not oversold
    else:
        rsi_buy_ok = pd.Series([True] * len(df_processed), index=df_processed.index)
        rsi_sell_ok = pd.Series([True] * len(df_processed), index=df_processed.index)
    
    # Combine all conditions for enhanced signals
    enhanced_buy_signals = basic_buy_signals & trend_up & rsi_buy_ok & volume_condition
    enhanced_sell_signals = basic_sell_signals & trend_down & rsi_sell_ok & volume_condition
    
    # Create signal columns
    df_processed['ut_bot_signal'] = 0
    df_processed.loc[enhanced_buy_signals, 'ut_bot_signal'] = 1
    df_processed.loc[enhanced_sell_signals, 'ut_bot_signal'] = -1
    
    # Add signal strength based on multiple factors
    df_processed['signal_strength'] = 50  # Default neutral
    
    # Increase strength for confirmed signals
    strong_buy_mask = enhanced_buy_signals & (df_processed['rsi'] < 50) & (source_close > df_processed['ema'] * 1.01)
    strong_sell_mask = enhanced_sell_signals & (df_processed['rsi'] > 50) & (source_close < df_processed['ema'] * 0.99)
    
    df_processed.loc[enhanced_buy_signals, 'signal_strength'] = 75
    df_processed.loc[enhanced_sell_signals, 'signal_strength'] = 25
    df_processed.loc[strong_buy_mask, 'signal_strength'] = 90
    df_processed.loc[strong_sell_mask, 'signal_strength'] = 10
    
    # Add dynamic take profit levels based on ATR
    df_processed['take_profit_long'] = source_close + (2 * nloss)  # 2x ATR above entry
    df_processed['take_profit_short'] = source_close - (2 * nloss)  # 2x ATR below entry
    
    return df_processed

def ut_bot_signal(data):
    """
    Generate UT Bot signal for hybrid strategy.
    :param data: DataFrame with OHLCV data
    :return: 'buy', 'sell', or 'hold'
    """
    # Standardize column names to lowercase for UT Bot (it expects lowercase)
    df_input = data.copy()
    df_input.columns = df_input.columns.str.lower()
    
    df = calculate_ut_bot(df_input)
    
    if len(df) < 2:
        return "hold"
    
    # Get latest signal
    latest_signal = df['ut_bot_signal'].iloc[-1] if 'ut_bot_signal' in df.columns else 0
    
    # Generate signals
    if latest_signal == 1:
        return "buy"
    elif latest_signal == -1:
        return "sell"
    else:
        return "hold"