from indicators.macd import calculate_macd, get_macd_signal_strength
import pandas as pd
import numpy as np

def macd_breakout_strategy(df):
    if len(df) < 60:
        return "HOLD"  # Need enough data
        
    df = calculate_macd(df)
    
    # Add research-backed trend and momentum filters
    df['EMA_trend'] = df['Close'].ewm(span=50).mean()
    df['EMA_fast_trend'] = df['Close'].ewm(span=21).mean()  # Faster trend confirmation
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    
    # Price momentum for confirmation
    df['Price_ROC'] = df['Close'].pct_change(periods=10) * 100
    
    # Calculate signal strength
    signal_strength = get_macd_signal_strength(df)
    
    # Get recent values
    macd_current = df['MACD_12_26_9'].iloc[-1]
    signal_current = df['MACDs_12_26_9'].iloc[-1]
    macd_prev = df['MACD_12_26_9'].iloc[-2]
    signal_prev = df['MACDs_12_26_9'].iloc[-2]
    histogram_current = df['MACDh_12_26_9'].iloc[-1]
    histogram_prev = df['MACDh_12_26_9'].iloc[-2]
    
    # Additional research-backed indicators
    current_price = df['Close'].iloc[-1]
    trend_ema = df['EMA_trend'].iloc[-1]
    fast_trend_ema = df['EMA_fast_trend'].iloc[-1]
    macd_slope = df['MACD_Slope'].iloc[-1]
    volume_ratio = df['Volume_Ratio'].iloc[-1]
    divergence = df['MACD_Divergence'].iloc[-1]
    current_strength = signal_strength.iloc[-1]
    price_roc = df['Price_ROC'].iloc[-1]
    
    # Research-backed trend analysis
    strong_uptrend = (current_price > trend_ema) and (current_price > fast_trend_ema) and (fast_trend_ema > trend_ema)
    strong_downtrend = (current_price < trend_ema) and (current_price < fast_trend_ema) and (fast_trend_ema < trend_ema)
    
    # Zero-line analysis (research shows this is critical)
    macd_above_zero = macd_current > 0
    macd_zero_cross_up = (macd_current > 0) and (macd_prev <= 0)
    macd_zero_cross_down = (macd_current < 0) and (macd_prev >= 0)
    
    # Signal line crosses
    macd_signal_cross_up = (macd_current > signal_current) and (macd_prev <= signal_prev)
    macd_signal_cross_down = (macd_current < signal_current) and (macd_prev >= signal_prev)
    
    # Histogram momentum
    histogram_expanding_up = (histogram_current > 0) and (histogram_current > histogram_prev)
    histogram_expanding_down = (histogram_current < 0) and (histogram_current < histogram_prev)
    
    # Research-optimized conditions with multiple confirmations
    
    # STRONG BUY: Zero-line cross + trend + momentum + volume
    strong_bullish = (
        (macd_zero_cross_up or (macd_signal_cross_up and macd_above_zero)) and
        strong_uptrend and
        histogram_expanding_up and
        volume_ratio > 1.2 and  # Volume confirmation
        price_roc > 1 and       # Positive price momentum
        current_strength > 75
    )
    
    # BUY: Signal cross + basic trend + momentum
    bullish = (
        macd_signal_cross_up and
        (current_price > fast_trend_ema) and  # Basic trend filter
        histogram_current > 0 and
        current_strength > 60 and
        divergence >= 0  # No bearish divergence
    )
    
    # Momentum BUY: Strong histogram expansion without crossover
    momentum_bullish = (
        not macd_signal_cross_up and  # Not a fresh crossover
        macd_above_zero and
        histogram_expanding_up and
        strong_uptrend and
        volume_ratio > 1.3 and
        price_roc > 2 and
        current_strength > 70
    )
    
    # STRONG SELL: Zero-line cross + trend + momentum + volume
    strong_bearish = (
        (macd_zero_cross_down or (macd_signal_cross_down and not macd_above_zero)) and
        strong_downtrend and
        histogram_expanding_down and
        volume_ratio > 1.2 and  # Volume confirmation
        price_roc < -1 and      # Negative price momentum
        current_strength < 25
    )
    
    # SELL: Signal cross + basic trend + momentum
    bearish = (
        macd_signal_cross_down and
        (current_price < fast_trend_ema) and  # Basic trend filter
        histogram_current < 0 and
        current_strength < 40 and
        divergence <= 0  # No bullish divergence
    )
    
    # Momentum SELL: Strong histogram contraction without crossover
    momentum_bearish = (
        not macd_signal_cross_down and  # Not a fresh crossover
        not macd_above_zero and
        histogram_expanding_down and
        strong_downtrend and
        volume_ratio > 1.3 and
        price_roc < -2 and
        current_strength < 30
    )

    # Return signals based on research-backed priority
    if strong_bullish:
        return "STRONG_BUY"
    elif momentum_bullish:
        return "STRONG_BUY"  # Momentum signals can be as strong as crossovers
    elif bullish:
        return "BUY"
    elif strong_bearish:
        return "STRONG_SELL"
    elif momentum_bearish:
        return "STRONG_SELL"  # Momentum signals can be as strong as crossovers
    elif bearish:
        return "SELL"
    else:
        return "HOLD"

def generate_macd_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enhanced MACD signal generation for backtesting with research-backed improvements.
    
    Args:
        df (pd.DataFrame): OHLCV DataFrame
        
    Returns:
        pd.DataFrame: DataFrame with enhanced signal analysis
    """
    df = df.copy()
    df = calculate_macd(df)
    
    # Add research-backed trend and momentum filters
    df['EMA_trend'] = df['Close'].ewm(span=50).mean()
    df['EMA_fast_trend'] = df['Close'].ewm(span=21).mean()
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    df['Price_ROC'] = df['Close'].pct_change(periods=10) * 100
    
    # Calculate signal strength
    df['signal_strength'] = get_macd_signal_strength(df)
    
    # Initialize columns
    df['signal'] = 0
    df['signal_type'] = 'HOLD'
    df['confidence'] = 50
    
    for i in range(2, len(df)):
        if i < 60:  # Need enough data for all indicators
            continue
            
        # Get current and previous values
        macd_current = df.iloc[i]['MACD_12_26_9']
        signal_current = df.iloc[i]['MACDs_12_26_9']
        macd_prev = df.iloc[i-1]['MACD_12_26_9']
        signal_prev = df.iloc[i-1]['MACDs_12_26_9']
        histogram_current = df.iloc[i]['MACDh_12_26_9']
        histogram_prev = df.iloc[i-1]['MACDh_12_26_9']
        
        current_price = df.iloc[i]['Close']
        trend_ema = df.iloc[i]['EMA_trend']
        fast_trend_ema = df.iloc[i]['EMA_fast_trend']
        volume_ratio = df.iloc[i]['Volume_Ratio']
        strength = df.iloc[i]['signal_strength']
        price_roc = df.iloc[i]['Price_ROC']
        
        # Research-backed trend analysis
        strong_uptrend = (current_price > trend_ema and 
                         current_price > fast_trend_ema and 
                         fast_trend_ema > trend_ema)
        strong_downtrend = (current_price < trend_ema and 
                          current_price < fast_trend_ema and 
                          fast_trend_ema < trend_ema)
        
        # Zero-line and signal crossovers
        macd_above_zero = macd_current > 0
        macd_zero_cross_up = (macd_current > 0) and (macd_prev <= 0)
        macd_zero_cross_down = (macd_current < 0) and (macd_prev >= 0)
        macd_signal_cross_up = (macd_current > signal_current) and (macd_prev <= signal_prev)
        macd_signal_cross_down = (macd_current < signal_current) and (macd_prev >= signal_prev)
        
        # Histogram momentum
        histogram_expanding_up = (histogram_current > 0) and (histogram_current > histogram_prev)
        histogram_expanding_down = (histogram_current < 0) and (histogram_current < histogram_prev)
        
        # STRONG BUY: Zero-line cross or strong signal with confirmations
        if ((macd_zero_cross_up or (macd_signal_cross_up and macd_above_zero)) and
            strong_uptrend and
            histogram_expanding_up and
            volume_ratio > 1.2 and
            price_roc > 1 and
            strength > 75):
            
            df.iloc[i, df.columns.get_loc('signal')] = 2
            df.iloc[i, df.columns.get_loc('signal_type')] = 'STRONG_BUY'
            df.iloc[i, df.columns.get_loc('confidence')] = 85
            
        # Momentum BUY: Strong histogram expansion
        elif (not macd_signal_cross_up and
              macd_above_zero and
              histogram_expanding_up and
              strong_uptrend and
              volume_ratio > 1.3 and
              price_roc > 2 and
              strength > 70):
            
            df.iloc[i, df.columns.get_loc('signal')] = 2
            df.iloc[i, df.columns.get_loc('signal_type')] = 'MOMENTUM_BUY'
            df.iloc[i, df.columns.get_loc('confidence')] = 80
            
        # Regular BUY: Signal cross with trend
        elif (macd_signal_cross_up and
              current_price > fast_trend_ema and
              histogram_current > 0 and
              strength > 60):
            
            df.iloc[i, df.columns.get_loc('signal')] = 1
            df.iloc[i, df.columns.get_loc('signal_type')] = 'BUY'
            df.iloc[i, df.columns.get_loc('confidence')] = 70
            
        # STRONG SELL: Zero-line cross or strong signal with confirmations
        elif ((macd_zero_cross_down or (macd_signal_cross_down and not macd_above_zero)) and
              strong_downtrend and
              histogram_expanding_down and
              volume_ratio > 1.2 and
              price_roc < -1 and
              strength < 25):
            
            df.iloc[i, df.columns.get_loc('signal')] = -2
            df.iloc[i, df.columns.get_loc('signal_type')] = 'STRONG_SELL'
            df.iloc[i, df.columns.get_loc('confidence')] = 85
            
        # Momentum SELL: Strong histogram contraction
        elif (not macd_signal_cross_down and
              not macd_above_zero and
              histogram_expanding_down and
              strong_downtrend and
              volume_ratio > 1.3 and
              price_roc < -2 and
              strength < 30):
            
            df.iloc[i, df.columns.get_loc('signal')] = -2
            df.iloc[i, df.columns.get_loc('signal_type')] = 'MOMENTUM_SELL'
            df.iloc[i, df.columns.get_loc('confidence')] = 80
            
        # Regular SELL: Signal cross with trend
        elif (macd_signal_cross_down and
              current_price < fast_trend_ema and
              histogram_current < 0 and
              strength < 40):
            
            df.iloc[i, df.columns.get_loc('signal')] = -1
            df.iloc[i, df.columns.get_loc('signal_type')] = 'SELL'
            df.iloc[i, df.columns.get_loc('confidence')] = 70
    
    return df
