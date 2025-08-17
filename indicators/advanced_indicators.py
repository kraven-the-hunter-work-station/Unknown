import pandas as pd
import numpy as np
from typing import Tuple

def calculate_williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Williams %R oscillator.
    
    Args:
        df (pd.DataFrame): OHLC DataFrame
        period (int): Lookback period
        
    Returns:
        pd.Series: Williams %R values (-100 to 0)
    """
    highest_high = df['High'].rolling(window=period).max()
    lowest_low = df['Low'].rolling(window=period).min()
    
    williams_r = -100 * ((highest_high - df['Close']) / (highest_high - lowest_low))
    return williams_r

def calculate_cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate Commodity Channel Index (CCI).
    
    Args:
        df (pd.DataFrame): OHLC DataFrame
        period (int): Lookback period
        
    Returns:
        pd.Series: CCI values
    """
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    sma_tp = typical_price.rolling(window=period).mean()
    mean_deviation = typical_price.rolling(window=period).apply(
        lambda x: np.mean(np.abs(x - x.mean()))
    )
    
    cci = (typical_price - sma_tp) / (0.015 * mean_deviation)
    return cci

def calculate_adx(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Average Directional Index (ADX), +DI, and -DI.
    
    Args:
        df (pd.DataFrame): OHLC DataFrame
        period (int): Lookback period
        
    Returns:
        Tuple: (ADX, +DI, -DI)
    """
    # Calculate True Range
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # Calculate directional movements
    plus_dm = df['High'].diff()
    minus_dm = -df['Low'].diff()
    
    # Only keep positive directional movements
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    
    # Smooth the values
    tr_smooth = true_range.rolling(window=period).mean()
    plus_dm_smooth = plus_dm.rolling(window=period).mean()
    minus_dm_smooth = minus_dm.rolling(window=period).mean()
    
    # Calculate DI values
    plus_di = 100 * (plus_dm_smooth / tr_smooth)
    minus_di = 100 * (minus_dm_smooth / tr_smooth)
    
    # Calculate DX
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    
    # Calculate ADX
    adx = dx.rolling(window=period).mean()
    
    return adx, plus_di, minus_di

def calculate_parabolic_sar(df: pd.DataFrame, af_start: float = 0.02, af_max: float = 0.2) -> pd.Series:
    """
    Calculate Parabolic SAR.
    
    Args:
        df (pd.DataFrame): OHLC DataFrame
        af_start (float): Starting acceleration factor
        af_max (float): Maximum acceleration factor
        
    Returns:
        pd.Series: Parabolic SAR values
    """
    high = df['High'].values
    low = df['Low'].values
    close = df['Close'].values
    
    sar = np.zeros(len(df))
    trend = np.zeros(len(df))
    af = np.zeros(len(df))
    ep = np.zeros(len(df))
    
    # Initialize
    sar[0] = low[0]
    trend[0] = 1  # 1 for uptrend, -1 for downtrend
    af[0] = af_start
    ep[0] = high[0]
    
    for i in range(1, len(df)):
        if trend[i-1] == 1:  # Uptrend
            sar[i] = sar[i-1] + af[i-1] * (ep[i-1] - sar[i-1])
            
            # Check for trend reversal
            if low[i] <= sar[i]:
                trend[i] = -1
                sar[i] = ep[i-1]
                af[i] = af_start
                ep[i] = low[i]
            else:
                trend[i] = 1
                if high[i] > ep[i-1]:
                    ep[i] = high[i]
                    af[i] = min(af[i-1] + af_start, af_max)
                else:
                    ep[i] = ep[i-1]
                    af[i] = af[i-1]
                    
                # SAR should not be above prior two lows in uptrend
                sar[i] = min(sar[i], low[i-1], low[i-2] if i > 1 else low[i-1])
                
        else:  # Downtrend
            sar[i] = sar[i-1] + af[i-1] * (ep[i-1] - sar[i-1])
            
            # Check for trend reversal
            if high[i] >= sar[i]:
                trend[i] = 1
                sar[i] = ep[i-1]
                af[i] = af_start
                ep[i] = high[i]
            else:
                trend[i] = -1
                if low[i] < ep[i-1]:
                    ep[i] = low[i]
                    af[i] = min(af[i-1] + af_start, af_max)
                else:
                    ep[i] = ep[i-1]
                    af[i] = af[i-1]
                    
                # SAR should not be below prior two highs in downtrend
                sar[i] = max(sar[i], high[i-1], high[i-2] if i > 1 else high[i-1])
    
    return pd.Series(sar, index=df.index)

def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Calculate Volume Weighted Average Price (VWAP).
    
    Args:
        df (pd.DataFrame): OHLCV DataFrame
        
    Returns:
        pd.Series: VWAP values
    """
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    vwap = (typical_price * df['Volume']).cumsum() / df['Volume'].cumsum()
    return vwap

def calculate_obv(df: pd.DataFrame) -> pd.Series:
    """
    Calculate On Balance Volume (OBV).
    
    Args:
        df (pd.DataFrame): OHLCV DataFrame
        
    Returns:
        pd.Series: OBV values
    """
    obv = np.zeros(len(df))
    obv[0] = df['Volume'].iloc[0]
    
    for i in range(1, len(df)):
        if df['Close'].iloc[i] > df['Close'].iloc[i-1]:
            obv[i] = obv[i-1] + df['Volume'].iloc[i]
        elif df['Close'].iloc[i] < df['Close'].iloc[i-1]:
            obv[i] = obv[i-1] - df['Volume'].iloc[i]
        else:
            obv[i] = obv[i-1]
    
    return pd.Series(obv, index=df.index)

def calculate_money_flow_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Money Flow Index (MFI).
    
    Args:
        df (pd.DataFrame): OHLCV DataFrame
        period (int): Lookback period
        
    Returns:
        pd.Series: MFI values (0-100)
    """
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    money_flow = typical_price * df['Volume']
    
    # Positive and negative money flow
    positive_mf = money_flow.where(typical_price > typical_price.shift(1), 0)
    negative_mf = money_flow.where(typical_price < typical_price.shift(1), 0)
    
    # Sum over period
    positive_mf_sum = positive_mf.rolling(window=period).sum()
    negative_mf_sum = negative_mf.rolling(window=period).sum()
    
    # Money Flow Ratio
    mfr = positive_mf_sum / negative_mf_sum
    
    # Money Flow Index
    mfi = 100 - (100 / (1 + mfr))
    
    return mfi

def calculate_fibonacci_retracements(high: float, low: float) -> dict:
    """
    Calculate Fibonacci retracement levels.
    
    Args:
        high (float): High price
        low (float): Low price
        
    Returns:
        dict: Fibonacci levels
    """
    diff = high - low
    
    return {
        '0%': high,
        '23.6%': high - 0.236 * diff,
        '38.2%': high - 0.382 * diff,
        '50%': high - 0.5 * diff,
        '61.8%': high - 0.618 * diff,
        '78.6%': high - 0.786 * diff,
        '100%': low
    }

def calculate_pivot_points(df: pd.DataFrame) -> dict:
    """
    Calculate pivot points and support/resistance levels.
    
    Args:
        df (pd.DataFrame): OHLC DataFrame
        
    Returns:
        dict: Pivot points and levels
    """
    # Use previous day's data
    prev_high = df['High'].iloc[-2]
    prev_low = df['Low'].iloc[-2]
    prev_close = df['Close'].iloc[-2]
    
    # Calculate pivot point
    pivot = (prev_high + prev_low + prev_close) / 3
    
    # Calculate support and resistance levels
    r1 = (2 * pivot) - prev_low
    s1 = (2 * pivot) - prev_high
    r2 = pivot + (prev_high - prev_low)
    s2 = pivot - (prev_high - prev_low)
    r3 = prev_high + 2 * (pivot - prev_low)
    s3 = prev_low - 2 * (prev_high - pivot)
    
    return {
        'pivot': pivot,
        'r1': r1, 'r2': r2, 'r3': r3,
        's1': s1, 's2': s2, 's3': s3
    }

def calculate_all_advanced_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all advanced indicators for the given DataFrame.
    
    Args:
        df (pd.DataFrame): OHLCV DataFrame
        
    Returns:
        pd.DataFrame: DataFrame with all advanced indicators
    """
    df = df.copy()
    
    # Williams %R
    df['Williams_R'] = calculate_williams_r(df)
    
    # CCI
    df['CCI'] = calculate_cci(df)
    
    # ADX system
    adx, plus_di, minus_di = calculate_adx(df)
    df['ADX'] = adx
    df['Plus_DI'] = plus_di
    df['Minus_DI'] = minus_di
    
    # Parabolic SAR
    df['PSAR'] = calculate_parabolic_sar(df)
    
    # VWAP
    df['VWAP'] = calculate_vwap(df)
    
    # OBV
    df['OBV'] = calculate_obv(df)
    
    # MFI
    df['MFI'] = calculate_money_flow_index(df)
    
    return df
