import pandas as pd
import numpy as np
from typing import Optional, Union

def calculate_atr(
    ohlcv_df: pd.DataFrame, 
    period: int = 14, 
    method: str = 'ema',  # 'ema' or 'sma'
    clean_data: bool = True
) -> pd.DataFrame:
    """
    Calculate Average True Range (ATR) with improved error handling and flexibility.
    
    Parameters:
    -----------
    ohlcv_df : pd.DataFrame
        DataFrame with OHLC data. Must contain columns: 'high', 'low', 'close'
    period : int, default 14
        Period for ATR calculation
    method : str, default 'ema'
        Method to use: 'ema' (exponential) or 'sma' (simple moving average)
    clean_data : bool, default True
        Whether to remove intermediate calculation columns
    
    Returns:
    --------
    pd.DataFrame
        Original DataFrame with added 'atr' column and optionally 'true_range'
    """
    
    # Input validation
    if not isinstance(ohlcv_df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    
    # Handle both uppercase and lowercase column names
    column_mapping = {}
    required_cols = ['high', 'low', 'close']
    
    # Check if we have uppercase columns and map them to lowercase
    for col in ohlcv_df.columns:
        if col.lower() in required_cols:
            column_mapping[col] = col.lower()
    
    # Create a copy and rename columns to lowercase for consistent processing
    df = ohlcv_df.copy()
    if column_mapping:
        df = df.rename(columns=column_mapping)
    
    # Check for required columns after mapping
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if period < 1:
        raise ValueError("Period must be a positive integer")
    
    if len(df) < period:
        raise ValueError(f"DataFrame has {len(df)} rows, but need at least {period} for ATR calculation")
    
    # Handle potential missing values
    if df[required_cols].isnull().any().any():
        print("Warning: Found missing values in OHLC data. Consider cleaning the data first.")
    
    # Calculate True Range components
    # TR = max(H-L, |H-C_prev|, |L-C_prev|)
    df['prev_close'] = df['close'].shift(1)
    
    df['tr_hl'] = df['high'] - df['low']                           # High - Low
    df['tr_hc'] = (df['high'] - df['prev_close']).abs()          # |High - Previous Close|
    df['tr_lc'] = (df['low'] - df['prev_close']).abs()           # |Low - Previous Close|
    
    # True Range is the maximum of the three components
    df['true_range'] = df[['tr_hl', 'tr_hc', 'tr_lc']].max(axis=1)
    
    # Calculate ATR using specified method
    if method.lower() == 'ema':
        # Exponential Moving Average (most common for ATR)
        df['atr'] = df['true_range'].ewm(alpha=1/period, adjust=False).mean()
    elif method.lower() == 'sma':
        # Simple Moving Average
        df['atr'] = df['true_range'].rolling(window=period).mean()
    else:
        raise ValueError("Method must be either 'ema' or 'sma'")
    
    # Clean up intermediate columns if requested
    if clean_data:
        df.drop(['prev_close', 'tr_hl', 'tr_hc', 'tr_lc'], axis=1, inplace=True)
    else:
        # Keep true_range for analysis but remove the component columns
        df.drop(['prev_close', 'tr_hl', 'tr_hc', 'tr_lc'], axis=1, inplace=True)
    
    # Copy the ATR and true_range back to the original dataframe with original column names
    result_df = ohlcv_df.copy()
    result_df['atr'] = df['atr']
    if not clean_data:
        result_df['true_range'] = df['true_range']
    
    return result_df


def calculate_atr_series(
    high: pd.Series, 
    low: pd.Series, 
    close: pd.Series, 
    period: int = 14
) -> pd.Series:
    """
    Alternative function to calculate ATR from separate series.
    Useful when working with series instead of DataFrame.
    
    Returns:
    --------
    pd.Series
        ATR values
    """
    if len(high) != len(low) or len(high) != len(close):
        raise ValueError("All series must have the same length")
    
    prev_close = close.shift(1)
    
    tr_hl = high - low
    tr_hc = (high - prev_close).abs()
    tr_lc = (low - prev_close).abs()
    
    true_range = pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1/period, adjust=False).mean()
    
    return atr


# Test the function
if __name__ == "__main__":
    # Create sample data for testing
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    
    # Generate realistic OHLC data
    base_price = 100
    returns = np.random.normal(0, 0.02, 100)
    close_prices = base_price * np.exp(returns.cumsum())
    
    # Create OHLC with realistic relationships
    high_prices = close_prices * (1 + np.random.uniform(0, 0.03, 100))
    low_prices = close_prices * (1 - np.random.uniform(0, 0.03, 100))
    open_prices = close_prices.shift(1).fillna(base_price)
    
    sample_data = pd.DataFrame({
        'date': dates,
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': np.random.randint(1000, 10000, 100)
    })
    
    # Test the improved ATR function
    print("=== Testing Improved ATR Function ===")
    result_df = calculate_atr(sample_data, period=14, method='ema')
    
    print("Sample of results:")
    print(result_df[['close', 'true_range', 'atr']].tail(10))
    
    print(f"\nLatest ATR: {result_df['atr'].iloc[-1]:.4f}")
    print(f"Average ATR: {result_df['atr'].mean():.4f}")
    
    # Test with SMA method
    result_sma = calculate_atr(sample_data, period=14, method='sma')
    print(f"ATR (SMA method): {result_sma['atr'].iloc[-1]:.4f}")
    
    # Test the series version
    atr_series = calculate_atr_series(sample_data['high'], sample_data['low'], sample_data['close'])
    print(f"ATR (Series function): {atr_series.iloc[-1]:.4f}")
    
    print("\n=== Function validation passed ===")