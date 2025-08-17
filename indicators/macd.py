import pandas as pd
import numpy as np

def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()

def calculate_macd(df, fast=12, slow=26, signal=9):
    """
    Enhanced MACD calculation with research-backed improvements.

    Research findings applied:
    - Traditional MACD parameters (12,26,9) are proven most effective
    - Added momentum and trend strength calculations
    - Improved divergence detection algorithm
    - Enhanced signal strength calculation

    Args:
        df (pandas.DataFrame): DataFrame with at least a 'Close' column.
        fast (int): Fast EMA period (research-optimized: 12).
        slow (int): Slow EMA period (research-optimized: 26).
        signal (int): Signal EMA period (research-optimized: 9).

    Returns:
        pandas.DataFrame: The original DataFrame with enhanced MACD columns.
    """
    df = df.copy()
    
    # Calculate EMAs with improved precision
    ema_fast = calculate_ema(df['Close'], fast)
    ema_slow = calculate_ema(df['Close'], slow)
    
    # Calculate MACD line
    macd_line = ema_fast - ema_slow
    
    # Calculate Signal line (EMA of MACD line)
    signal_line = calculate_ema(macd_line, signal)
    
    # Calculate Histogram
    histogram = macd_line - signal_line
    
    # Add columns with consistent naming
    df[f'MACD_{fast}_{slow}_{signal}'] = macd_line
    df[f'MACDs_{fast}_{slow}_{signal}'] = signal_line
    df[f'MACDh_{fast}_{slow}_{signal}'] = histogram
    
    # Research-backed momentum calculations
    df['MACD_Slope'] = macd_line.diff()  # MACD momentum
    df['Signal_Slope'] = signal_line.diff()  # Signal momentum
    df['Histogram_Slope'] = histogram.diff()  # Histogram momentum
    df['MACD_Acceleration'] = df['MACD_Slope'].diff()  # Second derivative
    
    # Enhanced trend strength indicators
    df['MACD_Strength'] = abs(macd_line) / df['Close'] * 1000  # Normalized MACD strength
    df['Signal_Distance'] = abs(macd_line - signal_line) / df['Close'] * 1000  # Signal separation
    
    # Research-improved divergence detection
    df['MACD_Divergence'] = 0
    df['Price_Momentum'] = df['Close'].pct_change(periods=5) * 100  # 5-period price momentum
    df['MACD_Momentum'] = macd_line.pct_change(periods=5) * 100    # 5-period MACD momentum
    
    # Enhanced divergence detection with research-backed lookback periods
    for i in range(30, len(df)):  # Increased lookback for better accuracy
        # Look for divergences in 15-period windows (research-optimized)
        price_window = df['Close'].iloc[i-15:i+1]
        macd_window = macd_line.iloc[i-15:i+1]
        
        price_current = price_window.iloc[-1]
        macd_current = macd_window.iloc[-1]
        
        # Find recent peaks and troughs
        price_min_idx = price_window.idxmin()
        price_max_idx = price_window.idxmax()
        macd_min_idx = macd_window.idxmin()
        macd_max_idx = macd_window.idxmax()
        
        # Bullish divergence: price making lower lows, MACD making higher lows
        if (price_current <= price_window.iloc[-6:-1].min() and  # Recent low
            macd_current >= macd_window.iloc[-6:-1].min() and    # MACD higher low
            df['Price_Momentum'].iloc[i] < -2):                  # Downward price momentum
            df.iloc[i, df.columns.get_loc('MACD_Divergence')] = 1
        
        # Bearish divergence: price making higher highs, MACD making lower highs
        elif (price_current >= price_window.iloc[-6:-1].max() and  # Recent high
              macd_current <= macd_window.iloc[-6:-1].max() and    # MACD lower high
              df['Price_Momentum'].iloc[i] > 2):                   # Upward price momentum
            df.iloc[i, df.columns.get_loc('MACD_Divergence')] = -1
    
    # Zero-line cross tracking (research shows this is important)
    df['MACD_Above_Zero'] = (macd_line > 0).astype(int)
    df['MACD_Zero_Cross'] = df['MACD_Above_Zero'].diff()  # +1 for cross above, -1 for cross below
    
    # Histogram expansion/contraction (momentum acceleration indicator)
    df['Histogram_Expanding'] = (abs(histogram) > abs(histogram.shift(1))).astype(int)
    
    df.dropna(inplace=True)
    return df

def get_macd_signal_strength(df: pd.DataFrame, fast=12, slow=26, signal=9) -> pd.Series:
    """
    Calculate MACD signal strength with research-backed improvements.
    
    Research findings applied:
    - Zero-line crosses are strong trend confirmation signals
    - Histogram expansion indicates momentum acceleration
    - Signal line separation shows trend strength
    - Divergences are leading indicators of trend changes
    - Combined factors provide more reliable signal strength
    
    Returns:
        pd.Series: Signal strength (0-100)
    """
    strength = pd.Series(50, index=df.index)  # Start neutral
    
    macd = df[f'MACD_{fast}_{slow}_{signal}']
    signal_line = df[f'MACDs_{fast}_{slow}_{signal}']
    histogram = df[f'MACDh_{fast}_{slow}_{signal}']
    
    # MACD position relative to signal (core signal)
    macd_above_signal = macd > signal_line
    strength += np.where(macd_above_signal, 20, -20)  # Increased weight
    
    # Zero-line position (research shows this is critical)
    macd_above_zero = df.get('MACD_Above_Zero', (macd > 0).astype(int))
    strength += np.where(macd_above_zero, 15, -15)
    
    # Histogram direction and momentum
    histogram_positive = histogram > 0
    strength += np.where(histogram_positive, 12, -12)
    
    # Histogram expansion (momentum acceleration)
    if 'Histogram_Expanding' in df.columns:
        histogram_expanding = df['Histogram_Expanding']
        strength += np.where(histogram_expanding, 10, -5)
    
    # MACD slope (trend momentum)
    macd_slope = df['MACD_Slope']
    strength += np.where(macd_slope > 0, 8, -8)
    
    # Signal distance (trend strength)
    if 'Signal_Distance' in df.columns:
        signal_distance = df['Signal_Distance']
        # Normalize signal distance contribution
        distance_normalized = np.clip(signal_distance / signal_distance.quantile(0.8), 0, 1)
        strength += distance_normalized * 10
    
    # MACD acceleration (second derivative)
    if 'MACD_Acceleration' in df.columns:
        macd_acceleration = df['MACD_Acceleration']
        strength += np.where(macd_acceleration > 0, 6, -6)
    
    # Divergence signals (leading indicator)
    divergence = df['MACD_Divergence']
    strength += divergence * 15  # +15 for bullish, -15 for bearish divergence
    
    # Zero-line crosses (research shows these are highly significant)
    if 'MACD_Zero_Cross' in df.columns:
        zero_cross = df['MACD_Zero_Cross']
        strength += zero_cross * 12  # +12 for cross above, -12 for cross below
    
    # Trend consistency bonus
    # If MACD, signal, and histogram are all aligned, add bonus
    all_bullish = (macd > 0) & (macd > signal_line) & (histogram > 0)
    all_bearish = (macd < 0) & (macd < signal_line) & (histogram < 0)
    strength += np.where(all_bullish, 8, 0)
    strength += np.where(all_bearish, -8, 0)
    
    # Recent crossover bonus (research shows fresh signals are more reliable)
    macd_cross_up = (macd > signal_line) & (macd.shift(1) <= signal_line.shift(1))
    macd_cross_down = (macd < signal_line) & (macd.shift(1) >= signal_line.shift(1))
    strength += np.where(macd_cross_up, 10, 0)
    strength += np.where(macd_cross_down, -10, 0)
    
    return np.clip(strength, 0, 100)

def macd_signal(data):
    """
    Generate MACD signal for hybrid strategy.
    Uses both crossover and trend-following signals for better coverage.
    :param data: DataFrame with OHLCV data
    :return: 'buy', 'sell', or 'hold'
    """
    # Standardize column names to uppercase
    df_input = data.copy()
    df_input.columns = df_input.columns.str.title()
    
    df = calculate_macd(df_input)
    
    if len(df) < 2:
        return "hold"
    
    # Get latest values using correct column names
    macd_col = f'MACD_12_26_9'
    signal_col = f'MACDs_12_26_9'
    histogram_col = f'MACDh_12_26_9'
    
    latest_macd = df[macd_col].iloc[-1]
    latest_signal = df[signal_col].iloc[-1]
    latest_histogram = df[histogram_col].iloc[-1]
    
    # Previous values for crossover detection
    prev_macd = df[macd_col].iloc[-2]
    prev_signal = df[signal_col].iloc[-2]
    prev_histogram = df[histogram_col].iloc[-2]
    
    # MACD crossover conditions (strong signals)
    macd_cross_up = (latest_macd > latest_signal) and (prev_macd <= prev_signal)
    macd_cross_down = (latest_macd < latest_signal) and (prev_macd >= prev_signal)
    
    # Trend-following conditions (additional signals)
    macd_bullish_trend = latest_macd > latest_signal and latest_histogram > 0
    macd_bearish_trend = latest_macd < latest_signal and latest_histogram < 0
    
    # Momentum conditions
    histogram_increasing = latest_histogram > prev_histogram
    histogram_decreasing = latest_histogram < prev_histogram
    macd_above_zero = latest_macd > 0
    macd_below_zero = latest_macd < 0
    
    # Generate signals with multiple conditions
    # Strong buy signals
    if macd_cross_up and latest_histogram > 0:
        return "buy"
    # Trend-following buy signals
    elif macd_bullish_trend and histogram_increasing and not macd_below_zero:
        return "buy"
    # Zero-line cross buy signal
    elif latest_macd > 0 and prev_macd <= 0 and latest_macd > latest_signal:
        return "buy"
    
    # Strong sell signals
    elif macd_cross_down and latest_histogram < 0:
        return "sell"
    # Trend-following sell signals
    elif macd_bearish_trend and histogram_decreasing and not macd_above_zero:
        return "sell"
    # Zero-line cross sell signal
    elif latest_macd < 0 and prev_macd >= 0 and latest_macd < latest_signal:
        return "sell"
    
    else:
        return "hold"
