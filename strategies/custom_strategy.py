import pandas as pd
import numpy as np
from typing import Dict, Any
from indicators.atr import calculate_atr  # Use standardized ATR calculation

def custom_strategy(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    Enhanced custom trading strategy with advanced multi-indicator analysis.
    
    Combines moving averages, RSI, MACD, Bollinger Bands, and volume analysis
    for comprehensive signal generation.
    
    Args:
        df (pd.DataFrame): OHLCV DataFrame with columns: Open, High, Low, Close, Volume
        **kwargs: Advanced parameters
    
    Returns:
        pd.DataFrame: DataFrame with enhanced signal analysis
    """
    # Enhanced parameters with intelligent defaults
    fast_ma = kwargs.get('fast_ma', 12)
    slow_ma = kwargs.get('slow_ma', 26)
    volume_threshold = kwargs.get('volume_threshold', 1.2)
    rsi_period = kwargs.get('rsi_period', 14)
    bb_period = kwargs.get('bb_period', 20)
    atr_period = kwargs.get('atr_period', 14)
    
    # Moving averages (EMA for better responsiveness)
    df[f'MA_{fast_ma}'] = df['Close'].ewm(span=fast_ma).mean()
    df[f'MA_{slow_ma}'] = df['Close'].ewm(span=slow_ma).mean()
    df['EMA_trend'] = df['Close'].ewm(span=50).mean()
    
    # RSI calculation
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean()
    rs = gain / loss.replace(0, np.inf)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    bb_sma = df['Close'].rolling(window=bb_period).mean()
    bb_std = df['Close'].rolling(window=bb_period).std()
    df['BB_Upper'] = bb_sma + (bb_std * 2)
    df['BB_Lower'] = bb_sma - (bb_std * 2)
    df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
    
    # Volume analysis
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    
    # MACD
    ema_12 = df['Close'].ewm(span=12).mean()
    ema_26 = df['Close'].ewm(span=26).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    # ATR for volatility (using standardized calculation)
    df = calculate_atr(df, period=atr_period, method='ema', clean_data=True)
    
    # Momentum indicators
    df['Price_Change'] = df['Close'].pct_change()
    df['Momentum'] = df['Close'] / df['Close'].shift(10) - 1
    
    # Stochastic Oscillator
    low_min = df['Low'].rolling(window=14).min()
    high_max = df['High'].rolling(window=14).max()
    df['Stoch_K'] = 100 * ((df['Close'] - low_min) / (high_max - low_min))
    df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
    
    # Initialize signal columns
    df['signal'] = 0
    df['signal_type'] = 'HOLD'
    df['confidence'] = 50
    df['signal_strength'] = 50
    
    # Enhanced signal generation with multiple confirmations
    for i in range(60, len(df)):  # Need enough data for all indicators
        current_close = df.iloc[i]['Close']
        
        # MA values
        current_fast = df.iloc[i][f'MA_{fast_ma}']
        current_slow = df.iloc[i][f'MA_{slow_ma}']
        prev_fast = df.iloc[i-1][f'MA_{fast_ma}']
        prev_slow = df.iloc[i-1][f'MA_{slow_ma}']
        
        # Indicator values
        rsi = df.iloc[i]['RSI']
        bb_pos = df.iloc[i]['BB_Position']
        volume_ratio = df.iloc[i]['Volume_Ratio']
        macd = df.iloc[i]['MACD']
        macd_signal = df.iloc[i]['MACD_Signal']
        macd_hist = df.iloc[i]['MACD_Histogram']
        momentum = df.iloc[i]['Momentum']
        stoch_k = df.iloc[i]['Stoch_K']
        stoch_d = df.iloc[i]['Stoch_D']
        # Volatility filter using ATR
        atr_ratio = df.iloc[i]['atr'] / current_close
        
        # Trend confirmation
        in_uptrend = current_close > df.iloc[i]['EMA_trend']
        
        # Crossover detection
        ma_cross_up = current_fast > current_slow and prev_fast <= prev_slow
        ma_cross_down = current_fast < current_slow and prev_fast >= prev_slow
        macd_cross_up = macd > macd_signal and df.iloc[i-1]['MACD'] <= df.iloc[i-1]['MACD_Signal']
        macd_cross_down = macd < macd_signal and df.iloc[i-1]['MACD'] <= df.iloc[i-1]['MACD_Signal']
        
        # Calculate signal strength
        strength = 50
        
        # Trend component
        if in_uptrend:
            strength += 15
        else:
            strength -= 15
            
        # RSI component (using traditional and more profitable thresholds)
        if 30 < rsi < 70:  # Traditional profitable range
            strength += 10
        elif rsi > 80:  # Traditional overbought
            strength -= 20
        elif rsi < 20:  # Traditional oversold
            strength += 20
            
        # MACD component
        if macd > macd_signal and macd_hist > 0:
            strength += 15
        elif macd < macd_signal and macd_hist < 0:
            strength -= 15
            
        # Volume component
        if volume_ratio > volume_threshold:
            strength += 10
        else:
            strength -= 5
            
        # Bollinger Bands component
        if 0.2 < bb_pos < 0.8:
            strength += 5
        elif bb_pos > 0.9:
            strength -= 15
        elif bb_pos < 0.1:
            strength += 15
            
        # Stochastic component
        if stoch_k > stoch_d and stoch_k < 80:
            strength += 8
        elif stoch_k < stoch_d and stoch_k > 20:
            strength -= 8
            
        # Volatility filter
        if atr_ratio > 0.06:  # High volatility
            strength -= 10
            
        strength = np.clip(strength, 0, 100)
        df.iloc[i, df.columns.get_loc('signal_strength')] = strength
        
        # Simplified buy conditions based on research findings (less restrictive)
        if (ma_cross_up and
            rsi < 70 and  # Use traditional 70 threshold
            in_uptrend and
            strength > 70):  # Lowered threshold for more signals
            df.iloc[i, df.columns.get_loc('signal')] = 2
            df.iloc[i, df.columns.get_loc('signal_type')] = 'STRONG_BUY'
            df.iloc[i, df.columns.get_loc('confidence')] = 90
            
        # Regular buy conditions (more accessible based on research)
        elif (ma_cross_up and
              rsi < 75 and  # More relaxed
              strength > 60):  # Lower threshold for more opportunities
            df.iloc[i, df.columns.get_loc('signal')] = 1
            df.iloc[i, df.columns.get_loc('signal_type')] = 'BUY'
            df.iloc[i, df.columns.get_loc('confidence')] = 75
            
        # Simplified sell conditions (more responsive)
        elif (ma_cross_down and
              rsi > 30 and  # Use traditional 30 threshold
              not in_uptrend and
              strength < 30):  # More responsive
            df.iloc[i, df.columns.get_loc('signal')] = -2
            df.iloc[i, df.columns.get_loc('signal_type')] = 'STRONG_SELL'
            df.iloc[i, df.columns.get_loc('confidence')] = 90
            
        # Regular sell conditions (more accessible)
        elif (ma_cross_down and
              strength < 40):  # Simplified condition
            df.iloc[i, df.columns.get_loc('signal')] = -1
            df.iloc[i, df.columns.get_loc('signal_type')] = 'SELL'
            df.iloc[i, df.columns.get_loc('confidence')] = 75
    
    return df

def execute_custom_trades(df: pd.DataFrame, initial_balance: float = 10000) -> Dict[str, Any]:
    """
    Execute trades based on custom strategy signals and calculate performance.
    
    Args:
        df (pd.DataFrame): DataFrame with signals
        initial_balance (float): Starting balance for simulation
    
    Returns:
        Dict[str, Any]: Performance metrics and trade history
    """
    balance = initial_balance
    position = 0  # Number of shares/coins held
    trade_history = []
    
    for i, row in df.iterrows():
        if row['signal'] == 1 and position == 0:  # Buy signal and no position
            position = balance / row['Close']  # Buy with all available balance
            balance = 0
            trade_history.append({
                'date': i,
                'action': 'BUY',
                'price': row['Close'],
                'position': position,
                'balance': balance
            })
            
        elif row['signal'] == -1 and position > 0:  # Sell signal and have position
            balance = position * row['Close']  # Sell all position
            position = 0
            trade_history.append({
                'date': i,
                'action': 'SELL',
                'price': row['Close'],
                'position': position,
                'balance': balance
            })
    
    # Calculate final value (if still holding position)
    final_value = balance + (position * df['Close'].iloc[-1] if position > 0 else 0)
    total_return = ((final_value - initial_balance) / initial_balance) * 100
    
    # Calculate some basic metrics
    if len(trade_history) > 0:
        buy_trades = [t for t in trade_history if t['action'] == 'BUY']
        sell_trades = [t for t in trade_history if t['action'] == 'SELL']
        
        if len(buy_trades) > 0 and len(sell_trades) > 0:
            # Calculate win rate (simple version)
            profitable_trades = 0
            for i in range(min(len(buy_trades), len(sell_trades))):
                if sell_trades[i]['price'] > buy_trades[i]['price']:
                    profitable_trades += 1
            
            win_rate = (profitable_trades / min(len(buy_trades), len(sell_trades))) * 100
        else:
            win_rate = 0
    else:
        win_rate = 0
    
    return {
        'initial_balance': initial_balance,
        'final_value': final_value,
        'total_return': total_return,
        'total_trades': len(trade_history),
        'win_rate': win_rate,
        'trade_history': trade_history
    }

def get_custom_strategy_params() -> Dict[str, Any]:
    """
    Get default parameters for the custom strategy.
    
    Returns:
        Dict[str, Any]: Default parameter values
    """
    return {
        'fast_ma': 10,
        'slow_ma': 30,
        'volume_threshold': 1.2,  # Volume should be 20% above average
        'description': 'Moving Average Crossover with Volume Confirmation'
    }