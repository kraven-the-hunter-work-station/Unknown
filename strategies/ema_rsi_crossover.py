import pandas as pd
import numpy as np
from indicators.ema_rsi import calculate_ema_rsi, get_signal_strength

def generate_ema_rsi_signals(df: pd.DataFrame,
                             short_window=12,
                             long_window=26,
                             rsi_period=14,
                             rsi_overbought=70,
                             rsi_oversold=30) -> pd.DataFrame:
    """
    Enhanced EMA RSI strategy with multiple confirmation signals and adaptive thresholds.

    Args:
        df (pd.DataFrame): OHLCV DataFrame.
        short_window (int): Short EMA length.
        long_window (int): Long EMA length.
        rsi_period (int): RSI period.
        rsi_overbought (int): Overbought RSI threshold.
        rsi_oversold (int): Oversold RSI threshold.

    Returns:
        pd.DataFrame: DataFrame with enhanced signal analysis.
    """
    df = calculate_ema_rsi(df, short_window, long_window, rsi_period)

    short_col = f'EMA_{short_window}'
    long_col = f'EMA_{long_window}'
    rsi_col = f'RSI_{rsi_period}'
    
    # Add trend filter (50-period EMA)
    df['EMA_trend'] = df['Close'].ewm(span=50).mean()
    
    # Calculate signal strength
    df['signal_strength'] = get_signal_strength(df, rsi_period)

    # Enhanced conditions with multiple confirmations
    # EMA crossover detection
    ema_cross_up = (df[short_col] > df[long_col]) & (df[short_col].shift(1) <= df[long_col].shift(1))
    ema_cross_down = (df[short_col] < df[long_col]) & (df[short_col].shift(1) >= df[long_col].shift(1))
    
    # Trend confirmation
    in_uptrend = df['Close'] > df['EMA_trend']
    
    # RSI conditions with research-backed profitable thresholds
    rsi_not_overbought = df[rsi_col] < rsi_overbought  # 70 threshold
    rsi_not_oversold = df[rsi_col] > rsi_oversold      # 30 threshold
    rsi_bullish_momentum = (df[rsi_col] > 40) & (df[rsi_col] < 60)  # Strong momentum zone
    rsi_oversold_bounce = df[rsi_col] < 35             # Oversold bounce opportunity
    rsi_overbought_sell = df[rsi_col] > 65             # Overbought sell signal
    
    # Volume confirmation (research shows less restrictive is more profitable)
    volume_above_avg = df['Volume_Ratio'] > 1.05  # Even less restrictive
    volume_strong = df['Volume_Ratio'] > 1.3      # Strong volume confirmation
    
    # Momentum indicators (research-backed)
    momentum_positive = df['Momentum'] > 0
    momentum_strong = df['Momentum'] > 0.02       # 2% momentum threshold
    
    # Price action confirmation
    price_above_ema_fast = df['Close'] > df[short_col]
    price_momentum_up = df['Close'] > df['Close'].shift(3)  # 3-period price momentum
    
    # Research-optimized buy conditions (focus on trend following and momentum)
    strong_buy = (
        ema_cross_up &
        in_uptrend &
        (rsi_bullish_momentum | rsi_oversold_bounce) &
        momentum_positive &
        volume_above_avg &
        (df['signal_strength'] > 60)  # Research-optimized threshold
    )
    
    # Medium buy with relaxed conditions for more opportunities
    medium_buy = (
        ema_cross_up &
        rsi_not_overbought &
        price_above_ema_fast &
        (df['signal_strength'] > 50)  # Lower threshold for more signals
    )
    
    # Quick momentum buy for trending markets
    momentum_buy = (
        ~ema_cross_up &  # Not crossover dependent
        in_uptrend &
        rsi_oversold_bounce &
        momentum_strong &
        volume_strong &
        price_momentum_up &
        (df['signal_strength'] > 65)
    )
    
    # Research-optimized sell conditions
    strong_sell = (
        ema_cross_down &
        ~in_uptrend &
        (rsi_overbought_sell | (df[rsi_col] > rsi_oversold)) &
        (df['signal_strength'] < 40)  # More responsive
    )
    
    # Medium sell with trend-following approach
    medium_sell = (
        ema_cross_down &
        rsi_not_oversold &
        (df['signal_strength'] < 50)  # Earlier exit signal
    )
    
    # Momentum-based sell for rapid trend changes
    momentum_sell = (
        ~ema_cross_down &  # Not crossover dependent
        ~in_uptrend &
        rsi_overbought_sell &
        (df['Momentum'] < -0.02) &  # Negative momentum
        volume_strong &
        (df['signal_strength'] < 35)
    )
    
    # Exit conditions (research-based improvements)
    exit_long = (
        ~in_uptrend |
        (df[rsi_col] > 80) |  # Traditional overbought exit
        (df['ATR'] > df['Close'] * 0.06) |  # Volatility-based exit
        (df['Momentum'] < -0.03)  # Momentum reversal exit
    )

    # Assign signals with research-optimized strength levels
    df['signal'] = 0
    df['signal_type'] = 'HOLD'
    df['confidence'] = 50
    
    # Strong signals (highest priority)
    df.loc[strong_buy, 'signal'] = 2
    df.loc[strong_buy, 'signal_type'] = 'STRONG_BUY'
    df.loc[strong_buy, 'confidence'] = 85  # Research-backed confidence
    
    df.loc[strong_sell, 'signal'] = -2
    df.loc[strong_sell, 'signal_type'] = 'STRONG_SELL'
    df.loc[strong_sell, 'confidence'] = 85
    
    # Momentum signals (second priority - only if no strong signal)
    momentum_buy_mask = momentum_buy & (df['signal'] == 0)
    df.loc[momentum_buy_mask, 'signal'] = 2
    df.loc[momentum_buy_mask, 'signal_type'] = 'MOMENTUM_BUY'
    df.loc[momentum_buy_mask, 'confidence'] = 80
    
    momentum_sell_mask = momentum_sell & (df['signal'] == 0)
    df.loc[momentum_sell_mask, 'signal'] = -2
    df.loc[momentum_sell_mask, 'signal_type'] = 'MOMENTUM_SELL'
    df.loc[momentum_sell_mask, 'confidence'] = 80
    
    # Medium signals (third priority - only if no stronger signal)
    medium_buy_mask = medium_buy & (df['signal'] == 0)
    df.loc[medium_buy_mask, 'signal'] = 1
    df.loc[medium_buy_mask, 'signal_type'] = 'BUY'
    df.loc[medium_buy_mask, 'confidence'] = 70  # Research-optimized confidence
    
    medium_sell_mask = medium_sell & (df['signal'] == 0)
    df.loc[medium_sell_mask, 'signal'] = -1
    df.loc[medium_sell_mask, 'signal_type'] = 'SELL'
    df.loc[medium_sell_mask, 'confidence'] = 70

    return df

def execute_trades(df: pd.DataFrame):
    """
    Simulates trade execution based on the generated signals.
    """
    position = None
    for date, row in df.iterrows():
        if row['signal'] == 1 and position is None:
            position = 'long'
            print(f"BUY {date.strftime('%Y-%m-%d')} @ {row['Close']:.2f}")
        elif row['signal'] == -1 and position == 'long':
            position = None
            print(f"SELL {date.strftime('%Y-%m-%d')} @ {row['Close']:.2f}")
