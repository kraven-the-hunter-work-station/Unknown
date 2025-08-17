import pandas as pd
import numpy as np
from typing import Dict, Callable, Any, Optional
from enum import Enum
import pandas as pd

# Import enhanced strategies
from strategies.ema_rsi_crossover import generate_ema_rsi_signals, execute_trades as ema_rsi_execute_trades
from strategies.macd_breakout_strategy import macd_breakout_strategy, generate_macd_signals
from strategies.custom_strategy import custom_strategy, execute_custom_trades
from strategies.hybrid_strategy import hybrid_strategy

# Import enhanced indicators
from indicators.ichimoku import calculate_ichimoku, generate_ichimoku_signals, get_ichimoku_signal_strength
from indicators.ema_rsi import get_signal_strength
from indicators.macd import get_macd_signal_strength
from indicators.advanced_indicators import calculate_all_advanced_indicators
from indicators.ut_bot import calculate_ut_bot

# Import unified risk management system
from utils.unified_risk_management import UnifiedRiskManager, risk_manager
from utils.strategy_risk_wrapper import StrategyRiskWrapper, create_risk_wrapped_strategy

# Simple logging function to avoid import issues
def log_message(message: str):
    """Simple logging function."""
    print(f"📝 Strategy Engine: {message}")

class StrategyType(Enum):
    """Enumeration of available strategy types."""
    EMA_RSI_CROSSOVER = "ema_rsi_crossover"
    MACD_BREAKOUT = "macd_breakout"
    ICHIMOKU = "ichimoku"
    CUSTOM = "custom"
    ADVANCED_MULTI = "advanced_multi"  # New multi-indicator strategy
    UT_BOT = "ut_bot"  # UT Bot Alerts strategy
    HYBRID = "hybrid"  # Hybrid strategy combining multiple indicators

class StrategyEngine:
    """
    Enhanced central strategy engine with unified risk management and advanced multi-indicator analysis.
    """
    
    def __init__(self, initial_balance: float = 10000.0, enable_risk_management: bool = True):
        """
        Initialize the strategy engine with risk management.
        
        Args:
            initial_balance: Starting balance for position calculations
            enable_risk_management: Whether to enable unified risk management
        """
        self.initial_balance = initial_balance
        self.enable_risk_management = enable_risk_management
        
        # Initialize risk management wrapper
        if enable_risk_management:
            self.risk_wrapper = StrategyRiskWrapper(
                initial_balance=initial_balance,
                max_position_pct=0.05,  # 5% position limit
                max_risk_pct=0.05,      # 5% risk limit
                atr_multiplier=2.0,     # 2x ATR for stop loss
                enable_logging=True
            )
        else:
            self.risk_wrapper = None
            
        # Strategy mapping with risk management integration
        self.strategies = {
            StrategyType.EMA_RSI_CROSSOVER: self._run_ema_rsi_strategy,
            StrategyType.MACD_BREAKOUT: self._run_macd_strategy,
            StrategyType.ICHIMOKU: self._run_ichimoku_strategy,
            StrategyType.CUSTOM: self._run_custom_strategy,
            StrategyType.ADVANCED_MULTI: self._run_advanced_multi_strategy,
            StrategyType.UT_BOT: self._run_ut_bot_strategy,
            StrategyType.HYBRID: self._run_hybrid_strategy,
        }
    
    def get_available_strategies(self) -> list:
        """Return list of available strategy types."""
        return list(self.strategies.keys())
    
    def run_strategy(self, strategy_type: StrategyType, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Run a specific strategy on the provided data with integrated risk management.
        
        Args:
            strategy_type (StrategyType): Type of strategy to run
            df (pd.DataFrame): OHLCV DataFrame
            **kwargs: Additional parameters for the strategy
            
        Returns:
            pd.DataFrame: DataFrame with signals and risk management applied
        """
        if strategy_type not in self.strategies:
            raise ValueError(f"Strategy {strategy_type} not available. Available strategies: {list(self.strategies.keys())}")
        
        # Run the base strategy
        result_df = self.strategies[strategy_type](df, **kwargs)
        
        # Apply risk management if enabled
        if self.enable_risk_management and self.risk_wrapper:
            try:
                # The strategy has already been run, so we just need to apply risk management
                result_df = self.risk_wrapper.risk_manager.add_risk_management_to_signals(
                    result_df, self.risk_wrapper.balance
                )
                
                # Log risk management application
                log_message(f"Applied risk management to {strategy_type.value} strategy")
                
            except Exception as e:
                log_message(f"Error applying risk management to {strategy_type.value}: {str(e)}")
        
        return result_df
    
    def run_strategy_with_full_risk_management(self, 
                                             strategy_type: StrategyType, 
                                             df: pd.DataFrame,
                                             simulate_execution: bool = True,
                                             **kwargs) -> Dict[str, Any]:
        """
        Run a strategy with comprehensive risk management and execution simulation.
        
        Args:
            strategy_type: Type of strategy to run
            df: OHLCV DataFrame
            simulate_execution: Whether to simulate trade execution
            **kwargs: Additional parameters for the strategy
            
        Returns:
            Dictionary with comprehensive results including execution simulation
        """
        if not self.enable_risk_management or not self.risk_wrapper:
            # Fallback to basic strategy execution
            result_df = self.run_strategy(strategy_type, df, **kwargs)
            return {
                'strategy_name': strategy_type.value,
                'dataframe': result_df,
                'risk_management_enabled': False
            }
        
        # Get the base strategy function
        strategy_function = self.strategies[strategy_type]
        strategy_name = strategy_type.value
        
        # Execute with full risk management
        return self.risk_wrapper.execute_strategy_with_risk_management(
            strategy_function, df, strategy_name, simulate_execution, **kwargs
        )
    
    def _run_ema_rsi_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Execute EMA RSI crossover strategy with improved crypto-optimized parameters."""
        # More aggressive parameters for crypto markets
        short_window = kwargs.get('short_window', 9)   # Faster response for crypto
        long_window = kwargs.get('long_window', 21)    # Better balance for volatility
        rsi_period = kwargs.get('rsi_period', 14)
        rsi_overbought = kwargs.get('rsi_overbought', 80)  # Less restrictive for crypto
        rsi_oversold = kwargs.get('rsi_oversold', 20)      # More aggressive entry
        
        df_with_signals = generate_ema_rsi_signals(
            df, short_window, long_window, rsi_period, rsi_overbought, rsi_oversold
        )
        
        # Execute trades if requested
        if kwargs.get('execute_trades', False):
            ema_rsi_execute_trades(df_with_signals)
        
        return df_with_signals
    
    def _run_macd_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Execute MACD breakout strategy."""
        # Convert string signal to DataFrame format
        df_result = df.copy()
        
        # Map string signals to numeric values
        signal_map = {
            'STRONG_BUY': 2,
            'BUY': 1,
            'HOLD': 0,
            'SELL': -1,
            'STRONG_SELL': -2
        }
        
        # Initialize all signals to 0 (HOLD)
        df_result['signal'] = 0
        
        # Generate signals for each row in the dataset (for backtesting)
        # We need at least 26 rows for MACD calculation (26-period EMA)
        min_rows = 26
        
        for i in range(min_rows, len(df)):
            # Get data up to current point for strategy calculation
            current_data = df.iloc[:i+1].copy()
            
            # Call the MACD strategy function for current data
            signal_str = macd_breakout_strategy(current_data)
            
            # Set the signal for the current row
            if signal_str in signal_map:
                df_result.iloc[i, df_result.columns.get_loc('signal')] = signal_map[signal_str]
        
        if kwargs.get('verbose', True):
            signal_counts = df_result['signal'].value_counts().sort_index()
            print(f"MACD Strategy Signal Distribution: {dict(signal_counts)}")
            print(f"Latest MACD Strategy Signal: {macd_breakout_strategy(df)}")
        
        return df_result
    
    def _run_ichimoku_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Execute Ichimoku strategy with ATR integration."""
        # Pass ATR period parameter if provided
        atr_period = kwargs.get('atr_period', 14)
        df = calculate_ichimoku(df, atr_period=atr_period)
        df = generate_ichimoku_signals(df)
        
        # Filter signals if requested
        if kwargs.get('filter_signals', True):
            signals = df[df['signal'] != 0]
            signals = signals[signals['signal'] != signals['signal'].shift(1)]
            return signals
        
        return df
    
    def _run_custom_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Execute custom strategy."""
        df_with_signals = custom_strategy(df, **kwargs)
        
        # Execute trades and get performance metrics if requested
        if kwargs.get('execute_trades', False):
            performance = execute_custom_trades(df_with_signals, kwargs.get('initial_balance', 10000))
            if kwargs.get('verbose', True):
                print(f"\nCustom Strategy Performance:")
                print(f"Total Return: {performance['total_return']:.2f}%")
                print(f"Total Trades: {performance['total_trades']}")
                print(f"Win Rate: {performance['win_rate']:.2f}%")
        
        return df_with_signals
    
    def _run_advanced_multi_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Execute advanced multi-strategy analysis combining all strategies.
        
        This strategy runs all individual strategies and combines their signals
        with weighted confidence scoring for more robust decision making.
        """
        df = df.copy()
        
        # Add all advanced indicators
        df = calculate_all_advanced_indicators(df)
        
        # Initialize result columns
        df['signal'] = 0
        df['confidence'] = 50
        df['signal_type'] = 'HOLD'
        df['combined_strength'] = 50
        
        # Strategy weights (can be adjusted based on performance)
        weights = {
            'ema_rsi': 0.3,
            'macd': 0.25,
            'ichimoku': 0.25,
            'custom': 0.2
        }
        
        try:
            # Run EMA RSI strategy
            ema_rsi_result = self._run_ema_rsi_strategy(df, **kwargs)
            ema_rsi_signals = ema_rsi_result['signal'] if 'signal' in ema_rsi_result.columns else pd.Series(0, index=df.index)
            ema_rsi_confidence = ema_rsi_result['confidence'] if 'confidence' in ema_rsi_result.columns else pd.Series(50, index=df.index)
        except:
            ema_rsi_signals = pd.Series(0, index=df.index)
            ema_rsi_confidence = pd.Series(50, index=df.index)
        
        try:
            # Run MACD strategy (convert to signal DataFrame format)
            macd_result = generate_macd_signals(df)
            macd_signals = macd_result['signal'] if 'signal' in macd_result.columns else pd.Series(0, index=df.index)
            macd_confidence = macd_result['confidence'] if 'confidence' in macd_result.columns else pd.Series(50, index=df.index)
        except:
            macd_signals = pd.Series(0, index=df.index)
            macd_confidence = pd.Series(50, index=df.index)
        
        try:
            # Run Ichimoku strategy
            ichimoku_result = self._run_ichimoku_strategy(df, **kwargs)
            ichimoku_signals = ichimoku_result['signal'] if 'signal' in ichimoku_result.columns else pd.Series(0, index=df.index)
            ichimoku_strength = get_ichimoku_signal_strength(ichimoku_result)
        except:
            ichimoku_signals = pd.Series(0, index=df.index)
            ichimoku_strength = pd.Series(50, index=df.index)
        
        try:
            # Run Custom strategy
            custom_result = self._run_custom_strategy(df, **kwargs)
            custom_signals = custom_result['signal'] if 'signal' in custom_result.columns else pd.Series(0, index=df.index)
            custom_confidence = custom_result['confidence'] if 'confidence' in custom_result.columns else pd.Series(50, index=df.index)
        except:
            custom_signals = pd.Series(0, index=df.index)
            custom_confidence = pd.Series(50, index=df.index)
        
        # Calculate additional strength indicators
        try:
            ema_rsi_strength = get_signal_strength(df)
            macd_strength = get_macd_signal_strength(df)
        except:
            ema_rsi_strength = pd.Series(50, index=df.index)
            macd_strength = pd.Series(50, index=df.index)
        
        # Combine signals with weighted approach
        for i in range(len(df)):
            # Get individual signals
            signals = {
                'ema_rsi': ema_rsi_signals.iloc[i] if i < len(ema_rsi_signals) else 0,
                'macd': macd_signals.iloc[i] if i < len(macd_signals) else 0,
                'ichimoku': ichimoku_signals.iloc[i] if i < len(ichimoku_signals) else 0,
                'custom': custom_signals.iloc[i] if i < len(custom_signals) else 0
            }
            
            # Get individual confidences/strengths
            strengths = {
                'ema_rsi': ema_rsi_strength.iloc[i] if i < len(ema_rsi_strength) else 50,
                'macd': macd_strength.iloc[i] if i < len(macd_strength) else 50,
                'ichimoku': ichimoku_strength.iloc[i] if i < len(ichimoku_strength) else 50,
                'custom': custom_confidence.iloc[i] if i < len(custom_confidence) else 50
            }
            
            # Calculate weighted signal
            bullish_weight = 0
            bearish_weight = 0
            total_weight = 0
            
            for strategy, signal in signals.items():
                weight = weights[strategy]
                strength = strengths[strategy] / 100  # Normalize to 0-1
                
                if signal > 0:  # Bullish signal
                    bullish_weight += weight * strength * abs(signal)
                elif signal < 0:  # Bearish signal
                    bearish_weight += weight * strength * abs(signal)
                
                total_weight += weight
            
            # Calculate combined signal
            if total_weight > 0:
                net_signal = (bullish_weight - bearish_weight) / total_weight
                combined_strength = (sum(strengths.values()) / len(strengths))
                
                # Determine final signal based on thresholds
                if net_signal > 0.6 and combined_strength > 70:
                    final_signal = 2  # Strong buy
                    signal_type = 'STRONG_BUY'
                    confidence = min(95, 60 + combined_strength * 0.5)
                elif net_signal > 0.3 and combined_strength > 60:
                    final_signal = 1  # Buy
                    signal_type = 'BUY'
                    confidence = min(85, 50 + combined_strength * 0.4)
                elif net_signal < -0.6 and combined_strength > 70:
                    final_signal = -2  # Strong sell
                    signal_type = 'STRONG_SELL'
                    confidence = min(95, 60 + combined_strength * 0.5)
                elif net_signal < -0.3 and combined_strength > 60:
                    final_signal = -1  # Sell
                    signal_type = 'SELL'
                    confidence = min(85, 50 + combined_strength * 0.4)
                else:
                    final_signal = 0  # Hold
                    signal_type = 'HOLD'
                    confidence = 50 + (combined_strength - 50) * 0.2
                
                df.iloc[i, df.columns.get_loc('signal')] = final_signal
                df.iloc[i, df.columns.get_loc('signal_type')] = signal_type
                df.iloc[i, df.columns.get_loc('confidence')] = confidence
                df.iloc[i, df.columns.get_loc('combined_strength')] = combined_strength
        
        return df
    
    def _run_ut_bot_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Run enhanced UT Bot strategy with improved parameters and filtering.
        
        Args:
            df (pd.DataFrame): OHLCV DataFrame
            **kwargs: Strategy parameters
            
        Returns:
            pd.DataFrame: DataFrame with enhanced UT Bot signals
        """
        # Get enhanced parameters with optimized defaults
        sensitivity = kwargs.get('sensitivity', 2.0)  # Optimized from research
        atr_period = kwargs.get('atr_period', 7)  # Optimized period
        use_heikin_ashi = kwargs.get('use_heikin_ashi', True)  # Enable by default
        ema_period = kwargs.get('ema_period', 200)  # Trend filter
        volume_filter = kwargs.get('volume_filter', True)  # Volume confirmation
        rsi_filter = kwargs.get('rsi_filter', True)  # RSI filter
        verbose = kwargs.get('verbose', False)
        
        # Calculate enhanced UT Bot signals
        df_with_ut = calculate_ut_bot(
            df, 
            sensitivity=sensitivity, 
            atr_period=atr_period, 
            use_heikin_ashi=use_heikin_ashi,
            ema_period=ema_period,
            volume_filter=volume_filter,
            rsi_filter=rsi_filter
        )
        
        # Map UT Bot signals to standard format
        df_with_ut['signal_type'] = 'HOLD'
        df_with_ut['confidence'] = 50
        
        # CRITICAL: Ensure 'signal' column exists and is properly mapped for backtesting
        df_with_ut['signal'] = 0  # Initialize with HOLD signals
        
        # Map ut_bot_signal to both signal_type and signal columns
        buy_mask = df_with_ut['ut_bot_signal'] == 1
        sell_mask = df_with_ut['ut_bot_signal'] == -1
        
        # Set signal_type and enhanced confidence based on signal strength
        df_with_ut.loc[buy_mask, 'signal_type'] = 'BUY'
        df_with_ut.loc[buy_mask, 'signal'] = 1  # BUY signal for backtesting
        
        df_with_ut.loc[sell_mask, 'signal_type'] = 'SELL'
        df_with_ut.loc[sell_mask, 'signal'] = -1  # SELL signal for backtesting
        
        # Use dynamic confidence based on signal strength if available
        if 'signal_strength' in df_with_ut.columns:
            df_with_ut['confidence'] = df_with_ut['signal_strength']
        else:
            df_with_ut.loc[buy_mask, 'confidence'] = 75
            df_with_ut.loc[sell_mask, 'confidence'] = 75
        
        # Ensure signal column is integer type
        df_with_ut['signal'] = df_with_ut['signal'].astype(int)
        
        if verbose:
            # Print strategy analysis
            buy_signals = df_with_ut[df_with_ut['signal_type'] == 'BUY']
            sell_signals = df_with_ut[df_with_ut['signal_type'] == 'SELL']
            
            print(f"\n📊 Enhanced UT Bot Strategy Analysis:")
            print(f"   Parameters: sensitivity={sensitivity}, atr_period={atr_period}, heikin_ashi={use_heikin_ashi}")
            print(f"   Filters: EMA={ema_period}, volume_filter={volume_filter}, rsi_filter={rsi_filter}")
            print(f"   Buy signals: {len(buy_signals)}")
            print(f"   Sell signals: {len(sell_signals)}")
            print(f"   Total signals: {len(buy_signals) + len(sell_signals)}")
            
            # Enhanced signal analysis
            signal_counts = df_with_ut['signal'].value_counts().sort_index()
            print(f"   Signal distribution: {dict(signal_counts)}")
            
            # Signal strength analysis
            if 'signal_strength' in df_with_ut.columns:
                avg_buy_strength = df_with_ut[df_with_ut['signal'] == 1]['signal_strength'].mean()
                avg_sell_strength = df_with_ut[df_with_ut['signal'] == -1]['signal_strength'].mean()
                print(f"   Average buy signal strength: {avg_buy_strength:.1f}")
                print(f"   Average sell signal strength: {avg_sell_strength:.1f}")
            
            if not df_with_ut.empty:
                latest_price = df_with_ut['close'].iloc[-1]
                latest_signal = df_with_ut['signal_type'].iloc[-1]
                latest_signal_value = df_with_ut['signal'].iloc[-1]
                latest_stop = df_with_ut.get('ut_bot_stop', pd.Series([None] * len(df_with_ut))).iloc[-1]
                latest_confidence = df_with_ut.get('confidence', pd.Series([50] * len(df_with_ut))).iloc[-1]
                
                print(f"   Latest price: ${latest_price:.2f}")
                print(f"   Latest signal: {latest_signal} (value: {latest_signal_value}, confidence: {latest_confidence:.1f})")
                if latest_stop is not None:
                    print(f"   Latest trailing stop: ${latest_stop:.2f}")
                
                # Show take profit levels if available
                if 'take_profit_long' in df_with_ut.columns and 'take_profit_short' in df_with_ut.columns:
                    latest_tp_long = df_with_ut['take_profit_long'].iloc[-1]
                    latest_tp_short = df_with_ut['take_profit_short'].iloc[-1]
                    print(f"   Take profit levels: Long ${latest_tp_long:.2f}, Short ${latest_tp_short:.2f}")
        
        return df_with_ut
    
    def _run_hybrid_strategy(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Execute hybrid strategy combining multiple indicator signals.
        
        Args:
            df (pd.DataFrame): OHLCV DataFrame
            **kwargs: Strategy parameters
            
        Returns:
            pd.DataFrame: DataFrame with hybrid strategy signals
        """
        from strategies.hybrid_strategy import generate_hybrid_signals
        
        # Use the efficient signal generation function
        result_df = generate_hybrid_signals(df)
        
        # Add additional columns for compatibility
        result_df['signal_type'] = 'HOLD'
        result_df['confidence'] = 50
        
        # Set signal_type and confidence based on signal values
        buy_mask = result_df['signal'] == 1
        sell_mask = result_df['signal'] == -1
        
        result_df.loc[buy_mask, 'signal_type'] = 'BUY'
        result_df.loc[buy_mask, 'confidence'] = 75
        
        result_df.loc[sell_mask, 'signal_type'] = 'SELL'
        result_df.loc[sell_mask, 'confidence'] = 75
        
        if kwargs.get('verbose', False):
            signal_counts = result_df['signal'].value_counts().sort_index()
            print(f"\n📊 Hybrid Strategy Analysis:")
            print(f"   Signal distribution: {dict(signal_counts)}")
            print(f"   Latest signal: {result_df['signal_type'].iloc[-1]}")
            print(f"   Latest confidence: {result_df['confidence'].iloc[-1]:.1f}%")
        
        return result_df

def run_strategy(strategy_type: str = "ichimoku", ticker: str = "NVDA", period: str = "2y", 
                interval: str = "1d", df: Optional[pd.DataFrame] = None, **kwargs):
    """
    Legacy function for backward compatibility and simple strategy execution.
    
    Args:
        strategy_type (str): Type of strategy to run
        ticker (str): Stock/crypto ticker symbol
        period (str): Time period for data
        interval (str): Data interval
        df (pd.DataFrame, optional): Pre-loaded data
        **kwargs: Additional strategy parameters
    """
    engine = StrategyEngine()
    
    # Convert string to StrategyType enum
    try:
        strategy_enum = StrategyType(strategy_type.lower())
    except ValueError:
        print(f"Invalid strategy type: {strategy_type}")
        print(f"Available strategies: {[s.value for s in engine.get_available_strategies()]}")
        return
    
    # If no dataframe provided, fetch data
    if df is None:
        try:
            from data.price_data import fetch_historical_data
            df = fetch_historical_data(ticker, interval, limit=100)  # Default to 100 candles
            if df is None:
                print(f"Failed to fetch data for {ticker}")
                return
            
            # Rename columns to match expected format (OHLCV)
            df = df.rename(columns={
                'open': 'Open',
                'high': 'High', 
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume'
            })
            
        except ImportError:
            print("Data fetcher not available. Please provide DataFrame directly.")
            return
    
    # Run the strategy
    result = engine.run_strategy(strategy_enum, df, **kwargs)
    
    # Handle different return types
    if isinstance(result, pd.DataFrame) and 'signal' in result.columns:
        # For strategies that return DataFrames with signals
        signals = result[result['signal'] != 0]
        if not signals.empty:
            print(f"\nFound {len(signals)} signals:")
            for date, row in signals.iterrows():
                signal_type = "BUY" if row['signal'] > 0 else "SELL"
                print(f"{signal_type} signal on {date} at price {row.get('Close', 'N/A')}")
    elif isinstance(result, str):
        # For strategies that return simple signals
        print(f"Strategy recommendation: {result}")
    
    return result
