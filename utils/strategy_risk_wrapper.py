"""
Strategy Risk Management Integration
Wraps all trading strategies with unified risk management and ATR-based position sizing.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Callable
from utils.unified_risk_management import UnifiedRiskManager, risk_manager

# Simple logging function to avoid import issues
def log_message(message: str):
    """Simple logging function."""
    print(f"📝 Strategy Wrapper: {message}")

class StrategyRiskWrapper:
    """
    Wrapper class that adds unified risk management to any trading strategy.
    Ensures all strategies use consistent ATR calculations and position sizing.
    """
    
    def __init__(self, 
                 initial_balance: float = 10000.0,
                 max_position_pct: float = 0.05,
                 max_risk_pct: float = 0.05,
                 atr_multiplier: float = 2.0,
                 enable_logging: bool = True):
        """
        Initialize the strategy risk wrapper.
        
        Args:
            initial_balance: Starting balance for position calculations
            max_position_pct: Maximum percentage of capital per position
            max_risk_pct: Maximum percentage of capital to risk per trade
            atr_multiplier: ATR multiplier for stop loss calculation
            enable_logging: Whether to log risk management decisions
        """
        self.balance = initial_balance
        self.initial_balance = initial_balance
        self.enable_logging = enable_logging
        
        # Initialize risk manager with custom parameters
        self.risk_manager = UnifiedRiskManager(
            max_position_pct=max_position_pct,
            max_risk_pct=max_risk_pct,
            atr_multiplier=atr_multiplier
        )
        
        # Track performance
        self.trades_executed = 0
        self.trades_rejected = 0
        self.total_risk_taken = 0.0
        self.max_drawdown = 0.0
        self.peak_balance = initial_balance
        
    def wrap_strategy(self, 
                     strategy_function: Callable,
                     df: pd.DataFrame,
                     strategy_name: str = "Unknown Strategy",
                     **strategy_kwargs) -> pd.DataFrame:
        """
        Wrap any strategy function with risk management.
        
        Args:
            strategy_function: The strategy function to wrap
            df: OHLCV DataFrame
            strategy_name: Name of the strategy for logging
            **strategy_kwargs: Arguments to pass to the strategy
            
        Returns:
            DataFrame with risk-managed signals and position sizing
        """
        try:
            # Log strategy start
            if self.enable_logging:
                log_message(f"Starting {strategy_name} with risk management")
            
            # Run the original strategy
            df_with_signals = strategy_function(df.copy(), **strategy_kwargs)
            
            # Ensure required columns exist
            if 'signal' not in df_with_signals.columns:
                df_with_signals['signal'] = 0
            if 'signal_strength' not in df_with_signals.columns:
                df_with_signals['signal_strength'] = 50
            
            # Apply comprehensive risk management
            df_risk_managed = self.risk_manager.add_risk_management_to_signals(
                df_with_signals, self.balance
            )
            
            # Add strategy-specific columns
            df_risk_managed['strategy_name'] = strategy_name
            df_risk_managed['original_signal_count'] = (df_with_signals['signal'] != 0).sum()
            df_risk_managed['validated_signal_count'] = (df_risk_managed['rm_validated_signal'] != 0).sum()
            
            # Calculate strategy statistics
            self._update_strategy_stats(df_risk_managed, strategy_name)
            
            # Log results
            if self.enable_logging:
                self._log_strategy_results(df_risk_managed, strategy_name)
            
            return df_risk_managed
            
        except Exception as e:
            if self.enable_logging:
                log_message(f"Error in {strategy_name}: {str(e)}")
            
            # Return original DataFrame with error indicators
            df_error = df.copy()
            df_error['signal'] = 0
            df_error['rm_validated_signal'] = 0
            df_error['strategy_name'] = strategy_name
            df_error['error'] = str(e)
            return df_error
    
    def execute_strategy_with_risk_management(self,
                                            strategy_function: Callable,
                                            df: pd.DataFrame,
                                            strategy_name: str = "Unknown Strategy",
                                            simulate_execution: bool = True,
                                            **strategy_kwargs) -> Dict[str, Any]:
        """
        Execute a strategy with full risk management and optional trade simulation.
        
        Args:
            strategy_function: The strategy function to execute
            df: OHLCV DataFrame
            strategy_name: Name of the strategy
            simulate_execution: Whether to simulate actual trade execution
            **strategy_kwargs: Arguments to pass to the strategy
            
        Returns:
            Dictionary with execution results and performance metrics
        """
        # Apply risk management to strategy
        df_risk_managed = self.wrap_strategy(
            strategy_function, df, strategy_name, **strategy_kwargs
        )
        
        # Simulate trade execution if requested
        execution_results = None
        if simulate_execution:
            execution_results = self._simulate_trade_execution(df_risk_managed, strategy_name)
        
        # Calculate comprehensive metrics
        strategy_metrics = self._calculate_strategy_metrics(df_risk_managed, execution_results)
        
        return {
            'strategy_name': strategy_name,
            'dataframe': df_risk_managed,
            'execution_results': execution_results,
            'metrics': strategy_metrics,
            'risk_management_stats': self._get_risk_management_stats(),
            'recommendations': self._generate_strategy_recommendations(df_risk_managed, strategy_metrics)
        }
    
    def _simulate_trade_execution(self, df: pd.DataFrame, strategy_name: str) -> Dict[str, Any]:
        """Simulate actual trade execution with risk management."""
        balance = self.balance
        position = 0.0
        trade_history = []
        current_position_info = None
        
        for i, row in df.iterrows():
            # Handle both uppercase and lowercase column names for close price
            if 'close' in row:
                current_price = row['close']
            elif 'Close' in row:
                current_price = row['Close']
            else:
                continue  # Skip this row if no close price available
            
            # Check for exit conditions first (stop loss, take profit)
            if current_position_info and position != 0:
                should_exit, exit_reason = self._check_exit_conditions(
                    row, current_position_info, position > 0
                )
                
                if should_exit:
                    # Execute exit
                    exit_value = position * current_price
                    pnl = exit_value - current_position_info['position_value_usd']
                    balance = exit_value
                    
                    trade_history.append({
                        'date': i,
                        'action': 'EXIT',
                        'reason': exit_reason,
                        'price': current_price,
                        'quantity': abs(position),
                        'value': exit_value,
                        'pnl': pnl,
                        'balance_after': balance
                    })
                    
                    position = 0.0
                    current_position_info = None
                    self.trades_executed += 1
            
            # Check for new entry signals
            if row['rm_validated_signal'] != 0 and position == 0:
                signal = row['rm_validated_signal']
                position_size = row['rm_position_size']
                position_value = row['rm_position_value']
                
                if position_size > 0 and balance >= position_value:
                    # Execute entry
                    position = position_size if signal > 0 else -position_size
                    balance -= position_value
                    
                    current_position_info = {
                        'entry_price': current_price,
                        'position_size': position_size,
                        'position_value_usd': position_value,
                        'stop_loss': row['rm_stop_loss'],
                        'take_profit_1': row['rm_take_profit_1'],
                        'take_profit_2': row['rm_take_profit_2'],
                        'signal_type': 'LONG' if signal > 0 else 'SHORT'
                    }
                    
                    trade_history.append({
                        'date': i,
                        'action': 'ENTRY',
                        'signal_type': current_position_info['signal_type'],
                        'price': current_price,
                        'quantity': position_size,
                        'value': position_value,
                        'stop_loss': row['rm_stop_loss'],
                        'take_profit_1': row['rm_take_profit_1'],
                        'balance_after': balance
                    })
                    
                    self.total_risk_taken += row['rm_risk_amount']
                else:
                    self.trades_rejected += 1
        
        # Close any remaining position at the end
        if position != 0:
            # Handle both uppercase and lowercase column names for close price
            if 'close' in df.columns:
                final_price = df['close'].iloc[-1]
            elif 'Close' in df.columns:
                final_price = df['Close'].iloc[-1]
            else:
                final_price = current_position_info['entry_price'] if current_position_info else 100.0  # Fallback
                
            final_value = position * final_price
            pnl = final_value - current_position_info['position_value_usd']
            balance = final_value
            
            trade_history.append({
                'date': df.index[-1],
                'action': 'FINAL_EXIT',
                'reason': 'END_OF_DATA',
                'price': df['close'].iloc[-1],
                'quantity': abs(position),
                'value': final_value,
                'pnl': pnl,
                'balance_after': balance
            })
        
        # Update internal balance
        self.balance = balance
        
        # Calculate performance metrics
        total_return = ((balance - self.initial_balance) / self.initial_balance) * 100
        
        return {
            'trade_history': trade_history,
            'initial_balance': self.initial_balance,
            'final_balance': balance,
            'total_return': total_return,
            'total_trades': len([t for t in trade_history if t['action'] in ['ENTRY', 'EXIT']]),
            'trades_executed': self.trades_executed,
            'trades_rejected': self.trades_rejected,
            'total_risk_taken': self.total_risk_taken
        }
    
    def _check_exit_conditions(self, row: pd.Series, position_info: Dict, is_long: bool) -> tuple:
        """Check if current position should be exited."""
        current_price = row['close']
        
        if is_long:
            # Long position exit conditions
            if current_price <= position_info['stop_loss']:
                return True, 'STOP_LOSS'
            elif current_price >= position_info['take_profit_1']:
                return True, 'TAKE_PROFIT_1'
            elif current_price >= position_info['take_profit_2']:
                return True, 'TAKE_PROFIT_2'
        else:
            # Short position exit conditions (opposite logic)
            if current_price >= position_info['stop_loss']:
                return True, 'STOP_LOSS'
            elif current_price <= position_info['take_profit_1']:
                return True, 'TAKE_PROFIT_1'
            elif current_price <= position_info['take_profit_2']:
                return True, 'TAKE_PROFIT_2'
        
        return False, None
    
    def _update_strategy_stats(self, df: pd.DataFrame, strategy_name: str):
        """Update internal strategy statistics."""
        current_balance = self.balance
        if current_balance > self.peak_balance:
            self.peak_balance = current_balance
        
        drawdown = (self.peak_balance - current_balance) / self.peak_balance
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
    
    def _log_strategy_results(self, df: pd.DataFrame, strategy_name: str):
        """Log strategy results for monitoring."""
        original_signals = (df['signal'] != 0).sum()
        validated_signals = (df['rm_validated_signal'] != 0).sum()
        validation_rate = (validated_signals / original_signals * 100) if original_signals > 0 else 0
        
        log_message(
            f"{strategy_name} - Signals: {original_signals} → {validated_signals} "
            f"(Validation rate: {validation_rate:.1f}%)"
        )
    
    def _calculate_strategy_metrics(self, df: pd.DataFrame, execution_results: Optional[Dict]) -> Dict[str, Any]:
        """Calculate comprehensive strategy metrics."""
        original_signals = (df['signal'] != 0).sum()
        validated_signals = (df['rm_validated_signal'] != 0).sum()
        
        metrics = {
            'signal_statistics': {
                'original_signals': original_signals,
                'validated_signals': validated_signals,
                'validation_rate': (validated_signals / original_signals * 100) if original_signals > 0 else 0,
                'rejection_rate': ((original_signals - validated_signals) / original_signals * 100) if original_signals > 0 else 0
            },
            'risk_statistics': {
                'average_position_size': df[df['rm_position_value'] > 0]['rm_position_value'].mean(),
                'average_risk_per_trade': df[df['rm_risk_amount'] > 0]['rm_risk_amount'].mean(),
                'max_single_risk': df['rm_risk_amount'].max(),
                'total_potential_risk': df['rm_risk_amount'].sum()
            }
        }
        
        if execution_results:
            metrics['execution_statistics'] = {
                'total_return': execution_results['total_return'],
                'final_balance': execution_results['final_balance'],
                'trades_executed': execution_results['trades_executed'],
                'trades_rejected': execution_results['trades_rejected'],
                'execution_rate': (execution_results['trades_executed'] / 
                                 (execution_results['trades_executed'] + execution_results['trades_rejected']) * 100)
                                 if (execution_results['trades_executed'] + execution_results['trades_rejected']) > 0 else 0
            }
        
        return metrics
    
    def _get_risk_management_stats(self) -> Dict[str, Any]:
        """Get current risk management statistics."""
        return {
            'current_balance': self.balance,
            'initial_balance': self.initial_balance,
            'peak_balance': self.peak_balance,
            'max_drawdown': self.max_drawdown * 100,
            'total_risk_taken': self.total_risk_taken,
            'trades_executed': self.trades_executed,
            'trades_rejected': self.trades_rejected,
            'risk_manager_config': {
                'max_position_pct': self.risk_manager.max_position_pct * 100,
                'max_risk_pct': self.risk_manager.max_risk_pct * 100,
                'atr_multiplier': self.risk_manager.atr_multiplier
            }
        }
    
    def _generate_strategy_recommendations(self, df: pd.DataFrame, metrics: Dict[str, Any]) -> list:
        """Generate recommendations based on strategy performance."""
        recommendations = []
        
        # Signal validation recommendations
        validation_rate = metrics['signal_statistics']['validation_rate']
        if validation_rate < 50:
            recommendations.append(
                f"⚠️  Low signal validation rate ({validation_rate:.1f}%). "
                "Consider adjusting strategy parameters or risk tolerance."
            )
        elif validation_rate > 80:
            recommendations.append(
                f"✅ Excellent signal validation rate ({validation_rate:.1f}%). "
                "Strategy is well-aligned with risk management."
            )
        
        # Risk management recommendations
        avg_risk = metrics['risk_statistics'].get('average_risk_per_trade', 0)
        if avg_risk > self.initial_balance * 0.03:  # More than 3% average risk
            recommendations.append(
                f"⚠️  High average risk per trade (${avg_risk:.2f}). "
                "Consider tightening stop losses or reducing position sizes."
            )
        
        # Execution recommendations
        if 'execution_statistics' in metrics:
            execution_rate = metrics['execution_statistics']['execution_rate']
            if execution_rate < 70:
                recommendations.append(
                    f"⚠️  Low execution rate ({execution_rate:.1f}%). "
                    "Many signals are being rejected due to risk constraints."
                )
        
        if not recommendations:
            recommendations.append("✅ Strategy performance is within acceptable risk parameters.")
        
        return recommendations
    
    def reset_balance(self, new_balance: float):
        """Reset the balance for new backtesting session."""
        self.balance = new_balance
        self.initial_balance = new_balance
        self.peak_balance = new_balance
        self.trades_executed = 0
        self.trades_rejected = 0
        self.total_risk_taken = 0.0
        self.max_drawdown = 0.0
    
    def get_performance_summary(self) -> str:
        """Get a formatted performance summary."""
        return f"""
📊 RISK MANAGEMENT PERFORMANCE SUMMARY
{'='*45}
💰 Balance: ${self.balance:,.2f} (Started: ${self.initial_balance:,.2f})
📈 Peak Balance: ${self.peak_balance:,.2f}
📉 Max Drawdown: {self.max_drawdown*100:.2f}%
🎯 Trades Executed: {self.trades_executed}
❌ Trades Rejected: {self.trades_rejected}
💸 Total Risk Taken: ${self.total_risk_taken:,.2f}
⚙️  Risk Settings: {self.risk_manager.max_position_pct*100:.1f}% pos, {self.risk_manager.max_risk_pct*100:.1f}% risk, {self.risk_manager.atr_multiplier}x ATR
"""


# Convenience functions for easy integration
def create_risk_wrapped_strategy(strategy_function: Callable, 
                                strategy_name: str,
                                initial_balance: float = 10000.0,
                                **risk_params) -> Callable:
    """
    Create a risk-wrapped version of any strategy function.
    
    Args:
        strategy_function: Original strategy function
        strategy_name: Name for logging and identification
        initial_balance: Starting balance
        **risk_params: Risk management parameters
        
    Returns:
        Wrapped strategy function
    """
    wrapper = StrategyRiskWrapper(initial_balance=initial_balance, **risk_params)
    
    def wrapped_strategy(df: pd.DataFrame, **kwargs):
        return wrapper.wrap_strategy(strategy_function, df, strategy_name, **kwargs)
    
    wrapped_strategy.risk_wrapper = wrapper
    wrapped_strategy.original_function = strategy_function
    wrapped_strategy.strategy_name = strategy_name
    
    return wrapped_strategy


# Example usage
if __name__ == '__main__':
    # This would typically be used in the strategy engine
    print("Risk Management Strategy Wrapper initialized")
    print("Use this module to wrap any trading strategy with unified risk management")
