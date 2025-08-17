"""
Unified Risk Management System
Integrates 5% capital allocation with ATR-based stop losses for consistent risk management across all strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, Any
from indicators.atr import calculate_atr

# Simple logging function to avoid import issues
def log_message(message: str):
    """Simple logging function."""
    print(f"📝 Risk Management: {message}")

class UnifiedRiskManager:
    """
    Unified risk management system that combines:
    1. 5% capital allocation limit
    2. ATR-based dynamic stop losses
    3. Position sizing based on volatility
    4. Risk-adjusted signal validation
    """
    
    def __init__(self, 
                 max_position_pct: float = 0.05,    # Max 5% per position
                 max_risk_pct: float = 0.05,        # Max 5% risk per trade
                 atr_multiplier: float = 2.0,       # ATR multiplier for stop loss
                 atr_period: int = 14):             # ATR calculation period
        """
        Initialize the unified risk manager.
        
        Args:
            max_position_pct: Maximum percentage of capital per position (default 5%)
            max_risk_pct: Maximum percentage of capital to risk per trade (default 5%)
            atr_multiplier: ATR multiplier for stop loss calculation (default 2.0)
            atr_period: Period for ATR calculation (default 14)
        """
        self.max_position_pct = max_position_pct
        self.max_risk_pct = max_risk_pct
        self.atr_multiplier = atr_multiplier
        self.atr_period = atr_period
        
    def calculate_atr_with_stop_loss(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate ATR and add stop loss levels to the dataframe.
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            DataFrame with ATR and stop loss columns added
        """
        # Standardize column names for ATR calculation
        df_copy = df.copy()
        
        # Handle both uppercase and lowercase column names
        column_mapping = {}
        for col in df_copy.columns:
            if col.lower() in ['high', 'low', 'close', 'open', 'volume']:
                column_mapping[col] = col.lower()
        
        # Rename columns to lowercase for consistency
        df_copy = df_copy.rename(columns=column_mapping)
        
        # Ensure we have the required columns
        required_cols = ['high', 'low', 'close']
        missing_cols = [col for col in required_cols if col not in df_copy.columns]
        if missing_cols:
            # Try to find them in uppercase
            for missing_col in missing_cols:
                upper_col = missing_col.capitalize()
                if upper_col in df.columns:
                    df_copy[missing_col] = df[upper_col]
        
        # Use the standardized ATR calculation
        df_copy = calculate_atr(df_copy, period=self.atr_period, method='ema', clean_data=True)
        
        # Calculate dynamic stop loss levels
        df_copy['atr_stop_loss_long'] = df_copy['close'] - (df_copy['atr'] * self.atr_multiplier)
        df_copy['atr_stop_loss_short'] = df_copy['close'] + (df_copy['atr'] * self.atr_multiplier)
        
        # Conservative and aggressive stop loss options
        df_copy['atr_stop_conservative'] = df_copy['close'] - (df_copy['atr'] * 1.5)
        df_copy['atr_stop_aggressive'] = df_copy['close'] - (df_copy['atr'] * 2.5)
        
        # Take profit levels (2x and 3x ATR)
        df_copy['atr_take_profit_1'] = df_copy['close'] + (df_copy['atr'] * 2.0)
        df_copy['atr_take_profit_2'] = df_copy['close'] + (df_copy['atr'] * 3.0)
        
        # Risk-reward ratio
        df_copy['atr_risk_reward_1'] = (df_copy['atr_take_profit_1'] - df_copy['close']) / (df_copy['close'] - df_copy['atr_stop_loss_long'])
        df_copy['atr_risk_reward_2'] = (df_copy['atr_take_profit_2'] - df_copy['close']) / (df_copy['close'] - df_copy['atr_stop_loss_long'])
        
        # Copy calculated columns back to original dataframe (preserving original column names)
        for col in ['atr', 'atr_stop_loss_long', 'atr_stop_loss_short', 'atr_stop_conservative', 
                   'atr_stop_aggressive', 'atr_take_profit_1', 'atr_take_profit_2', 
                   'atr_risk_reward_1', 'atr_risk_reward_2']:
            if col in df_copy.columns:
                df[col] = df_copy[col]
        
        return df
    
    def calculate_position_size(self, 
                              balance: float, 
                              entry_price: float, 
                              current_atr: float,
                              signal_strength: float = 50) -> Dict[str, Any]:
        """
        Calculate optimal position size using unified risk management.
        
        Args:
            balance: Current account balance
            entry_price: Entry price for the trade
            current_atr: Current ATR value
            signal_strength: Signal strength (0-100, affects position sizing)
            
        Returns:
            Dictionary with position sizing details
        """
        # Calculate ATR-based stop loss
        stop_loss_price = entry_price - (current_atr * self.atr_multiplier)
        stop_loss_distance = abs(entry_price - stop_loss_price)
        
        # Input validation
        if entry_price <= 0 or stop_loss_price <= 0 or balance <= 0:
            return {
                'error': 'Invalid input parameters',
                'shares_to_trade': 0,
                'position_value_usd': 0,
                'risk_amount_usd': 0
            }
            
        if stop_loss_distance == 0:
            return {
                'error': 'Stop-loss distance cannot be zero',
                'shares_to_trade': 0,
                'position_value_usd': 0,
                'risk_amount_usd': 0
            }
        
        # Method 1: 5% Capital Allocation (primary method)
        max_position_value = balance * self.max_position_pct
        shares_by_capital = max_position_value / entry_price
        
        # Method 2: Risk-based position sizing (secondary constraint)
        max_risk_amount = balance * self.max_risk_pct
        shares_by_risk = max_risk_amount / stop_loss_distance
        
        # Use the smaller of the two (most conservative)
        shares = min(shares_by_capital, shares_by_risk)
        
        # Adjust based on signal strength (50% = normal, 100% = max confidence)
        signal_multiplier = min(1.0, signal_strength / 50.0)  # Cap at 100% position
        shares *= signal_multiplier
        
        # Calculate final values
        position_value = shares * entry_price
        actual_risk_amount = shares * stop_loss_distance
        actual_risk_pct = (actual_risk_amount / balance) * 100
        
        # ATR-based volatility assessment
        atr_percentage = (current_atr / entry_price) * 100
        volatility_level = self._assess_volatility(atr_percentage)
        
        # Volatility-based position adjustment
        if volatility_level == 'HIGH':
            shares *= 0.75  # Reduce position by 25% for high volatility
            position_value = shares * entry_price
            actual_risk_amount = shares * stop_loss_distance
            actual_risk_pct = (actual_risk_amount / balance) * 100
        elif volatility_level == 'EXTREME':
            shares *= 0.5   # Reduce position by 50% for extreme volatility
            position_value = shares * entry_price
            actual_risk_amount = shares * stop_loss_distance
            actual_risk_pct = (actual_risk_amount / balance) * 100
        
        return {
            'shares_to_trade': round(shares, 6),
            'position_value_usd': round(position_value, 2),
            'position_pct_of_balance': round((position_value / balance) * 100, 2),
            'risk_amount_usd': round(actual_risk_amount, 2),
            'risk_pct_of_balance': round(actual_risk_pct, 2),
            'stop_loss_price': round(stop_loss_price, 6),
            'stop_loss_distance': round(stop_loss_distance, 6),
            'atr_value': round(current_atr, 6),
            'atr_percentage': round(atr_percentage, 2),
            'volatility_level': volatility_level,
            'signal_strength': signal_strength,
            'signal_multiplier': round(signal_multiplier, 2),
            'method_used': 'capital_allocation' if shares_by_capital <= shares_by_risk else 'risk_based',
            'take_profit_1': round(entry_price + (current_atr * 2.0), 6),
            'take_profit_2': round(entry_price + (current_atr * 3.0), 6),
            'risk_reward_1': round((2.0 * current_atr) / (self.atr_multiplier * current_atr), 2),
            'risk_reward_2': round((3.0 * current_atr) / (self.atr_multiplier * current_atr), 2)
        }
    
    def _assess_volatility(self, atr_percentage: float) -> str:
        """Assess volatility level based on ATR percentage."""
        if atr_percentage > 8.0:
            return 'EXTREME'
        elif atr_percentage > 5.0:
            return 'HIGH'
        elif atr_percentage > 3.0:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def validate_trade_signal(self, 
                            df: pd.DataFrame, 
                            index: int, 
                            signal: int,
                            balance: float) -> Dict[str, Any]:
        """
        Validate a trade signal against risk management criteria.
        
        Args:
            df: DataFrame with OHLCV and ATR data
            index: Current row index
            signal: Trade signal (1 for buy, -1 for sell, 0 for hold)
            balance: Current account balance
            
        Returns:
            Dictionary with validation results and position sizing
        """
        if index >= len(df) or signal == 0:
            return {
                'validated': False,
                'reason': 'No signal or invalid index',
                'original_signal': signal,
                'final_signal': 0,
                'position_size': 0
            }
        
        current_row = df.iloc[index]
        
        # Handle both uppercase and lowercase column names for close price
        if 'close' in current_row:
            entry_price = current_row['close']
        elif 'Close' in current_row:
            entry_price = current_row['Close']
        else:
            return {
                'validated': False,
                'reason': 'Close price column not found',
                'original_signal': signal,
                'final_signal': 0,
                'position_size': 0
            }
            
        current_atr = current_row.get('atr', 0)
        
        if current_atr == 0:
            return {
                'validated': False,
                'reason': 'ATR not available',
                'original_signal': signal,
                'final_signal': 0,
                'position_size': 0
            }
        
        # Get signal strength if available
        signal_strength = current_row.get('signal_strength', 50)
        
        # Calculate position size
        position_info = self.calculate_position_size(balance, entry_price, current_atr, signal_strength)
        
        if 'error' in position_info:
            return {
                'validated': False,
                'reason': position_info['error'],
                'original_signal': signal,
                'final_signal': 0,
                'position_size': 0
            }
        
        # Risk validation checks
        validation_checks = {
            'risk_acceptable': position_info['risk_pct_of_balance'] <= self.max_risk_pct * 100,
            'position_size_acceptable': position_info['position_pct_of_balance'] <= self.max_position_pct * 100,
            'volatility_acceptable': position_info['volatility_level'] != 'EXTREME',
            'minimum_position': position_info['position_value_usd'] >= 10.0  # Minimum $10 position
        }
        
        all_checks_passed = all(validation_checks.values())
        
        # Adjust signal strength based on risk factors
        if position_info['volatility_level'] == 'HIGH':
            signal_strength *= 0.8
        elif position_info['volatility_level'] == 'EXTREME':
            signal_strength *= 0.5
        
        final_signal = signal if all_checks_passed else 0
        
        return {
            'validated': all_checks_passed,
            'validation_checks': validation_checks,
            'reason': 'All checks passed' if all_checks_passed else 'Risk management constraints not met',
            'original_signal': signal,
            'final_signal': final_signal,
            'adjusted_signal_strength': round(signal_strength, 2),
            'position_sizing': position_info,
            'trade_recommendation': self._generate_trade_recommendation(position_info, validation_checks)
        }
    
    def _generate_trade_recommendation(self, position_info: Dict[str, Any], validation_checks: Dict[str, bool]) -> str:
        """Generate human-readable trade recommendation."""
        if not all(validation_checks.values()):
            failed_checks = [check for check, passed in validation_checks.items() if not passed]
            return f"❌ Trade rejected due to: {', '.join(failed_checks)}"
        
        volatility = position_info['volatility_level']
        risk_reward = position_info['risk_reward_1']
        
        if volatility == 'LOW' and risk_reward >= 2.0:
            return f"✅ EXCELLENT trade setup (Low vol, RR: {risk_reward:.1f}:1)"
        elif volatility in ['LOW', 'MEDIUM'] and risk_reward >= 1.5:
            return f"✅ GOOD trade setup (Vol: {volatility}, RR: {risk_reward:.1f}:1)"
        elif risk_reward >= 1.0:
            return f"⚠️ ACCEPTABLE trade (Vol: {volatility}, RR: {risk_reward:.1f}:1)"
        else:
            return f"⚠️ RISKY trade (Vol: {volatility}, RR: {risk_reward:.1f}:1)"
    
    def add_risk_management_to_signals(self, df: pd.DataFrame, balance: float) -> pd.DataFrame:
        """
        Add comprehensive risk management columns to a signals DataFrame.
        
        Args:
            df: DataFrame with trading signals
            balance: Current account balance
            
        Returns:
            DataFrame with risk management columns added
        """
        # Ensure ATR is calculated
        df = self.calculate_atr_with_stop_loss(df)
        
        # Initialize new columns
        df['rm_validated_signal'] = 0
        df['rm_position_size'] = 0.0
        df['rm_position_value'] = 0.0
        df['rm_risk_amount'] = 0.0
        df['rm_risk_percentage'] = 0.0
        df['rm_stop_loss'] = 0.0
        df['rm_take_profit_1'] = 0.0
        df['rm_take_profit_2'] = 0.0
        df['rm_validation_status'] = 'NOT_VALIDATED'
        df['rm_recommendation'] = 'NO_SIGNAL'
        
        # Process each row with a signal
        for i in range(len(df)):
            if 'signal' in df.columns and df.iloc[i]['signal'] != 0:
                validation_result = self.validate_trade_signal(df, i, df.iloc[i]['signal'], balance)
                
                # Update the DataFrame with validation results
                df.iloc[i, df.columns.get_loc('rm_validated_signal')] = validation_result['final_signal']
                df.iloc[i, df.columns.get_loc('rm_validation_status')] = 'VALIDATED' if validation_result['validated'] else 'REJECTED'
                df.iloc[i, df.columns.get_loc('rm_recommendation')] = validation_result.get('trade_recommendation', 'NO_RECOMMENDATION')
                
                if validation_result['validated'] and 'position_sizing' in validation_result:
                    pos_info = validation_result['position_sizing']
                    df.iloc[i, df.columns.get_loc('rm_position_size')] = pos_info['shares_to_trade']
                    df.iloc[i, df.columns.get_loc('rm_position_value')] = pos_info['position_value_usd']
                    df.iloc[i, df.columns.get_loc('rm_risk_amount')] = pos_info['risk_amount_usd']
                    df.iloc[i, df.columns.get_loc('rm_risk_percentage')] = pos_info['risk_pct_of_balance']
                    df.iloc[i, df.columns.get_loc('rm_stop_loss')] = pos_info['stop_loss_price']
                    df.iloc[i, df.columns.get_loc('rm_take_profit_1')] = pos_info['take_profit_1']
                    df.iloc[i, df.columns.get_loc('rm_take_profit_2')] = pos_info['take_profit_2']
        
        return df
    
    def get_position_summary(self, position_info: Dict[str, Any]) -> str:
        """Generate a formatted summary of position sizing information."""
        if 'error' in position_info:
            return f"❌ Error: {position_info['error']}"
        
        summary = f"""
📊 POSITION SIZING SUMMARY
{'='*40}
💰 Position Value: ${position_info['position_value_usd']:,.2f} ({position_info['position_pct_of_balance']:.2f}% of capital)
📏 Position Size: {position_info['shares_to_trade']:.6f} shares/units
🎯 Risk Amount: ${position_info['risk_amount_usd']:,.2f} ({position_info['risk_pct_of_balance']:.2f}% of capital)
🛑 Stop Loss: ${position_info['stop_loss_price']:.6f} (Distance: ${position_info['stop_loss_distance']:.6f})
🎯 Take Profit 1: ${position_info['take_profit_1']:.6f} (RR: {position_info['risk_reward_1']:.1f}:1)
🎯 Take Profit 2: ${position_info['take_profit_2']:.6f} (RR: {position_info['risk_reward_2']:.1f}:1)
📈 ATR: ${position_info['atr_value']:.6f} ({position_info['atr_percentage']:.2f}% of price)
⚡ Volatility: {position_info['volatility_level']}
💪 Signal Strength: {position_info['signal_strength']:.0f}% (Multiplier: {position_info['signal_multiplier']:.2f})
🔧 Method: {position_info['method_used'].replace('_', ' ').title()}
"""
        return summary


# Global instance for easy import
risk_manager = UnifiedRiskManager()

# Convenience functions for backward compatibility
def calculate_position_size_with_atr(balance: float, entry_price: float, current_atr: float, signal_strength: float = 50) -> Dict[str, Any]:
    """Convenience function for position sizing with ATR."""
    return risk_manager.calculate_position_size(balance, entry_price, current_atr, signal_strength)

def validate_signal_with_risk_management(df: pd.DataFrame, index: int, signal: int, balance: float) -> Dict[str, Any]:
    """Convenience function for signal validation."""
    return risk_manager.validate_trade_signal(df, index, signal, balance)

def add_atr_and_risk_management(df: pd.DataFrame, balance: float) -> pd.DataFrame:
    """Convenience function to add ATR and risk management to any DataFrame."""
    return risk_manager.add_risk_management_to_signals(df, balance)


# Example usage and testing
if __name__ == '__main__':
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
    
    # Add some sample signals
    sample_data['signal'] = 0
    sample_data['signal_strength'] = 50
    sample_data.loc[10:15, 'signal'] = 1  # Buy signals
    sample_data.loc[10:15, 'signal_strength'] = 75
    sample_data.loc[50:55, 'signal'] = -1  # Sell signals
    sample_data.loc[50:55, 'signal_strength'] = 80
    
    # Test the unified risk management
    print("=== Testing Unified Risk Management System ===")
    
    # Initialize risk manager
    rm = UnifiedRiskManager(max_position_pct=0.05, max_risk_pct=0.05, atr_multiplier=2.0)
    
    # Test 1: Calculate position size
    balance = 10000.0
    entry_price = sample_data['close'].iloc[-1]
    sample_data_with_atr = rm.calculate_atr_with_stop_loss(sample_data)
    current_atr = sample_data_with_atr['atr'].iloc[-1]
    
    print("\n--- Test 1: Position Sizing ---")
    position_info = rm.calculate_position_size(balance, entry_price, current_atr, signal_strength=75)
    print(rm.get_position_summary(position_info))
    
    # Test 2: Signal validation
    print("\n--- Test 2: Signal Validation ---")
    validation_result = rm.validate_trade_signal(sample_data_with_atr, len(sample_data_with_atr)-1, 1, balance)
    print(f"Signal validated: {validation_result['validated']}")
    print(f"Recommendation: {validation_result.get('trade_recommendation', 'None')}")
    
    # Test 3: Full DataFrame processing
    print("\n--- Test 3: Full DataFrame Processing ---")
    result_df = rm.add_risk_management_to_signals(sample_data, balance)
    validated_signals = result_df[result_df['rm_validated_signal'] != 0]
    
    print(f"Original signals: {len(sample_data[sample_data['signal'] != 0])}")
    print(f"Validated signals: {len(validated_signals)}")
    print(f"Signal validation rate: {len(validated_signals) / len(sample_data[sample_data['signal'] != 0]) * 100:.1f}%")
    
    if len(validated_signals) > 0:
        print("\nValidated signals summary:")
        print(validated_signals[['date', 'signal', 'rm_validated_signal', 'rm_position_value', 'rm_risk_percentage', 'rm_recommendation']].to_string())
    
    print("\n=== Unified Risk Management Test Completed ===")
