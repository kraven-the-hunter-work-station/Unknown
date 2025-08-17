import pandas as pd
import numpy as np
from typing import Dict, Optional

# Import the new unified risk management system
from .unified_risk_management import risk_manager, calculate_position_size_with_atr

class RiskManagement:
    """Class wrapper for risk management functionality"""
    
    def __init__(self, max_risk_per_trade: float = 0.05, max_portfolio_risk: float = 0.10):
        self.max_risk_per_trade = max_risk_per_trade
        self.max_portfolio_risk = max_portfolio_risk
        
    def calculate_position_size(self, balance: float, entry_price: float, 
                              stop_loss_price: float, position_pct: float = 0.05) -> Dict[str, float]:
        """Calculate position size with risk management"""
        return calculate_position_size_5pct_cap(balance, entry_price, stop_loss_price, position_pct)
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate ATR using unified system"""
        return risk_manager.calculate_atr_with_stop_loss(df)
    
    def calculate_position_size_with_atr(self, balance: float, entry_price: float, 
                                       current_atr: float, signal_strength: float = 50) -> Dict[str, float]:
        """Calculate position size with ATR integration"""
        return calculate_position_size_with_atr(balance, entry_price, current_atr, signal_strength)

def calculate_position_size_5pct_cap(
    balance: float, 
    entry_price: float, 
    stop_loss_price: float,
    position_pct: float = 0.05,  # Changed: Now limits position to 5% of capital
    risk_pct: float = 0.05       # This is max risk, but actual risk may be lower
) -> Dict[str, float]:
    
    # --- 1. Input Validation ---
    if entry_price <= 0 or stop_loss_price <= 0 or balance <= 0:
        print("Error: Prices and balance must be positive.")
        return {}
        
    stop_loss_distance = abs(entry_price - stop_loss_price)
    
    if stop_loss_distance == 0:
        print("Error: Stop-loss distance cannot be zero. Trade is invalid.")
        return {}

    # --- 2. Calculate Position Based on Capital Allocation (5% of capital) ---
    max_position_value = balance * position_pct  # 5% of capital
    shares = max_position_value / entry_price
    position_value = shares * entry_price
    
    # --- 3. Calculate Actual Risk ---
    actual_risk_amount = shares * stop_loss_distance
    actual_risk_pct = (actual_risk_amount / balance) * 100
    
    # --- 4. Risk Check ---
    max_risk_amount = balance * risk_pct
    if actual_risk_amount > max_risk_amount:
        print(f"Warning: This trade would risk ${actual_risk_amount:.2f} ({actual_risk_pct:.2f}%), ")
        print(f"which exceeds your maximum risk tolerance of ${max_risk_amount:.2f} ({risk_pct*100:.1f}%).")
        print("Consider widening your stop-loss or reducing position size.")
        
        # Option 1: Reduce position to meet risk limit
        shares_risk_limited = max_risk_amount / stop_loss_distance
        position_value_risk_limited = shares_risk_limited * entry_price
        
        print(f"To stay within risk limit, reduce position to {shares_risk_limited:.2f} shares ")
        print(f"(${position_value_risk_limited:.2f} or {(position_value_risk_limited/balance)*100:.2f}% of capital)")
        
        # You could automatically apply this limit:
        # shares = shares_risk_limited
        # position_value = position_value_risk_limited
        # actual_risk_amount = max_risk_amount
        # actual_risk_pct = risk_pct * 100

    # --- 5. Final Output ---
    return {
        'shares_to_trade': shares,
        'position_value_usd': position_value,
        'position_pct_of_balance': (position_value / balance) * 100,
        'risk_amount_usd': actual_risk_amount,
        'risk_pct_of_balance': actual_risk_pct,
        'stop_loss_price': stop_loss_price,
        'stop_loss_distance': stop_loss_distance
    }

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Calculate Average True Range (ATR).
    
    DEPRECATED: Use unified_risk_management.UnifiedRiskManager.calculate_atr_with_stop_loss() instead.
    This function is kept for backward compatibility.
    """
    # Use the unified risk management system
    return risk_manager.calculate_atr_with_stop_loss(df)


def calculate_position_size_with_atr_integration(
    balance: float, 
    entry_price: float, 
    current_atr: float,
    signal_strength: float = 50
) -> Dict[str, float]:
    """
    Calculate position size with ATR integration using the unified system.
    
    Args:
        balance: Account balance
        entry_price: Entry price for the trade
        current_atr: Current ATR value
        signal_strength: Signal strength (0-100)
        
    Returns:
        Position sizing information
    """
    return calculate_position_size_with_atr(balance, entry_price, current_atr, signal_strength)

# --- Example Usage ---
if __name__ == '__main__':
    # Import the new unified system for testing
    from unified_risk_management import UnifiedRiskManager
    
    # Create sample data
    data = {'high': [105, 110, 115, 120], 'low': [95, 100, 105, 110], 'close': [100, 105, 110, 115]}
    df = pd.DataFrame(data)
    
    # Initialize unified risk manager
    rm = UnifiedRiskManager()
    df = rm.calculate_atr_with_stop_loss(df)

    # --- Test with 5% capital allocation ---
    print("--- 5% Capital Allocation Test (Legacy Method) ---")
    balance = 10000.0
    entry_price = 115.0
    current_atr = df['atr'].iloc[-1]
    stop_loss_price = entry_price - (current_atr * 2)  # 2x ATR stop-loss
    
    # Test legacy function
    trade_details = calculate_position_size_5pct_cap(balance, entry_price, stop_loss_price)
    if trade_details:
        print("Legacy method results:")
        print(pd.Series(trade_details).to_string())
        
    print(f"\nBalance: ${balance}")
    print(f"Position will be exactly: ${balance * 0.05} (5% of capital)")

    # --- Test with new unified system ---
    print("\n--- Unified Risk Management Test ---")
    
    # Test new unified method
    unified_trade_details = calculate_position_size_with_atr_integration(balance, entry_price, current_atr, signal_strength=75)
    if unified_trade_details:
        print("\nUnified system results:")
        print(rm.get_position_summary(unified_trade_details))

    # --- Test with tight stop-loss ---
    print("\n--- Tight Stop-Loss Test ---")
    tight_stop = 114.9  # Very tight stop
    
    trade_details_tight = calculate_position_size_5pct_cap(balance, entry_price, tight_stop)
    if trade_details_tight:
        print("Legacy method with tight stop:")
        print(pd.Series(trade_details_tight).to_string())
        
    # Test unified system with tight stop
    tight_atr = abs(entry_price - tight_stop) / 2.0  # Reverse engineer ATR
    unified_tight_details = calculate_position_size_with_atr_integration(balance, entry_price, tight_atr, signal_strength=75)
    if unified_tight_details:
        print(f"\nUnified system with tight stop (ATR: {tight_atr:.4f}):")
        print(rm.get_position_summary(unified_tight_details))