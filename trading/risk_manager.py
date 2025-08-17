"""
Risk Manager
Handles risk management and position sizing
"""

from typing import Dict, List, Optional
import pandas as pd
from datetime import datetime

from utils.logger import setup_logger

logger = setup_logger(__name__)

class RiskManager:
    """Simplified Risk Manager for basic operations"""
    
    def __init__(self, max_risk_per_trade: float = 0.02, max_portfolio_risk: float = 0.10):
        """
        Initialize Risk Manager
        
        Args:
            max_risk_per_trade: Maximum risk per trade as percentage (default 2%)
            max_portfolio_risk: Maximum total portfolio risk as percentage (default 10%)
        """
        self.max_risk_per_trade = max_risk_per_trade
        self.max_portfolio_risk = max_portfolio_risk
        self.risk_history = []
        
        logger.info(f"Risk Manager initialized - Max per trade: {max_risk_per_trade*100}%, Max portfolio: {max_portfolio_risk*100}%")
    
    def calculate_position_size(self, balance: float, entry_price: float, stop_loss: float, 
                              risk_per_trade: Optional[float] = None) -> float:
        """
        Calculate position size based on risk parameters
        
        Args:
            balance: Available balance
            entry_price: Entry price
            stop_loss: Stop loss price
            risk_per_trade: Risk per trade (overrides default if provided)
            
        Returns:
            Position size in base currency
        """
        try:
            # Use provided risk or default
            risk_pct = risk_per_trade if risk_per_trade is not None else self.max_risk_per_trade
            
            # Calculate risk amount
            risk_amount = balance * risk_pct
            
            # Calculate price difference
            price_diff = abs(entry_price - stop_loss)
            if price_diff == 0:
                logger.warning("Stop loss price equals entry price - cannot calculate position size")
                return 0.0
            
            # Calculate position size
            position_size = risk_amount / price_diff
            
            # Ensure position size doesn't exceed available balance
            max_position = balance / entry_price
            position_size = min(position_size, max_position)
            
            # Log the calculation
            self.log_risk_calculation(balance, entry_price, stop_loss, risk_pct, position_size, risk_amount)
            
            logger.info(f"Position size calculated: {position_size:.6f} (Risk: ${risk_amount:.2f})")
            return position_size
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 0.0
    
    def validate_trade_risk(self, balance: float, position_size: float, entry_price: float, 
                           stop_loss: float) -> Dict:
        """
        Validate if a trade meets risk management criteria
        
        Args:
            balance: Available balance
            position_size: Position size
            entry_price: Entry price
            stop_loss: Stop loss price
            
        Returns:
            Dictionary with validation results
        """
        try:
            # Calculate actual risk
            price_diff = abs(entry_price - stop_loss)
            actual_risk_amount = position_size * price_diff
            actual_risk_pct = (actual_risk_amount / balance) * 100 if balance > 0 else 0
            
            # Check risk limits
            risk_ok = actual_risk_pct <= (self.max_risk_per_trade * 100)
            
            # Calculate position value
            position_value = position_size * entry_price
            position_pct = (position_value / balance) * 100 if balance > 0 else 0
            
            validation_result = {
                'risk_ok': risk_ok,
                'actual_risk_amount': actual_risk_amount,
                'actual_risk_pct': actual_risk_pct,
                'max_allowed_risk_pct': self.max_risk_per_trade * 100,
                'position_value': position_value,
                'position_pct': position_pct,
                'risk_reward_ratio': self.calculate_risk_reward_ratio(entry_price, stop_loss),
                'warnings': []
            }
            
            # Add warnings for high-risk trades
            if actual_risk_pct > (self.max_risk_per_trade * 100):
                validation_result['warnings'].append(f"Risk per trade ({actual_risk_pct:.2f}%) exceeds limit ({self.max_risk_per_trade * 100:.2f}%)")
            
            if position_pct > 50:
                validation_result['warnings'].append(f"Position size ({position_pct:.2f}%) is very large")
            
            logger.info(f"Trade risk validation: {'PASSED' if risk_ok else 'FAILED'} - Risk: {actual_risk_pct:.2f}%")
            return validation_result
            
        except Exception as e:
            logger.error(f"Error validating trade risk: {e}")
            return {
                'risk_ok': False,
                'error': str(e)
            }
    
    def calculate_risk_reward_ratio(self, entry_price: float, stop_loss: float, 
                                  take_profit: Optional[float] = None) -> float:
        """
        Calculate risk-reward ratio
        
        Args:
            entry_price: Entry price
            stop_loss: Stop loss price
            take_profit: Take profit price (optional)
        
        Returns:
            Risk-reward ratio
        """
        try:
            risk = abs(entry_price - stop_loss)
            
            if take_profit:
                reward = abs(take_profit - entry_price)
            else:
                # Default to 2:1 risk-reward if no take profit specified
                reward = risk * 2
            
            if risk == 0:
                return 0.0
            
            ratio = reward / risk
            return ratio
            
        except Exception as e:
            logger.error(f"Error calculating risk-reward ratio: {e}")
            return 0.0
    
    def adjust_position_for_volatility(self, base_position_size: float, volatility: float, 
                                     base_volatility: float = 0.02) -> float:
        """
        Adjust position size based on market volatility
        
        Args:
            base_position_size: Base position size
            volatility: Current market volatility
            base_volatility: Base volatility for comparison
            
        Returns:
            Adjusted position size
        """
        try:
            if volatility <= 0 or base_volatility <= 0:
                return base_position_size
            
            # Reduce position size if volatility is high
            volatility_ratio = volatility / base_volatility
            
            if volatility_ratio > 1.5:
                # High volatility - reduce position size
                adjustment_factor = 1.0 / volatility_ratio
                adjusted_size = base_position_size * adjustment_factor
                logger.info(f"Volatility adjustment: {volatility_ratio:.2f}x → Position size reduced by {(1-adjustment_factor)*100:.1f}%")
            else:
                # Normal volatility - keep base size
                adjusted_size = base_position_size
            
            return adjusted_size
            
        except Exception as e:
            logger.error(f"Error adjusting position for volatility: {e}")
            return base_position_size
    
    def get_portfolio_risk_summary(self, positions: List[Dict], total_balance: float) -> Dict:
        """
        Get portfolio risk summary
        
        Args:
            positions: List of current positions
            total_balance: Total portfolio balance
            
        Returns:
            Portfolio risk summary
        """
        try:
            if not positions:
                return {
                    'total_risk_pct': 0.0,
                    'total_risk_amount': 0.0,
                    'position_count': 0,
                    'risk_ok': True,
                    'warnings': []
                }
            
            total_risk_amount = 0.0
            position_count = len(positions)
            
            for position in positions:
                # Calculate risk for each position
                entry_price = position.get('entry_price', 0)
                stop_loss = position.get('stop_loss', 0)
                size = position.get('size', 0)
                
                if entry_price > 0 and stop_loss > 0:
                    price_diff = abs(entry_price - stop_loss)
                    position_risk = size * price_diff
                    total_risk_amount += position_risk
            
            total_risk_pct = (total_risk_amount / total_balance) * 100 if total_balance > 0 else 0
            risk_ok = total_risk_pct <= (self.max_portfolio_risk * 100)
            
            warnings = []
            if total_risk_pct > (self.max_portfolio_risk * 100):
                warnings.append(f"Portfolio risk ({total_risk_pct:.2f}%) exceeds limit ({self.max_portfolio_risk * 100:.2f}%)")
            
            if position_count > 10:
                warnings.append(f"High number of positions ({position_count}) may increase portfolio risk")
            
            summary = {
                'total_risk_pct': total_risk_pct,
                'total_risk_amount': total_risk_amount,
                'position_count': position_count,
                'risk_ok': risk_ok,
                'warnings': warnings,
                'max_allowed_risk_pct': self.max_portfolio_risk * 100
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error calculating portfolio risk summary: {e}")
            return {
                'total_risk_pct': 0.0,
                'total_risk_amount': 0.0,
                'position_count': 0,
                'risk_ok': False,
                'error': str(e)
            }
    
    def log_risk_calculation(self, balance: float, entry_price: float, stop_loss: float, 
                           risk_pct: float, position_size: float, risk_amount: float):
        """Log risk calculation for historical tracking"""
        try:
            risk_record = {
                'timestamp': datetime.now(),
                'balance': balance,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'risk_pct': risk_pct,
                'position_size': position_size,
                'risk_amount': risk_amount
            }
            
            self.risk_history.append(risk_record)
            
            # Keep only last 1000 records
            if len(self.risk_history) > 1000:
                self.risk_history = self.risk_history[-1000:]
            
        except Exception as e:
            logger.error(f"Error logging risk calculation: {e}")
    
    def get_risk_history(self, days: int = 30) -> pd.DataFrame:
        """Get risk calculation history"""
        try:
            if not self.risk_history:
                return pd.DataFrame()
            
            df = pd.DataFrame(self.risk_history)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')
            
            # Filter by days if specified
            if days > 0:
                cutoff_date = datetime.now() - pd.Timedelta(days=days)
                df = df[df.index >= cutoff_date]
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting risk history: {e}")
            return pd.DataFrame()
    
    def update_risk_limits(self, max_risk_per_trade: Optional[float] = None, 
                          max_portfolio_risk: Optional[float] = None):
        """Update risk management limits"""
        if max_risk_per_trade is not None:
            old_limit = self.max_risk_per_trade
            self.max_risk_per_trade = max_risk_per_trade
            logger.info(f"Max risk per trade updated: {old_limit*100:.1f}% → {max_risk_per_trade*100:.1f}%")
        
        if max_portfolio_risk is not None:
            old_limit = self.max_portfolio_risk
            self.max_portfolio_risk = max_portfolio_risk
            logger.info(f"Max portfolio risk updated: {old_limit*100:.1f}% → {max_portfolio_risk*100:.1f}%")
