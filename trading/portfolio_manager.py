"""
Portfolio Manager
Manages portfolio balance, positions, and performance tracking
"""

from typing import Dict, List, Optional
import pandas as pd
from datetime import datetime, timedelta

from utils.logger import setup_logger

logger = setup_logger(__name__)

class PortfolioManager:
    """Simplified Portfolio Manager for basic operations"""
    
    def __init__(self):
        self.balance_history = []
        self.position_history = []
        self.initial_balance = 10000.0  # Default demo balance
        self.current_balance = 10000.0
        
        logger.info("Portfolio Manager initialized with demo balance")
    
    def get_total_balance(self) -> float:
        """Get total portfolio balance in USDT"""
        return self.current_balance
    
    def record_balance(self, balance: float):
        """Record balance for historical tracking"""
        try:
            balance_record = {
                'timestamp': datetime.now(),
                'balance': balance
            }
            
            self.balance_history.append(balance_record)
            
            # Keep only last 1000 records
            if len(self.balance_history) > 1000:
                self.balance_history = self.balance_history[-1000:]
            
            # Set initial balance if not set
            if self.initial_balance is None:
                self.initial_balance = balance
                logger.info(f"Initial portfolio balance: {balance:.2f} USDT")
                
        except Exception as e:
            logger.error(f"Error recording balance: {e}")
    
    def get_positions(self) -> List[Dict]:
        """Get all current positions (demo implementation)"""
        # Return demo positions
        return [
            {
                'asset': 'USDT',
                'free': self.current_balance,
                'locked': 0.0,
                'total': self.current_balance
            }
        ]
    
    def get_portfolio_summary(self) -> Dict:
        """Get comprehensive portfolio summary"""
        try:
            current_balance = self.get_total_balance()
            positions = self.get_positions()
            
            # Calculate total portfolio value
            total_value = current_balance
            
            # Calculate performance metrics
            if self.initial_balance and self.initial_balance > 0:
                total_return = ((current_balance - self.initial_balance) / self.initial_balance) * 100
                total_return_abs = current_balance - self.initial_balance
            else:
                total_return = 0.0
                total_return_abs = 0.0
            
            summary = {
                'total_balance': current_balance,
                'initial_balance': self.initial_balance,
                'total_return_pct': total_return,
                'total_return_abs': total_return_abs,
                'positions': positions,
                'position_count': len(positions),
                'last_updated': datetime.now().isoformat()
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error getting portfolio summary: {e}")
            return {
                'total_balance': 0.0,
                'initial_balance': 0.0,
                'total_return_pct': 0.0,
                'total_return_abs': 0.0,
                'positions': [],
                'position_count': 0,
                'last_updated': datetime.now().isoformat()
            }
    
    def update_balance(self, new_balance: float):
        """Update current balance"""
        old_balance = self.current_balance
        self.current_balance = new_balance
        self.record_balance(new_balance)
        
        change = new_balance - old_balance
        change_pct = (change / old_balance * 100) if old_balance > 0 else 0
        
        logger.info(f"Balance updated: ${old_balance:.2f} → ${new_balance:.2f} ({change:+.2f}, {change_pct:+.2f}%)")
    
    def get_balance_history(self, days: int = 30) -> pd.DataFrame:
        """Get balance history as DataFrame"""
        try:
            if not self.balance_history:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(self.balance_history)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')
            
            # Filter by days if specified
            if days > 0:
                cutoff_date = datetime.now() - timedelta(days=days)
                df = df[df.index >= cutoff_date]
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting balance history: {e}")
            return pd.DataFrame()
    
    def get_performance_metrics(self) -> Dict:
        """Get performance metrics"""
        try:
            if not self.balance_history:
                return {}
            
            df = self.get_balance_history()
            if df.empty:
                return {}
            
            # Calculate metrics
            initial = df['balance'].iloc[0]
            final = df['balance'].iloc[-1]
            max_balance = df['balance'].max()
            min_balance = df['balance'].min()
            
            total_return = ((final - initial) / initial * 100) if initial > 0 else 0
            max_drawdown = ((max_balance - min_balance) / max_balance * 100) if max_balance > 0 else 0
            
            # Calculate daily returns
            df['daily_return'] = df['balance'].pct_change() * 100
            avg_daily_return = df['daily_return'].mean()
            daily_return_std = df['daily_return'].std()
            
            # Sharpe ratio (simplified)
            sharpe_ratio = (avg_daily_return / daily_return_std) if daily_return_std > 0 else 0
            
            metrics = {
                'total_return_pct': total_return,
                'max_drawdown_pct': max_drawdown,
                'avg_daily_return_pct': avg_daily_return,
                'daily_return_std_pct': daily_return_std,
                'sharpe_ratio': sharpe_ratio,
                'max_balance': max_balance,
                'min_balance': min_balance,
                'volatility_pct': daily_return_std
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
            return {}
