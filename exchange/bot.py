"""
Main Trading Bot Core
Orchestrates all components of the trading system
"""

import time
from typing import Dict, List, Optional
from datetime import datetime, timedelta

from utils.logger import setup_logger

logger = setup_logger(__name__)

class TradingBot:
    """Simplified Trading Bot for basic operations"""
    
    def __init__(self):
        self.running = False
        self.last_scan_time = None
        
        # Trading state
        self.active_trades = {}
        self.trade_signals = []
        self.portfolio_balance = 10000.0  # Default demo balance
        self.demo_mode = True
        
        logger.info("Trading Bot initialized in demo mode")
    
    def start(self):
        """Start the trading bot"""
        try:
            self.running = True
            logger.info("Trading Bot started")
            return True
        except Exception as e:
            logger.error(f"Failed to start Trading Bot: {e}")
            return False
    
    def stop(self):
        """Stop the trading bot"""
        try:
            self.running = False
            logger.info("Trading Bot stopped")
            return True
        except Exception as e:
            logger.error(f"Failed to stop Trading Bot: {e}")
            return False
    
    def get_status(self) -> Dict:
        """Get current bot status"""
        return {
            'running': self.running,
            'demo_mode': self.demo_mode,
            'portfolio_balance': self.portfolio_balance,
            'active_trades': len(self.active_trades),
            'last_scan_time': self.last_scan_time.isoformat() if self.last_scan_time else None
        }
    
    def update_portfolio(self, new_balance: float):
        """Update portfolio balance"""
        self.portfolio_balance = new_balance
        logger.info(f"Portfolio balance updated: ${new_balance:,.2f}")
    
    def add_trade_signal(self, signal: Dict):
        """Add a new trade signal"""
        self.trade_signals.append({
            'timestamp': datetime.now(),
            'signal': signal
        })
        logger.info(f"Trade signal added: {signal}")
    
    def get_trade_signals(self, limit: int = 10) -> List[Dict]:
        """Get recent trade signals"""
        return self.trade_signals[-limit:] if self.trade_signals else []
    
    def clear_trade_signals(self):
        """Clear all trade signals"""
        self.trade_signals.clear()
        logger.info("Trade signals cleared")
