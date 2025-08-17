"""
Trade Executor
Handles trade execution and management
"""

from typing import Dict, List, Optional
from datetime import datetime
import uuid

from utils.logger import setup_logger

logger = setup_logger(__name__)

class TradeExecutor:
    """Simplified Trade Executor for basic operations"""
    
    def __init__(self):
        self.trades = {}
        self.trade_history = []
        self.next_trade_id = 1
        
        logger.info("Trade Executor initialized")
    
    def execute_trade(self, signal: Dict, position_size: float) -> Optional[Dict]:
        """Execute a trade based on signal"""
        try:
            # Generate trade ID
            trade_id = f"TRADE_{self.next_trade_id:06d}"
            self.next_trade_id += 1
            
            # Create trade record
            trade = {
                'id': trade_id,
                'symbol': signal.get('symbol', 'UNKNOWN'),
                'side': signal.get('side', 'BUY'),
                'entry_price': signal.get('price', 0.0),
                'quantity': position_size,
                'entry_time': datetime.now(),
                'status': 'OPEN',
                'stop_loss': signal.get('stop_loss'),
                'take_profit': signal.get('take_profit'),
                'signal_strength': signal.get('strength', 0.0),
                'strategy': signal.get('strategy', 'UNKNOWN')
            }
            
            # Store trade
            self.trades[trade_id] = trade
            self.trade_history.append(trade)
            
            logger.info(f"Trade executed: {trade_id} - {trade['symbol']} {trade['side']} @ {trade['entry_price']}")
            return trade
            
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return None
    
    def close_trade(self, trade_id: str, exit_price: float, reason: str = "Manual") -> Optional[Dict]:
        """Close an open trade"""
        try:
            if trade_id not in self.trades:
                logger.warning(f"Trade {trade_id} not found")
                return None
            
            trade = self.trades[trade_id]
            if trade['status'] != 'OPEN':
                logger.warning(f"Trade {trade_id} is not open (status: {trade['status']})")
            return None
            
            # Calculate PnL
            entry_price = trade['entry_price']
            quantity = trade['quantity']
            
            if trade['side'] == 'BUY':
                pnl = (exit_price - entry_price) * quantity
            else:  # SELL
                pnl = (entry_price - exit_price) * quantity
            
            pnl_percent = (pnl / (entry_price * quantity)) * 100 if entry_price > 0 else 0
            
            # Update trade
            trade['exit_price'] = exit_price
            trade['exit_time'] = datetime.now()
            trade['status'] = 'CLOSED'
            trade['pnl'] = pnl
            trade['pnl_percent'] = pnl_percent
            trade['close_reason'] = reason
            
            # Remove from active trades
            del self.trades[trade_id]
            
            logger.info(f"Trade closed: {trade_id} - PnL: ${pnl:.2f} ({pnl_percent:+.2f}%)")
            return trade
            
        except Exception as e:
            logger.error(f"Error closing trade {trade_id}: {e}")
            return None
    
    def get_open_trades(self) -> List[Dict]:
        """Get all open trades"""
        return list(self.trades.values())
    
    def get_trade_history(self, limit: int = 100) -> List[Dict]:
        """Get trade history"""
        return self.trade_history[-limit:] if self.trade_history else []
    
    def get_trade_by_id(self, trade_id: str) -> Optional[Dict]:
        """Get trade by ID"""
        return self.trades.get(trade_id)
    
    def update_trade_stop_loss(self, trade_id: str, new_stop_loss: float) -> bool:
        """Update stop loss for a trade"""
        try:
            if trade_id not in self.trades:
                logger.warning(f"Trade {trade_id} not found")
                return False
            
            trade = self.trades[trade_id]
            old_stop_loss = trade.get('stop_loss')
            trade['stop_loss'] = new_stop_loss
            
            logger.info(f"Stop loss updated for {trade_id}: {old_stop_loss} → {new_stop_loss}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating stop loss for {trade_id}: {e}")
            return False
    
    def update_take_profit(self, trade_id: str, new_take_profit: float) -> bool:
        """Update take profit for a trade"""
        try:
            if trade_id not in self.trades:
                logger.warning(f"Trade {trade_id} not found")
                return False
            
            trade = self.trades[trade_id]
            old_take_profit = trade.get('take_profit')
            trade['take_profit'] = new_take_profit
            
            logger.info(f"Take profit updated for {trade_id}: {old_take_profit} → {new_take_profit}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating take profit for {trade_id}: {e}")
            return False
    
    def get_trade_summary(self) -> Dict:
        """Get summary of all trades"""
        try:
            if not self.trade_history:
                return {
                    'total_trades': 0,
                    'open_trades': 0,
                    'closed_trades': 0,
                    'total_pnl': 0.0,
                    'win_rate': 0.0,
                    'avg_pnl': 0.0
                }
            
            total_trades = len(self.trade_history)
            open_trades = len(self.trades)
            closed_trades = total_trades - open_trades
            
            # Calculate PnL for closed trades
            closed_trades_data = [t for t in self.trade_history if t['status'] == 'CLOSED']
            total_pnl = sum(t.get('pnl', 0) for t in closed_trades_data)
            
            # Calculate win rate
            winning_trades = [t for t in closed_trades_data if t.get('pnl', 0) > 0]
            win_rate = (len(winning_trades) / len(closed_trades_data) * 100) if closed_trades_data else 0
            
            # Calculate average PnL
            avg_pnl = total_pnl / len(closed_trades_data) if closed_trades_data else 0
            
            summary = {
                'total_trades': total_trades,
                'open_trades': open_trades,
                'closed_trades': closed_trades,
                'total_pnl': total_pnl,
                'win_rate': win_rate,
                'avg_pnl': avg_pnl,
                'winning_trades': len(winning_trades),
                'losing_trades': len(closed_trades_data) - len(winning_trades)
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error calculating trade summary: {e}")
            return {}
    
    def clear_trade_history(self):
        """Clear all trade history (useful for testing)"""
        self.trades.clear()
        self.trade_history.clear()
        self.next_trade_id = 1
        logger.info("Trade history cleared")
