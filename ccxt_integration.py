#!/usr/bin/env python3
"""
CCXT Integration Module for Real-time Market Data and Automated Trading
Provides unified interface for multiple exchanges with live trading capabilities
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import time
import logging
from dataclasses import dataclass
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TradeSignal:
    """Trade signal data structure"""
    symbol: str
    side: str  # 'buy' or 'sell'
    amount: float
    price: Optional[float] = None  # None for market orders
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

@dataclass
class Position:
    """Position data structure"""
    symbol: str
    side: str
    amount: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    timestamp: datetime

class CCXTManager:
    """Unified CCXT manager for multiple exchanges"""
    
    def __init__(self, exchange_name='binance', testnet=True, api_credentials=None):
        """
        Initialize CCXT manager
        
        Args:
            exchange_name: Exchange to use (binance, bybit, okx, etc.)
            testnet: Use testnet/sandbox mode
            api_credentials: Dict with apiKey, secret, password (if needed)
        """
        self.exchange_name = exchange_name
        self.testnet = testnet
        self.exchange = None
        self.positions = {}
        self.active_orders = {}
        
        # Initialize exchange
        self._initialize_exchange(api_credentials)
        
    def _initialize_exchange(self, api_credentials=None):
        """Initialize the exchange connection"""
        try:
            exchange_class = getattr(ccxt, self.exchange_name)
            
            config = {
                'enableRateLimit': True,
                'sandbox': self.testnet,  # Use testnet
            }
            
            # Add API credentials if provided
            if api_credentials:
                config.update(api_credentials)
            
            self.exchange = exchange_class(config)
            
            # Test connection
            markets = self.exchange.load_markets()
            logger.info(f"✅ Connected to {self.exchange_name} ({'testnet' if self.testnet else 'live'})")
            logger.info(f"📊 Available markets: {len(markets)}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize {self.exchange_name}: {e}")
            # Fallback to public-only mode
            self.exchange = exchange_class({'enableRateLimit': True})
            logger.warning("⚠️ Running in public-only mode (no trading)")
    
    def get_real_time_price(self, symbol: str) -> Dict[str, Any]:
        """Get real-time price data for a symbol"""
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return {
                'symbol': symbol,
                'price': ticker['last'],
                'bid': ticker['bid'],
                'ask': ticker['ask'],
                'volume': ticker['baseVolume'],
                'change_24h': ticker['percentage'],
                'timestamp': datetime.fromtimestamp(ticker['timestamp'] / 1000)
            }
        except Exception as e:
            logger.error(f"❌ Error fetching price for {symbol}: {e}")
            return None
    
    def get_real_time_ohlcv(self, symbol: str, timeframe: str = '1m', limit: int = 100) -> pd.DataFrame:
        """Get real-time OHLCV data"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Rename columns to match backtesting format
            df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            
            logger.info(f"📊 Fetched {len(df)} {timeframe} candles for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"❌ Error fetching OHLCV for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_account_balance(self) -> Dict[str, float]:
        """Get account balance"""
        try:
            balance = self.exchange.fetch_balance()
            return {
                'total': balance['total'],
                'free': balance['free'],
                'used': balance['used']
            }
        except Exception as e:
            logger.error(f"❌ Error fetching balance: {e}")
            return {}
    
    def place_market_order(self, symbol: str, side: str, amount: float) -> Dict[str, Any]:
        """Place a market order"""
        try:
            order = self.exchange.create_market_order(symbol, side, amount)
            logger.info(f"✅ Market {side} order placed: {amount} {symbol} at market price")
            return order
        except Exception as e:
            logger.error(f"❌ Error placing market order: {e}")
            return None
    
    def place_limit_order(self, symbol: str, side: str, amount: float, price: float) -> Dict[str, Any]:
        """Place a limit order"""
        try:
            order = self.exchange.create_limit_order(symbol, side, amount, price)
            logger.info(f"✅ Limit {side} order placed: {amount} {symbol} at ${price}")
            return order
        except Exception as e:
            logger.error(f"❌ Error placing limit order: {e}")
            return None
    
    def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order"""
        try:
            self.exchange.cancel_order(order_id, symbol)
            logger.info(f"✅ Order {order_id} cancelled")
            return True
        except Exception as e:
            logger.error(f"❌ Error cancelling order {order_id}: {e}")
            return False
    
    def get_open_orders(self, symbol: str = None) -> List[Dict[str, Any]]:
        """Get open orders"""
        try:
            orders = self.exchange.fetch_open_orders(symbol)
            return orders
        except Exception as e:
            logger.error(f"❌ Error fetching open orders: {e}")
            return []
    
    def get_positions(self) -> List[Position]:
        """Get current positions"""
        try:
            positions = self.exchange.fetch_positions()
            position_list = []
            
            for pos in positions:
                if pos['contracts'] > 0:  # Only active positions
                    position_list.append(Position(
                        symbol=pos['symbol'],
                        side=pos['side'],
                        amount=pos['contracts'],
                        entry_price=pos['entryPrice'],
                        current_price=pos['markPrice'],
                        unrealized_pnl=pos['unrealizedPnl'],
                        timestamp=datetime.fromtimestamp(pos['timestamp'] / 1000)
                    ))
            
            return position_list
        except Exception as e:
            logger.error(f"❌ Error fetching positions: {e}")
            return []

class LiveTradingEngine:
    """Live trading engine with strategy execution"""
    
    def __init__(self, ccxt_manager: CCXTManager, initial_balance: float = 10000):
        self.ccxt_manager = ccxt_manager
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.positions = {}
        self.trade_history = []
        self.is_running = False
        
    def execute_signal(self, signal: TradeSignal) -> bool:
        """Execute a trading signal"""
        try:
            logger.info(f"🎯 Executing signal: {signal.side.upper()} {signal.amount} {signal.symbol}")
            
            # Get current price for validation
            price_data = self.ccxt_manager.get_real_time_price(signal.symbol)
            if not price_data:
                logger.error(f"❌ Could not get price for {signal.symbol}")
                return False
            
            current_price = price_data['price']
            
            # Execute the trade
            if signal.price is None:  # Market order
                order = self.ccxt_manager.place_market_order(
                    signal.symbol, signal.side, signal.amount
                )
            else:  # Limit order
                order = self.ccxt_manager.place_limit_order(
                    signal.symbol, signal.side, signal.amount, signal.price
                )
            
            if order:
                # Record the trade
                trade_record = {
                    'timestamp': signal.timestamp,
                    'symbol': signal.symbol,
                    'side': signal.side,
                    'amount': signal.amount,
                    'price': signal.price or current_price,
                    'order_id': order.get('id'),
                    'status': 'executed'
                }
                self.trade_history.append(trade_record)
                
                # Update positions
                self._update_position(signal.symbol, signal.side, signal.amount, current_price)
                
                logger.info(f"✅ Trade executed successfully")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"❌ Error executing signal: {e}")
            return False
    
    def _update_position(self, symbol: str, side: str, amount: float, price: float):
        """Update position tracking"""
        if symbol not in self.positions:
            self.positions[symbol] = {'long': 0, 'short': 0, 'avg_price': 0}
        
        if side == 'buy':
            old_amount = self.positions[symbol]['long']
            old_price = self.positions[symbol]['avg_price']
            
            # Calculate new average price
            if old_amount > 0:
                total_cost = (old_amount * old_price) + (amount * price)
                new_amount = old_amount + amount
                new_avg_price = total_cost / new_amount
            else:
                new_amount = amount
                new_avg_price = price
            
            self.positions[symbol]['long'] = new_amount
            self.positions[symbol]['avg_price'] = new_avg_price
            
        elif side == 'sell':
            # Reduce long position or increase short
            if self.positions[symbol]['long'] >= amount:
                self.positions[symbol]['long'] -= amount
            else:
                # Going short
                remaining = amount - self.positions[symbol]['long']
                self.positions[symbol]['long'] = 0
                self.positions[symbol]['short'] += remaining
    
    def get_portfolio_status(self) -> Dict[str, Any]:
        """Get current portfolio status"""
        total_value = self.current_balance
        
        # Calculate unrealized PnL from positions
        unrealized_pnl = 0
        for symbol, pos in self.positions.items():
            if pos['long'] > 0 or pos['short'] > 0:
                current_price_data = self.ccxt_manager.get_real_time_price(symbol)
                if current_price_data:
                    current_price = current_price_data['price']
                    
                    # Calculate PnL
                    if pos['long'] > 0:
                        pnl = (current_price - pos['avg_price']) * pos['long']
                        unrealized_pnl += pnl
                    
                    if pos['short'] > 0:
                        pnl = (pos['avg_price'] - current_price) * pos['short']
                        unrealized_pnl += pnl
        
        total_value += unrealized_pnl
        
        return {
            'initial_balance': self.initial_balance,
            'current_balance': self.current_balance,
            'unrealized_pnl': unrealized_pnl,
            'total_value': total_value,
            'return_pct': ((total_value - self.initial_balance) / self.initial_balance) * 100,
            'positions': self.positions,
            'total_trades': len(self.trade_history)
        }
    
    def start_live_trading(self, strategy_func, symbols: List[str], timeframe: str = '1m'):
        """Start live trading with a strategy function"""
        logger.info(f"🚀 Starting live trading for {symbols} on {timeframe} timeframe")
        self.is_running = True
        
        try:
            while self.is_running:
                for symbol in symbols:
                    # Get latest market data
                    df = self.ccxt_manager.get_real_time_ohlcv(symbol, timeframe, limit=100)
                    
                    if not df.empty:
                        # Run strategy
                        signals = strategy_func(df, symbol)
                        
                        # Execute signals
                        if signals:
                            for signal in signals:
                                self.execute_signal(signal)
                
                # Wait before next iteration
                time.sleep(60)  # Check every minute
                
        except KeyboardInterrupt:
            logger.info("🛑 Live trading stopped by user")
        except Exception as e:
            logger.error(f"❌ Error in live trading: {e}")
        finally:
            self.is_running = False
    
    def stop_live_trading(self):
        """Stop live trading"""
        self.is_running = False
        logger.info("🛑 Live trading stopped")

def create_sample_strategy():
    """Sample strategy function for live trading"""
    def simple_momentum_strategy(df: pd.DataFrame, symbol: str) -> List[TradeSignal]:
        """Simple momentum strategy"""
        signals = []
        
        if len(df) < 20:
            return signals
        
        # Calculate simple moving averages
        df['SMA_10'] = df['Close'].rolling(10).mean()
        df['SMA_20'] = df['Close'].rolling(20).mean()
        
        # Get latest values
        latest = df.iloc[-1]
        previous = df.iloc[-2]
        
        # Generate signals
        if (latest['SMA_10'] > latest['SMA_20'] and 
            previous['SMA_10'] <= previous['SMA_20']):
            # Golden cross - buy signal
            signals.append(TradeSignal(
                symbol=symbol,
                side='buy',
                amount=0.001,  # Small amount for testing
                price=None  # Market order
            ))
            
        elif (latest['SMA_10'] < latest['SMA_20'] and 
              previous['SMA_10'] >= previous['SMA_20']):
            # Death cross - sell signal
            signals.append(TradeSignal(
                symbol=symbol,
                side='sell',
                amount=0.001,  # Small amount for testing
                price=None  # Market order
            ))
        
        return signals
    
    return simple_momentum_strategy

# Example usage and testing functions
def test_ccxt_integration():
    """Test CCXT integration"""
    print("🧪 Testing CCXT Integration...")
    
    # Initialize manager (public mode - no API keys needed)
    manager = CCXTManager('binance', testnet=True)
    
    # Test real-time price
    price_data = manager.get_real_time_price('BTC/USDT')
    if price_data:
        print(f"📊 BTC/USDT Price: ${price_data['price']:.2f}")
        print(f"📈 24h Change: {price_data['change_24h']:.2f}%")
    
    # Test OHLCV data
    df = manager.get_real_time_ohlcv('BTC/USDT', '1h', 10)
    if not df.empty:
        print(f"📊 Latest OHLCV data:")
        print(df.tail(3))
    
    print("✅ CCXT Integration test completed")

if __name__ == "__main__":
    test_ccxt_integration()