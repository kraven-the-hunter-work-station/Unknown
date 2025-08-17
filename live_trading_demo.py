#!/usr/bin/env python3
"""
Live Trading Demo - Integration of CCXT with Backtesting Strategies
Demonstrates real-time data fetching and live trading capabilities
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
from ccxt_integration import CCXTManager, LiveTradingEngine, TradeSignal, create_sample_strategy
from unified_backtest import (
    BuyAndHoldStrategy, 
    SimpleEMAStrategy, 
    SimpleRSIStrategy, 
    SimplifiedBacktestEngine
)
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LiveStrategyAdapter:
    """Adapter to convert backtest strategies to live trading signals"""
    
    def __init__(self, strategy_class, **strategy_params):
        self.strategy_class = strategy_class
        self.strategy_params = strategy_params
        self.last_signal_time = None
        
    def generate_signals(self, df: pd.DataFrame, symbol: str) -> list:
        """Generate trading signals from backtest strategy"""
        signals = []
        
        try:
            # Ensure we have enough data
            if len(df) < 50:
                logger.warning(f"Insufficient data for {symbol}: {len(df)} candles")
                return signals
            
            # Create a mini backtest to get strategy signals
            # We'll use the last few candles to determine current position
            recent_df = df.tail(100).copy()  # Use last 100 candles for context
            
            # Run a quick backtest to see what the strategy would do
            try:
                engine = SimplifiedBacktestEngine(initial_cash=100000, commission=0.001)
                result = engine.run_single_strategy(
                    self.strategy_class,
                    recent_df,
                    self.strategy_class.__name__
                )
                
                # Check if there are recent trades that suggest a signal
                if hasattr(result, '_trades') and not result._trades.empty:
                    last_trade = result._trades.iloc[-1]
                    
                    # Check if this is a recent signal (within last few candles)
                    trade_time = pd.to_datetime(last_trade['EntryTime'])
                    latest_time = df.index[-1]
                    
                    # If trade is very recent, generate corresponding signal
                    if (latest_time - trade_time).total_seconds() < 3600:  # Within 1 hour
                        if self.last_signal_time != trade_time:
                            side = 'buy' if last_trade['Size'] > 0 else 'sell'
                            
                            signals.append(TradeSignal(
                                symbol=symbol,
                                side=side,
                                amount=abs(0.001),  # Small amount for demo
                                price=None,  # Market order
                                timestamp=datetime.now()
                            ))
                            
                            self.last_signal_time = trade_time
                            logger.info(f"🎯 Generated {side.upper()} signal for {symbol} from {self.strategy_class.__name__}")
                
            except Exception as e:
                logger.error(f"Error running strategy backtest: {e}")
                
        except Exception as e:
            logger.error(f"Error generating signals: {e}")
            
        return signals

class LiveTradingDemo:
    """Demo class for live trading with multiple strategies"""
    
    def __init__(self):
        self.ccxt_manager = CCXTManager('binance', testnet=True)
        self.trading_engine = LiveTradingEngine(self.ccxt_manager, initial_balance=10000)
        self.strategies = {}
        self.is_running = False
        
    def add_strategy(self, name: str, strategy_class, **params):
        """Add a strategy to the live trading system"""
        self.strategies[name] = LiveStrategyAdapter(strategy_class, **params)
        logger.info(f"📈 Added strategy: {name}")
        
    def run_single_iteration(self, symbols: list, timeframe: str = '1h'):
        """Run a single iteration of live trading"""
        logger.info(f"🔄 Running live trading iteration for {symbols}")
        
        all_signals = []
        
        for symbol in symbols:
            try:
                # Get real-time data
                df = self.ccxt_manager.get_real_time_ohlcv(symbol, timeframe, limit=200)
                
                if df.empty:
                    logger.warning(f"No data received for {symbol}")
                    continue
                
                # Get current price
                price_data = self.ccxt_manager.get_real_time_price(symbol)
                if price_data:
                    logger.info(f"💰 {symbol}: ${price_data['price']:.2f} ({price_data['change_24h']:+.2f}%)")
                
                # Run all strategies
                for strategy_name, strategy in self.strategies.items():
                    signals = strategy.generate_signals(df, symbol)
                    
                    for signal in signals:
                        signal.strategy = strategy_name
                        all_signals.append(signal)
                        
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")
        
        # Execute signals
        for signal in all_signals:
            logger.info(f"🎯 Executing signal from {signal.strategy}: {signal.side.upper()} {signal.amount} {signal.symbol}")
            # In demo mode, we just log the signals instead of executing real trades
            # self.trading_engine.execute_signal(signal)
            
        # Show portfolio status
        status = self.trading_engine.get_portfolio_status()
        logger.info(f"💼 Portfolio: ${status['total_value']:.2f} ({status['return_pct']:+.2f}%) | Trades: {status['total_trades']}")
        
        return len(all_signals)
    
    def run_demo(self, symbols: list, iterations: int = 5, delay: int = 30):
        """Run live trading demo"""
        logger.info(f"🚀 Starting Live Trading Demo")
        logger.info(f"📊 Symbols: {symbols}")
        logger.info(f"🔄 Iterations: {iterations}")
        logger.info(f"⏱️ Delay: {delay} seconds")
        logger.info(f"📈 Strategies: {list(self.strategies.keys())}")
        
        self.is_running = True
        
        try:
            for i in range(iterations):
                if not self.is_running:
                    break
                    
                logger.info(f"\n{'='*60}")
                logger.info(f"🔄 ITERATION {i+1}/{iterations}")
                logger.info(f"{'='*60}")
                
                signals_generated = self.run_single_iteration(symbols)
                
                logger.info(f"✅ Iteration {i+1} completed. Signals generated: {signals_generated}")
                
                if i < iterations - 1:  # Don't wait after last iteration
                    logger.info(f"⏳ Waiting {delay} seconds before next iteration...")
                    time.sleep(delay)
                    
        except KeyboardInterrupt:
            logger.info("🛑 Demo stopped by user")
        except Exception as e:
            logger.error(f"❌ Error in demo: {e}")
        finally:
            self.is_running = False
            logger.info("🏁 Live Trading Demo completed")
    
    def stop_demo(self):
        """Stop the demo"""
        self.is_running = False
        logger.info("🛑 Stopping demo...")

def run_comprehensive_demo():
    """Run a comprehensive live trading demo"""
    print("\n" + "="*80)
    print("🚀 COMPREHENSIVE LIVE TRADING DEMO")
    print("="*80)
    
    # Initialize demo
    demo = LiveTradingDemo()
    
    # Add multiple strategies
    demo.add_strategy("BuyAndHold", BuyAndHoldStrategy)
    demo.add_strategy("EMA_Crossover", SimpleEMAStrategy, ema_short=12, ema_long=26)
    demo.add_strategy("RSI", SimpleRSIStrategy, rsi_period=14, rsi_oversold=30, rsi_overbought=70)
    
    # Define symbols to trade
    symbols = ['BTC/USDT', 'ETH/USDT']
    
    # Run demo
    demo.run_demo(symbols, iterations=3, delay=10)  # 3 iterations, 10 second delay
    
    print("\n" + "="*80)
    print("✅ DEMO COMPLETED")
    print("="*80)

def test_real_time_data():
    """Test real-time data fetching"""
    print("\n" + "="*60)
    print("📊 REAL-TIME DATA TEST")
    print("="*60)
    
    manager = CCXTManager('binance', testnet=True)
    
    symbols = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT']
    
    for symbol in symbols:
        print(f"\n📈 {symbol}:")
        
        # Get price
        price_data = manager.get_real_time_price(symbol)
        if price_data:
            print(f"  💰 Price: ${price_data['price']:.2f}")
            print(f"  📊 24h Change: {price_data['change_24h']:+.2f}%")
            print(f"  📈 Volume: {price_data['volume']:.2f}")
        
        # Get OHLCV
        df = manager.get_real_time_ohlcv(symbol, '1h', 5)
        if not df.empty:
            print(f"  📊 Latest OHLCV:")
            print(f"    Open: ${df['Open'].iloc[-1]:.2f}")
            print(f"    High: ${df['High'].iloc[-1]:.2f}")
            print(f"    Low: ${df['Low'].iloc[-1]:.2f}")
            print(f"    Close: ${df['Close'].iloc[-1]:.2f}")
            print(f"    Volume: {df['Volume'].iloc[-1]:.2f}")
    
    print("\n✅ Real-time data test completed")

def main():
    """Main function with menu"""
    print("\n" + "="*80)
    print("🎯 LIVE TRADING SYSTEM DEMO")
    print("="*80)
    print("1. Test Real-time Data Fetching")
    print("2. Run Comprehensive Live Trading Demo")
    print("3. Test CCXT Integration Only")
    print("4. Exit")
    print("="*80)
    
    while True:
        try:
            choice = input("\nSelect option (1-4): ").strip()
            
            if choice == '1':
                test_real_time_data()
            elif choice == '2':
                run_comprehensive_demo()
            elif choice == '3':
                from ccxt_integration import test_ccxt_integration
                test_ccxt_integration()
            elif choice == '4':
                print("👋 Goodbye!")
                break
            else:
                print("❌ Invalid option. Please select 1-4.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Run a quick demo by default
    test_real_time_data()
    print("\n" + "="*60)
    print("🎯 For full interactive demo, run: python live_trading_demo.py")
    print("="*60)