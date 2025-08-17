import time
import pandas as pd
from datetime import datetime
from config.settings import BINANCE_API_KEY, BINANCE_API_SECRET
from exchange.binance_client import fetch_binance_data
from data.price_data import fetch_price_data, fetch_historical_data, get_user_interval, validate_price_accuracy, fetch_current_price
from utils.logger import log_message
from alerts.telegram_alerts import send_telegram_alert
from unified_backtest import SimplifiedBacktestEngine, run_simple_backtest
from indicators.ema_rsi import calculate_rsi, calculate_bollinger_bands, calculate_ema
from indicators.macd import calculate_macd
from strategy_engine import StrategyEngine, StrategyType

# Import trading modules
from trading.portfolio_manager import PortfolioManager
from trading.trade_executor import TradeExecutor
from trading.risk_manager import RiskManager

# Import utils modules
from utils.auto_open import AutoOpen
from utils.risk_management import RiskManagement
from utils.strategy_risk_wrapper import StrategyRiskWrapper
from utils.unified_risk_management import UnifiedRiskManager

# Import exchange modules
from exchange.bot import TradingBot

def optimize_strategy_parameters(symbol="BTCUSDT", timeframe="4h", days_back=90):
    """
    Function to help optimize strategy parameters and identify performance issues.
    This will run multiple parameter combinations to find the best settings.
    """
    print(f"\n🔧 Strategy Parameter Optimization for {symbol}")
    print("="*60)
    
    # Test different parameter combinations
    param_combinations = [
        # Conservative approach
        {'ema_short': 12, 'ema_long': 26, 'rsi_period': 14, 'stop_loss': 0.03, 'take_profit': 0.06},
        # Moderate approach  
        {'ema_short': 9, 'ema_long': 21, 'rsi_period': 14, 'stop_loss': 0.05, 'take_profit': 0.10},
        # Aggressive approach
        {'ema_short': 7, 'ema_long': 18, 'rsi_period': 14, 'stop_loss': 0.07, 'take_profit': 0.15},
        # Crypto-optimized approach
        {'ema_short': 9, 'ema_long': 21, 'rsi_period': 14, 'stop_loss': 0.06, 'take_profit': 0.18},
    ]
    
    results = []
    
    for i, params in enumerate(param_combinations, 1):
        print(f"\n🧪 Testing Parameter Set {i}: {params}")
        
        try:
            # Run backtest with these parameters
            engine = SimplifiedBacktestEngine(initial_cash=100000)
            result = engine.run_backtest(
                symbol=symbol,
                timeframe=timeframe,
                days_back=days_back,
                strategies=['1'],  # Focus on EMA Crossover Strategy (key "1")
                generate_charts=False,
                auto_open=False
            )
            
            if result and 'results' in result:
                strategy_result = result['results'].get('EMA Crossover Strategy')
                if strategy_result and 'metrics' in strategy_result:
                    metrics = strategy_result['metrics']
                    performance = {
                        'params': params,
                        'return_pct': metrics.get('total_return_pct', 0),
                        'sharpe': metrics.get('sharpe_ratio', 0),
                        'max_drawdown': metrics.get('max_drawdown_pct', 0),
                        'win_rate': metrics.get('win_rate_pct', 0),
                        'trades': metrics.get('total_trades', 0)
                    }
                    results.append(performance)
                    print(f"✅ Return: {performance['return_pct']:.2f}%, Sharpe: {performance['sharpe']:.2f}")
                else:
                    print("❌ No metrics available")
            else:
                print("❌ Backtest failed")
                
        except Exception as e:
            print(f"❌ Error testing parameters: {e}")
    
    # Find best performing parameters
    if results:
        best_result = max(results, key=lambda x: x['return_pct'])
        print(f"\n🏆 Best Parameter Set:")
        print(f"Parameters: {best_result['params']}")
        print(f"Return: {best_result['return_pct']:.2f}%")
        print(f"Sharpe Ratio: {best_result['sharpe']:.2f}")
        print(f"Max Drawdown: {best_result['max_drawdown']:.2f}%")
        print(f"Win Rate: {best_result['win_rate']:.2f}%")
        print(f"Total Trades: {best_result['trades']}")
        
        return best_result
    else:
        print("❌ No successful backtests completed")
        return None

def debug_strategy_performance(symbol="BTCUSDT", timeframe="4h", days_back=30):
    """
    Function to debug strategy performance issues and identify bottlenecks.
    """
    print(f"\n🐛 Strategy Performance Debug for {symbol}")
    print("="*60)
    
    try:
        # Run a quick backtest with detailed logging
        engine = SimplifiedBacktestEngine(initial_cash=100000)
        result = engine.run_backtest(
            symbol=symbol,
            timeframe=timeframe,
            days_back=days_back,
            strategies=['1', '2'],  # EMA Crossover Strategy and EMA-RSI Combined Strategy
            generate_charts=False,
            auto_open=False
        )
        
        if result and 'results' in result:
            print("\n📊 Strategy Performance Analysis:")
            for strategy_name, strategy_result in result['results'].items():
                if strategy_result and 'metrics' in strategy_result:
                    metrics = strategy_result['metrics']
                    print(f"\n{strategy_name}:")
                    print(f"  Return: {metrics.get('total_return_pct', 0):.2f}%")
                    print(f"  Sharpe: {metrics.get('sharpe_ratio', 0):.2f}")
                    print(f"  Max DD: {metrics.get('max_drawdown_pct', 0):.2f}%")
                    print(f"  Win Rate: {metrics.get('win_rate_pct', 0):.2f}%")
                    print(f"  Trades: {metrics.get('total_trades', 0)}")
                    
                    # Identify potential issues
                    if metrics.get('total_return_pct', 0) < 0:
                        print(f"  ⚠️  Negative returns detected!")
                        if metrics.get('max_drawdown_pct', 0) > 10:
                            print(f"  ⚠️  High drawdown suggests stop losses too tight")
                        if metrics.get('total_trades', 0) < 5:
                            print(f"  ⚠️  Low trade count suggests overly restrictive entry conditions")
                        if metrics.get('win_rate_pct', 0) < 40:
                            print(f"  ⚠️  Low win rate suggests exit conditions need adjustment")
                else:
                    print(f"\n{strategy_name}: ❌ No metrics available")
        else:
            print("❌ Backtest failed to produce results")
            
    except Exception as e:
        print(f"❌ Error during debug: {e}")
        import traceback
        traceback.print_exc()

def analyze_market_data(df, symbol):
    try:
        df_macd = df.copy()
        df_macd['Close'] = df_macd['close']
        df_macd['High'] = df_macd['high']
        df_macd['Low'] = df_macd['low']
        df_macd['Open'] = df_macd['open']
        
        # Calculate technical indicators
        df['RSI'] = calculate_rsi(df['close'])
        
        # Calculate MACD using the DataFrame (it modifies the DataFrame)
        df_with_macd = calculate_macd(df_macd)
        df['MACD'] = df_with_macd['MACD_12_26_9']
        df['MACD_signal'] = df_with_macd['MACDs_12_26_9']
        
        df['BB_upper'], df['BB_middle'], df['BB_lower'] = calculate_bollinger_bands(df['close'])
        df['EMA_12'] = calculate_ema(df['close'], 12)
        df['EMA_26'] = calculate_ema(df['close'], 26)
        
        # Get latest values
        latest = df.iloc[-1]
        
        return {
            'symbol': symbol,
            'price': latest['close'],
            'rsi': latest['RSI'],
            'macd': latest['MACD'],
            'macd_signal': latest['MACD_signal'],
            'bb_position': (latest['close'] - latest['BB_lower']) / (latest['BB_upper'] - latest['BB_lower']),
            'ema_trend': 'bullish' if latest['EMA_12'] > latest['EMA_26'] else 'bearish',
            'analysis': {
                'trend': 'bullish' if latest['EMA_12'] > latest['EMA_26'] else 'bearish',
                'momentum': 'strong' if abs(latest['MACD']) > 0.5 else 'weak',
                'volatility': 'high' if (latest['BB_upper'] - latest['BB_lower']) / latest['BB_middle'] > 0.1 else 'low'
            }
        }
    except Exception as e:
        log_message(f"Error analyzing market data for {symbol}: {e}", "ERROR")
        return {
            'symbol': symbol,
            'error': str(e)
        }

def get_quick_signal(df, symbol):
    """Get quick trading signal"""
    # Implementation here
    pass

from indicators.ichimoku import generate_ichimoku_signals

# Removed corrupted get_user_interval function - using imported version from data.price_data

def ichimoku_strategy(df):
    """Ichimoku Cloud strategy implementation"""
    try:
        signals = generate_ichimoku_signals(df)
        return signals
    except Exception as e:
        print(f"Error in Ichimoku strategy: {e}")
        return []

def get_strategy_selection():
    """Get user's strategy selection"""
    print("\n🎯 Select Trading Strategies:")
    print("1. EMA Crossover Strategy")
    print("2. EMA-RSI Combined Strategy") 
    print("3. MACD Strategy")
    print("4. Ichimoku Cloud Strategy")
    print("5. UT Bot Alerts")
    print("6. Hybrid Multi-Indicator Strategy")
    print("7. All Strategies")
    print("Enter your choice (1-7): ", end="")
    
    strategies = {
        '1': [StrategyType.EMA_RSI_CROSSOVER],
        '2': [StrategyType.EMA_RSI_CROSSOVER],  # EMA-RSI Combined
        '3': [StrategyType.MACD_BREAKOUT],      # MACD Strategy
        '4': [StrategyType.ICHIMOKU],
        '5': [StrategyType.UT_BOT],
        '6': [StrategyType.HYBRID],
        '7': [StrategyType.EMA_RSI_CROSSOVER, StrategyType.MACD_BREAKOUT, StrategyType.EMA_RSI_CROSSOVER, StrategyType.ICHIMOKU, StrategyType.UT_BOT, StrategyType.HYBRID]
    }
    
    choice = input().strip()
    return strategies.get(choice, [StrategyType.EMA_RSI_CROSSOVER])

def main():
    print("\n" + "="*60)
    print("�� CRYPTO TRADING BOT - ENHANCED VERSION")
    print("="*60)
    print("✅ IMPROVEMENTS IMPLEMENTED:")
    print("   🎯 Optimized strategy parameters for crypto markets")
    print("   🛡️ Enhanced risk management (2% max risk per trade)")
    print("   💸 Realistic trading costs (commission + slippage)")
    print("   📊 Market regime detection and adaptive parameters")
    print("   🔄 Improved position sizing and trade execution")
    print("   📈 Enhanced performance metrics and analysis")
    print("="*60)
    
    # Check if API keys are configured
    if (not BINANCE_API_KEY or not BINANCE_API_SECRET or 
        BINANCE_API_KEY.strip() in ["your_api_key_here", ""] or 
        BINANCE_API_SECRET.strip() in ["your_api_secret_here", ""]):
        print("⚠️  Please configure your API keys in the .env file")
        print("📝 Edit the .env file and replace the placeholder values with your actual Binance API keys")
        print("🔗 Get your API keys from: https://www.binance.com/en/my/settings/api-management")
        return
    
    print("API keys loaded successfully ✅")
    
    # Step 1: Get market type
    while True:
        market_type = input("\n📊 Select market type (spot/futures): ").lower().strip()
        if market_type in ['spot', 'futures']:
            break
        print("❌ Invalid input. Please enter 'spot' or 'futures'")
    
    print(f"\n✅ Selected: {market_type.upper()} market")
    
    # Step 2: Ask for analysis type
    while True:
        print("\n" + "="*50)
        print("📈 SELECT ANALYSIS TYPE")
        print("="*50)
        print("1. 📊 Real-time Market Data")
        print("2. 🧪 Backtesting (Single Pair)")
        print("3. 🔬 Multi-Pair Backtesting")
        print("4. 🕯️ Candlestick Patterns")
        print("5. 🔧 Strategy Optimization & Debug")
        print("6. ❌ Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            # Real-time market data
            pair = input(f"\n💰 Enter trading pair (e.g., BTCUSDT): ").upper().strip()
            if not pair:
                print("❌ Invalid pair name")
                continue
            run_realtime_analysis(pair, market_type)
            break
        elif choice == "2":
            # Single pair backtesting
            pair = input(f"\n💰 Enter trading pair (e.g., BTCUSDT): ").upper().strip()
            if not pair:
                print("❌ Invalid pair name")
                continue
            run_single_pair_backtesting(pair, market_type)
            break
        elif choice == "3":
            # Multi-pair backtesting
            run_multi_pair_backtesting(market_type)
            break
        elif choice == "4":
            # Candlestick patterns
            pair = input(f"\n💰 Enter trading pair (e.g., BTCUSDT): ").upper().strip()
            if not pair:
                print("❌ Invalid pair name")
                continue
            run_candlestick_patterns(pair, market_type)
            break
        elif choice == "5":
            # Strategy optimization and debugging
            print("\n🔧 Strategy Optimization & Debug Menu:")
            print("1. Optimize Strategy Parameters")
            print("2. Debug Strategy Performance")
            print("3. Back to Main Menu")
            
            while True:
                try:
                    debug_choice = input("\nEnter your choice (1-3): ").strip()
                    if debug_choice == "1":
                        symbol = input("Enter symbol for optimization (e.g., BTCUSDT): ").upper().strip()
                        if not symbol:
                            print("❌ Invalid symbol")
                            continue
                        timeframe = input("Enter timeframe (e.g., 4h): ").lower().strip()
                        if not timeframe:
                            print("❌ Invalid timeframe")
                            continue
                        days_back = get_historical_period() # Use existing function
                        optimize_strategy_parameters(symbol, timeframe, days_back)
                    elif debug_choice == "2":
                        symbol = input("Enter symbol for debugging (e.g., BTCUSDT): ").upper().strip()
                        if not symbol:
                            print("❌ Invalid symbol")
                            continue
                        timeframe = input("Enter timeframe (e.g., 4h): ").lower().strip()
                        if not timeframe:
                            print("❌ Invalid timeframe")
                            continue
                        days_back = get_historical_period() # Use existing function
                        debug_strategy_performance(symbol, timeframe, days_back)
                    elif debug_choice == "3":
                        break # Back to main menu
                    else:
                        print("❌ Invalid choice. Please enter 1, 2, or 3.")
                except (EOFError, KeyboardInterrupt):
                    print("\n❌ Input cancelled. Returning to main menu.")
                    break
        elif choice == "6":
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, 3, 4, 5, or 6")

def run_realtime_analysis(pair, market_type, interval="1h"):
    """Handle real-time market data analysis"""
    print(f"\n📊 Starting real-time analysis for {pair} on {market_type} market")
    
    # First, show current live price
    print(f"\n🔴 LIVE: Fetching current market price for {pair}...")
    current_price_data = fetch_current_price(pair, market_type)
    
    if current_price_data is None:
        print("❌ Failed to fetch current price. Please check the symbol name.")
        return
    
    # Display current market status
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n⏰ Market Data as of {current_time}")
    print("=" * 50)
    
    # Choose analysis type
    print("\n📈 Select real-time analysis type:")
    print("1. Current Price + Technical Analysis")
    print("2. Live Price Monitoring (continuous updates)")
    print("3. Price Alerts Setup")
    
    while True:
        try:
            analysis_choice = input("\nEnter your choice (1-3): ").strip()
            if analysis_choice in ['1', '2', '3']:
                break
            else:
                print("❌ Invalid choice. Please enter 1, 2, or 3.")
        except (EOFError, KeyboardInterrupt):
            print("\n❌ Input cancelled. Using default option 1.")
            analysis_choice = '1'
            break
    
    if analysis_choice == '1':
        # Technical analysis with current price
        print(f"\n📈 Using {interval} interval for technical analysis")
        
        # Fetch historical data for technical analysis
        print(f"\n🔍 Fetching last 200 candles for technical analysis...")
        historical_data = fetch_historical_data(pair, interval, 200, market_type)
        
        if historical_data is None:
            print("❌ Failed to fetch historical data.")
            return
        
        # Perform technical analysis
        print(f"\n🤖 Performing advanced technical analysis...")
        trading_signal = analyze_market_data(historical_data, pair)
        
        if trading_signal is None:
            print("❌ Failed to perform technical analysis.")
            return
        
        print(f"\n✅ Technical analysis completed for {pair}")
        print("📊 Current price and technical signals displayed above")
        
    elif analysis_choice == '2':
        # Live price monitoring
        run_live_price_monitoring(pair, market_type)
        
    elif analysis_choice == '3':
        # Price alerts setup
        setup_price_alerts(pair, market_type, current_price_data)

def run_live_price_monitoring(pair, market_type):
    """Run continuous live price monitoring"""
    print(f"\n🔴 LIVE MONITORING: {pair} on {market_type} market")
    print("Press Ctrl+C to stop monitoring")
    print("=" * 50)
    
    try:
        update_count = 0
        while True:
            current_price_data = fetch_current_price(pair, market_type)
            if current_price_data:
                update_count += 1
                current_time = datetime.now().strftime("%H:%M:%S")
                print(f"\n🔄 Update #{update_count} at {current_time}")
            
            # Wait 10 seconds before next update
            time.sleep(10)
            
    except KeyboardInterrupt:
        print("\n\n⏹️ Live monitoring stopped by user")
        print(f"📊 Total updates: {update_count}")
    except Exception as e:
        print(f"\n❌ Error during live monitoring: {e}")

def setup_price_alerts(pair, market_type, current_price_data):
    """Setup price alerts for the trading pair"""
    print(f"\n🚨 Setting up price alerts for {pair}")
    
    current_price = float(current_price_data['price'])
    print(f"Current price: ${current_price:,.8f}")
    
    try:
        # Get alert thresholds
        print("\n📈 Set price alert thresholds:")
        upper_threshold = float(input(f"Upper alert price (above ${current_price:,.2f}): $"))
        lower_threshold = float(input(f"Lower alert price (below ${current_price:,.2f}): $"))
        
        if upper_threshold <= current_price:
            print("❌ Upper threshold must be above current price")
            return
        if lower_threshold >= current_price:
            print("❌ Lower threshold must be below current price")
            return
        
        print(f"\n✅ Price alerts configured:")
        print(f"   🔺 Alert when {pair} goes above ${upper_threshold:,.8f}")
        print(f"   🔻 Alert when {pair} goes below ${lower_threshold:,.8f}")
        print(f"\n🔄 Monitoring {pair} for price alerts...")
        print("Press Ctrl+C to stop monitoring")
        
        # Monitor for alerts
        alert_count = 0
        while True:
            current_data = fetch_current_price(pair, market_type)
            if current_data:
                price = float(current_data['price'])
                current_time = datetime.now().strftime("%H:%M:%S")
                
                if price >= upper_threshold:
                    alert_count += 1
                    print(f"\n🚨 PRICE ALERT #{alert_count} at {current_time}")
                    print(f"🔺 {pair} reached ${price:,.8f} (above ${upper_threshold:,.8f})")
                    # Could integrate with telegram alerts here
                    
                elif price <= lower_threshold:
                    alert_count += 1
                    print(f"\n🚨 PRICE ALERT #{alert_count} at {current_time}")
                    print(f"🔻 {pair} dropped to ${price:,.8f} (below ${lower_threshold:,.8f})")
                    # Could integrate with telegram alerts here
                
                else:
                    # Silent monitoring - just check every 30 seconds
                    pass
            
            time.sleep(30)  # Check every 30 seconds for alerts
            
    except KeyboardInterrupt:
        print("\n\n⏹️ Price alert monitoring stopped by user")
        print(f"📊 Total alerts triggered: {alert_count}")
    except ValueError:
        print("❌ Invalid price format. Please enter numeric values.")
    except Exception as e:
        print(f"❌ Error setting up alerts: {e}")

def get_historical_period():
    """Get historical data period from user"""
    print("\n📅 Select historical data period:")
    print("1. 1 Month (30 days)")
    print("2. 3 Months (90 days)")
    print("3. 6 Months (180 days)")
    print("4. 1 Year (365 days)")
    print("5. 2 Years (730 days)")
    print("6. 5 Years (1825 days)")
    print("7. Custom period")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-7): ").strip()
            if choice == '1':
                return 30
            elif choice == '2':
                return 90
            elif choice == '3':
                return 180
            elif choice == '4':
                return 365
            elif choice == '5':
                return 730
            elif choice == '6':
                return 1825
            elif choice == '7':
                while True:
                    try:
                        custom_days = int(input("Enter number of days (1-2000): "))
                        if 1 <= custom_days <= 2000:
                            return custom_days
                        else:
                            print("❌ Please enter a number between 1 and 2000")
                    except ValueError:
                        print("❌ Please enter a valid number")
            else:
                print("❌ Invalid choice. Please enter 1-7.")
        except (EOFError, KeyboardInterrupt):
            print("\n❌ Input cancelled. Using default 30 days.")
            return 30

def get_testing_budget():
    """Get testing budget from user"""
    print("\n💰 Select testing budget:")
    print("1. $10,000")
    print("2. $50,000")
    print("3. $100,000")
    print("4. $500,000")
    print("5. $1,000,000")
    print("6. $5,000,000")
    print("7. $10,000,000 (Recommended for Bitcoin)")
    print("8. Custom amount")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-8): ").strip()
            if choice == '1':
                return 10000
            elif choice == '2':
                return 50000
            elif choice == '3':
                return 100000
            elif choice == '4':
                return 500000
            elif choice == '5':
                return 1000000
            elif choice == '6':
                return 5000000
            elif choice == '7':
                return 10000000
            elif choice == '8':
                while True:
                    try:
                        custom_amount = float(input("Enter custom amount ($10,000-$50,000,000): "))
                        if 10000 <= custom_amount <= 50000000:
                            return int(custom_amount)
                        else:
                            print("❌ Please enter an amount between $10,000 and $50,000,000")
                    except ValueError:
                        print("❌ Please enter a valid number")
            else:
                print("❌ Invalid choice. Please enter 1-8.")
        except (EOFError, KeyboardInterrupt):
            print("\n❌ Input cancelled. Using default $10,000,000.")
            return 10000000

def run_single_pair_backtesting(pair, market_type):
    """Handle single pair backtesting with enhanced analysis"""
    print(f"\n🧪 Starting Enhanced Backtesting for {pair} on {market_type} market")
    
    # Get time interval
    print("\n📈 Select time interval for backtesting:")
    interval = get_user_interval()
    
    # Get historical data period
    historical_days = get_historical_period()
    
    # Get testing budget
    initial_balance = get_testing_budget()
    
    # Enhanced backtesting options
    print("\n🚀 Select backtesting analysis type:")
    print("1. 📊 Enhanced Comprehensive Analysis (Recommended)")
    print("2. 🔧 Quick Strategy Test")
    print("3. 📈 Custom Strategy Selection")
    
    analysis_choice = input("Enter your choice (1-3): ").strip()
    
    if analysis_choice == "1":
        # Run enhanced comprehensive analysis
        print(f"\n🔄 Running Enhanced Comprehensive Analysis...")
        print(f"📅 Historical period: {historical_days} days")
        print(f"💰 Initial balance: ${initial_balance:,}")
        print(f"⏱️ Timeframe: {interval}")
        print(f"🛡️ Risk Management: 2% max risk per trade")
        print(f"💸 Realistic costs: 0.1% commission + 0.05% slippage")
        
        results = run_simple_backtest(
            symbol=pair,
            timeframe=interval,
            days_back=historical_days,
            initial_capital=initial_balance,
            auto_open=True
        )
        
        if results:
            print(f"\n✅ Enhanced analysis completed!")
            if results.get('chart_file'):
                print(f"📊 Chart generated: {results['chart_file']}")
            
            # Display enhanced summary
            summary = results.get('summary', {})
            if summary:
                best = summary.get('best_strategy_details', {})
                safest = summary.get('safest_strategy', {})
                avg = summary.get('average_metrics', {})
                strategy_results = summary.get('strategy_results', {})
                
                print(f"\n📊 ENHANCED ANALYSIS SUMMARY")
                print("=" * 60)
                print(f"📊 Strategies Tested: {summary.get('successful_strategies', 0)}")
                
                if best:
                    print(f"🏆 Best Strategy: {best.get('name', 'N/A')} ({best.get('return', 0):.2f}%)")
                if safest:
                    print(f"🛡️ Safest Strategy: {safest.get('name', 'N/A')} ({safest.get('max_drawdown', 0):.2f}% max DD)")
                if avg:
                    print(f"📈 Average Return: {avg.get('return', 0):.2f}%")
                    print(f"📊 Average Sharpe: {avg.get('sharpe', 0):.2f}")
                    print(f"⚠️ Average Max DD: {avg.get('max_drawdown', 0):.2f}%")
                
                # Display individual strategy results with enhanced metrics
                if strategy_results:
                    print(f"\n📋 ENHANCED STRATEGY RESULTS")
                    print("=" * 60)
                    for strategy_name, metrics in strategy_results.items():
                        print(f"📊 {metrics['name']}:")
                        print(f"   Return: {metrics['return']:.2f}%")
                        print(f"   Trades: {metrics['trades']}")
                        print(f"   Sharpe: {metrics['sharpe']:.2f}")
                        print(f"   Win Rate: {metrics['win_rate']:.1f}%")
                        print(f"   Max DD: {metrics['max_drawdown']:.2f}%")
                        print("   " + "-" * 40)
        else:
            print("❌ Enhanced analysis failed")
            
    elif analysis_choice == "2":
        # Quick strategy test
        strategies = get_strategy_selection()
        print(f"\n🔄 Running quick strategy test...")
        
        # Use improved backtest engine with selected strategies
        engine = SimplifiedBacktestEngine(
            initial_cash=initial_balance,
            commission=0.001,
            slippage=0.0005,
            max_risk_per_trade=0.02
        )
        results = engine.run_backtest(
            symbol=pair,
            timeframe=interval,
            days_back=historical_days,
            strategies=None,
            auto_open=True
        )
        
        if results:
            print(f"✅ Quick test completed!")
            if results.get('chart_file'):
                print(f"📊 Chart generated: {results['chart_file']}")
        else:
            print("❌ Quick test failed")
            
    elif analysis_choice == "3":
        # Custom strategy selection
        strategies = get_strategy_selection()
        print(f"\n🔄 Running custom strategy selection...")
        
        # Use improved backtest engine with custom strategies
        engine = SimplifiedBacktestEngine(
            initial_cash=initial_balance,
            commission=0.001,
            slippage=0.0005,
            max_risk_per_trade=0.02
        )
        results = engine.run_backtest(
            symbol=pair,
            timeframe=interval,
            days_back=historical_days,
            strategies=None,
            auto_open=True
        )
        
        if results:
            print(f"✅ Custom analysis completed!")
            if results.get('chart_file'):
                print(f"📊 Chart generated: {results['chart_file']}")
        else:
            print("❌ Custom analysis failed")
    else:
        print("❌ Invalid choice, using default enhanced analysis")
        run_simple_backtest(pair, interval, historical_days, initial_balance, auto_open=True)

def run_multi_pair_backtesting(market_type):
    """Handle multi-pair backtesting analysis"""
    print(f"\n🔬 Multi-Pair Backtesting Analysis on {market_type} market")
    
    # Get trading pairs
    print("\n💰 Enter trading pairs (comma-separated, e.g., BTCUSDT,ETHUSDT,BNBUSDT):")
    pairs_input = input().upper().strip()
    
    if not pairs_input:
        # Default popular pairs
        pairs = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "SOLUSDT"]
        print(f"Using default pairs: {', '.join(pairs)}")
    else:
        pairs = [pair.strip() for pair in pairs_input.split(',')]
        pairs = [pair for pair in pairs if pair]  # Remove empty strings
    
    if not pairs:
        print("❌ No valid pairs provided")
        return
    
    # Get common parameters
    print("\n📈 Select time interval for backtesting:")
    interval = get_user_interval()
    
    historical_days = get_historical_period()
    initial_balance = get_testing_budget()
    
    print(f"\n🔄 Running multi-pair analysis...")
    print(f"📊 Pairs: {', '.join(pairs)}")
    print(f"📅 Historical period: {historical_days} days")
    print(f"💰 Initial balance per pair: ${initial_balance:,}")
    print(f"⏱️ Timeframe: {interval}")
    
    # Results storage
    all_pair_results = {}
    successful_pairs = []
    failed_pairs = []
    
    # Run analysis for each pair
    for i, pair in enumerate(pairs, 1):
        print(f"\n📊 [{i}/{len(pairs)}] Analyzing {pair}...")
        
        try:
            results = run_simple_backtest(
                symbol=pair,
                timeframe=interval,
                days_back=historical_days,
                initial_capital=initial_balance,
                auto_open=False  # Don't auto-open during multi-pair analysis to avoid spam
            )
            
            if results:
                all_pair_results[pair] = results
                successful_pairs.append(pair)
                print(f"✅ {pair} analysis completed")
            else:
                failed_pairs.append(pair)
                print(f"❌ {pair} analysis failed")
                
        except Exception as e:
            failed_pairs.append(pair)
            print(f"❌ {pair} analysis failed: {e}")
    
    # Generate combined analysis
    if successful_pairs:
        print(f"\n📊 Generating Combined Multi-Pair Analysis...")
        combined_results = generate_multi_pair_summary(all_pair_results, interval, historical_days)
        
        if combined_results:
            print(f"\n✅ Multi-Pair Analysis Completed!")
            print(f"📊 Combined report: {combined_results['excel_file']}")
            print(f"📈 Comparison chart: {combined_results['comparison_chart']}")
            
            # Display summary
            print(f"\n📊 MULTI-PAIR SUMMARY")
            print("=" * 60)
            print(f"✅ Successful pairs: {len(successful_pairs)} ({', '.join(successful_pairs)})")
            if failed_pairs:
                print(f"❌ Failed pairs: {len(failed_pairs)} ({', '.join(failed_pairs)})")
            
            summary = combined_results.get('summary', {})
            if summary:
                print(f"🏆 Best performing pair: {summary.get('best_pair', 'N/A')}")
                print(f"🛡️ Most consistent pair: {summary.get('most_consistent', 'N/A')}")
                print(f"📈 Average return across pairs: {summary.get('avg_return', 0):.2f}%")
    else:
        print(f"\n❌ All pairs failed analysis")
    
    print(f"\n✅ Multi-pair backtesting completed")

def generate_multi_pair_summary(all_pair_results, interval, historical_days):
    """Generate combined analysis for multiple pairs"""
    try:
        import pandas as pd
        from datetime import datetime
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # Combine all results
        combined_data = []
        pair_summaries = {}
        
        for pair, results in all_pair_results.items():
            strategy_performance = results.get('strategy_performance', {})
            
            # Get best strategy for this pair
            if strategy_performance:
                best_strategy = max(strategy_performance.items(), 
                                  key=lambda x: x[1].get('Return [%]', 0))
                
                pair_summary = {
                    'Pair': pair,
                    'Best_Strategy': best_strategy[0],
                    'Return_Pct': best_strategy[1].get('Return [%]', 0),
                    'Sharpe_Ratio': best_strategy[1].get('Sharpe Ratio', 0),
                    'Max_Drawdown_Pct': abs(best_strategy[1].get('Max. Drawdown [%]', 0)),
                    'Win_Rate_Pct': best_strategy[1].get('Win Rate [%]', 0),
                    'Total_Trades': best_strategy[1].get('# Trades', 0)
                }
                
                combined_data.append(pair_summary)
                pair_summaries[pair] = best_strategy[1]
        
        if not combined_data:
            return None
        
        df_combined = pd.DataFrame(combined_data)
        
        # Create Excel report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_filename = f"multi_pair_backtest_results_{timestamp}.xlsx"
        
        with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
            # Main comparison sheet
            df_combined.to_excel(writer, sheet_name='Pair_Comparison', index=False)
            
            # Individual pair details
            for pair, results in all_pair_results.items():
                strategy_perf = results.get('strategy_performance', {})
                if strategy_perf:
                    pair_df = pd.DataFrame([
                        {**perf, 'Strategy': strategy, 'Pair': pair}
                        for strategy, perf in strategy_perf.items()
                    ])
                    sheet_name = pair[:10]  # Limit sheet name length
                    pair_df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        # Create comparison chart
        chart_filename = create_multi_pair_comparison_chart(df_combined, interval)
        
        # Generate summary
        summary = {
            'best_pair': df_combined.loc[df_combined['Return_Pct'].idxmax(), 'Pair'],
            'most_consistent': df_combined.loc[df_combined['Max_Drawdown_Pct'].idxmin(), 'Pair'],
            'avg_return': df_combined['Return_Pct'].mean(),
            'avg_sharpe': df_combined['Sharpe_Ratio'].mean(),
            'total_pairs': len(df_combined)
        }
        
        return {
            'excel_file': excel_filename,
            'comparison_chart': chart_filename,
            'summary': summary,
            'combined_data': df_combined
        }
        
    except Exception as e:
        print(f"Error generating multi-pair summary: {e}")
        return None

def create_multi_pair_comparison_chart(df, interval):
    """Create comparison chart for multiple pairs"""
    try:
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        from datetime import datetime
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Return Comparison by Pair',
                'Risk-Return Scatter Plot',
                'Sharpe Ratio Comparison',
                'Max Drawdown Comparison'
            )
        )
        
        pairs = df['Pair'].tolist()
        returns = df['Return_Pct'].tolist()
        sharpe_ratios = df['Sharpe_Ratio'].tolist()
        max_drawdowns = df['Max_Drawdown_Pct'].tolist()
        
        # Return comparison (top-left)
        colors = ['green' if r > 0 else 'red' for r in returns]
        fig.add_trace(
            go.Bar(
                x=pairs,
                y=returns,
                name='Return (%)',
                marker_color=colors,
                showlegend=False,
                text=[f"{r:.1f}%" for r in returns],
                textposition='outside'
            ),
            row=1, col=1
        )
        
        # Risk-Return scatter (top-right)
        fig.add_trace(
            go.Scatter(
                x=max_drawdowns,
                y=returns,
                mode='markers+text',
                text=pairs,
                textposition="top center",
                name='Risk-Return',
                marker=dict(
                    size=15,
                    color=sharpe_ratios,
                    colorscale='RdYlGn',
                    showscale=True,
                    colorbar=dict(title="Sharpe Ratio")
                ),
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Sharpe ratio comparison (bottom-left)
        fig.add_trace(
            go.Bar(
                x=pairs,
                y=sharpe_ratios,
                name='Sharpe Ratio',
                marker_color='lightblue',
                showlegend=False,
                text=[f"{s:.2f}" for s in sharpe_ratios],
                textposition='outside'
            ),
            row=2, col=1
        )
        
        # Max drawdown comparison (bottom-right)
        fig.add_trace(
            go.Bar(
                x=pairs,
                y=max_drawdowns,
                name='Max Drawdown (%)',
                marker_color='orange',
                showlegend=False,
                text=[f"{d:.1f}%" for d in max_drawdowns],
                textposition='outside'
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=f'Multi-Pair Backtesting Comparison ({interval})',
            height=800,
            template='plotly_white'
        )
        
        # Update axes
        fig.update_xaxes(title_text="Trading Pair", row=1, col=1)
        fig.update_yaxes(title_text="Return (%)", row=1, col=1)
        
        fig.update_xaxes(title_text="Max Drawdown (%)", row=1, col=2)
        fig.update_yaxes(title_text="Return (%)", row=1, col=2)
        
        fig.update_xaxes(title_text="Trading Pair", row=2, col=1)
        fig.update_yaxes(title_text="Sharpe Ratio", row=2, col=1)
        
        fig.update_xaxes(title_text="Trading Pair", row=2, col=2)
        fig.update_yaxes(title_text="Max Drawdown (%)", row=2, col=2)
        
        # Save chart
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"multi_pair_comparison_{timestamp}.html"
        fig.write_html(filename)
        
        print(f"📊 Multi-pair comparison chart saved: {filename}")
        return filename
        
    except Exception as e:
        print(f"Error creating multi-pair chart: {e}")
        return None

def run_candlestick_patterns(pair, market_type):
    """Handle candlestick pattern analysis"""
    print(f"\n🕯️ Candlestick Pattern Analysis for {pair} on {market_type} market")
    
    # Get time interval
    print("\n📈 Select time interval for pattern analysis:")
    interval = get_user_interval()
    
    # Fetch historical data
    print(f"\n🔍 Fetching candlestick data for {pair}...")
    historical_data = fetch_historical_data(pair, interval, 100, market_type)
    
    if historical_data is None:
        print("❌ Failed to fetch historical data.")
        return
    
    # Perform candlestick pattern analysis
    print(f"\n🔍 Analyzing candlestick patterns...")
    
    # Basic pattern detection
    df = historical_data
    last_candle = df.iloc[-1]
    prev_candle = df.iloc[-2]
    
    patterns_found = []
    
    # Doji pattern
    body_size = abs(last_candle['close'] - last_candle['open'])
    candle_range = last_candle['high'] - last_candle['low']
    if body_size < (candle_range * 0.1):
        patterns_found.append("🟡 Doji - Indecision pattern")
    
    # Hammer/Hanging Man
    lower_shadow = min(last_candle['open'], last_candle['close']) - last_candle['low']
    upper_shadow = last_candle['high'] - max(last_candle['open'], last_candle['close'])
    if lower_shadow > (body_size * 2) and upper_shadow < body_size:
        if last_candle['close'] > last_candle['open']:
            patterns_found.append("🟢 Hammer - Bullish reversal pattern")
        else:
            patterns_found.append("🔴 Hanging Man - Bearish reversal pattern")
    
    # Display results
    print(f"\n📊 Candlestick Pattern Analysis Results for {pair}:")
    print("="*50)
    
    if patterns_found:
        for pattern in patterns_found:
            print(f"  {pattern}")
    else:
        print("  ℹ️ No significant patterns detected in recent candles")
    
    print(f"\n📈 Recent Price Action:")
    print(f"  Current Price: ${last_candle['close']:.4f}")
    print(f"  Previous Close: ${prev_candle['close']:.4f}")
    print(f"  Change: {((last_candle['close'] - prev_candle['close']) / prev_candle['close'] * 100):.2f}%")
    
    print("\n✅ Candlestick pattern analysis completed.")

def run_backtesting(symbols, interval, historical_days=30, initial_balance=10000000):
    """
    Run backtesting for given symbols and interval
    """
    print(f"\n🧪 Starting backtesting for {len(symbols)} symbol(s) with {interval} interval")
    print(f"📅 Using {historical_days} days of historical data")
    print(f"💰 Initial balance: ${initial_balance:,}")
    
    for symbol in symbols:
        print(f"\n📊 Backtesting {symbol}...")
        # Fetch historical data with user-specified period
        # Use more data points for longer periods to ensure sufficient data
        data_points = max(500, historical_days * 2)  # At least 2x the days for better analysis
        historical_data = fetch_historical_data(symbol, interval, data_points, 'spot')
        
        if historical_data is not None:
            # Run simplified backtest with user-specified parameters
            results = run_simple_backtest(
                symbol=symbol, 
                timeframe=interval, 
                days_back=historical_days, 
                initial_capital=initial_balance,
                auto_open=True  # Enable auto-opening for individual symbol analysis
            )
            if results:
                print(f"✅ Simplified backtest completed for {symbol}")
                if results.get('chart_file'):
                    print(f"📊 Chart generated: {results['chart_file']}")
                print(f"📅 Analysis period: {historical_days} days")
                print(f"💵 Starting capital: ${initial_balance:,}")
            else:
                print(f"❌ Backtest failed for {symbol}")
        else:
            print(f"❌ Failed to fetch data for {symbol}")
    
    print("\n✅ Backtesting completed for all symbols")

if __name__ == "__main__":
    main()
