#!/usr/bin/env python3
"""
Backtesting Settings Manager
Easy interface to customize your backtesting preferences
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from config.backtest_config import AUTO_OPEN_SETTINGS, CHART_SETTINGS, BACKTEST_DEFAULTS
except ImportError:
    print("❌ Could not import settings. Make sure config/backtest_config.py exists.")
    sys.exit(1)

def show_current_settings():
    """Display current settings."""
    print("🔧 CURRENT BACKTESTING SETTINGS")
    print("=" * 50)
    
    print(f"\n📂 AUTO-OPEN SETTINGS:")
    print(f"   🚀 Enabled: {AUTO_OPEN_SETTINGS.get('enabled', True)}")
    print(f"   📊 Open Excel: {AUTO_OPEN_SETTINGS.get('open_excel_reports', True)}")
    print(f"   📈 Open Charts: {AUTO_OPEN_SETTINGS.get('open_chart_images', True)}")
    print(f"   ⏱️  Delay: {AUTO_OPEN_SETTINGS.get('delay_between_opens', 0.3)}s")
    print(f"   ❓ Ask First: {AUTO_OPEN_SETTINGS.get('ask_before_opening', False)}")
    
    print(f"\n📊 CHART SETTINGS:")
    print(f"   📈 Enabled: {CHART_SETTINGS.get('enabled', True)}")
    print(f"   🎨 DPI: {CHART_SETTINGS.get('dpi', 300)}")
    print(f"   📏 Size: {CHART_SETTINGS.get('figsize', (14, 10))}")
    print(f"   🎭 Style: {CHART_SETTINGS.get('style', 'professional')}")
    
    print(f"\n⚙️  BACKTEST DEFAULTS:")
    print(f"   💰 Capital: ${BACKTEST_DEFAULTS.get('initial_capital', 10000):,}")
    print(f"   📅 Timeframe: {BACKTEST_DEFAULTS.get('timeframe', '4h')}")
    print(f"   📆 Days Back: {BACKTEST_DEFAULTS.get('days_back', 90)}")
    print(f"   🎯 Risk Mgmt: {BACKTEST_DEFAULTS.get('use_risk_management', True)}")

def toggle_auto_open():
    """Toggle auto-opening on/off."""
    current = AUTO_OPEN_SETTINGS.get('enabled', True)
    new_setting = not current
    
    print(f"\n🔄 TOGGLE AUTO-OPEN")
    print(f"Current: {'✅ Enabled' if current else '❌ Disabled'}")
    print(f"New: {'✅ Enabled' if new_setting else '❌ Disabled'}")
    
    confirm = input(f"\nConfirm change? (y/n): ").lower().strip()
    
    if confirm in ['y', 'yes', '1']:
        # Update the setting (this would normally update a config file)
        AUTO_OPEN_SETTINGS['enabled'] = new_setting
        print(f"✅ Auto-open {'enabled' if new_setting else 'disabled'}!")
        
        # Show impact
        if new_setting:
            print("💡 Results will now open automatically after backtesting")
        else:
            print("💡 You'll need to open result files manually")
        
        return new_setting
    else:
        print("❌ No changes made")
        return current

def quick_test():
    """Run a quick test with current settings."""
    print(f"\n🧪 QUICK TEST")
    print("-" * 30)
    
    try:
        from run_backtest import run_simple_backtest
        
        print("Running quick test with current settings...")
        
        result = run_simple_backtest(
            symbol="BTCUSDT",
            timeframe=BACKTEST_DEFAULTS.get('timeframe', '4h'),
            days_back=30,  # Short test
            capital=BACKTEST_DEFAULTS.get('initial_capital', 10000),
            with_charts=CHART_SETTINGS.get('enabled', True),
            auto_open=AUTO_OPEN_SETTINGS.get('enabled', True)
        )
        
        if result:
            print("✅ Quick test completed!")
        else:
            print("❌ Quick test failed")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

def interactive_menu():
    """Interactive settings menu."""
    while True:
        print(f"\n🎛️  BACKTESTING SETTINGS MENU")
        print("=" * 40)
        print("1. 📋 Show Current Settings")
        print("2. 🔄 Toggle Auto-Open")
        print("3. 🧪 Run Quick Test")
        print("4. 💡 Tips & Help")
        print("5. 🚪 Exit")
        
        try:
            choice = input("\nEnter choice (1-5): ").strip()
            
            if choice == '1':
                show_current_settings()
                
            elif choice == '2':
                toggle_auto_open()
                
            elif choice == '3':
                quick_test()
                
            elif choice == '4':
                show_tips()
                
            elif choice == '5':
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please enter 1-5.")
                
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

def show_tips():
    """Show helpful tips."""
    print(f"\n💡 BACKTESTING TIPS & HELP")
    print("=" * 40)
    print("📂 Auto-Open Feature:")
    print("   • Automatically opens Excel reports and charts")
    print("   • Works on Windows, macOS, and Linux")
    print("   • Can be disabled if you prefer manual opening")
    print("   • Files open with slight delay to prevent overwhelming")
    
    print(f"\n📈 Charts Generated:")
    print("   • Comprehensive 4-panel chart (overview)")
    print("   • Detailed strategy chart (best performer)")
    print("   • High-resolution PNG files (300 DPI)")
    print("   • Professional styling and colors")
    
    print(f"\n⚙️  Usage Examples:")
    print("   • python run_backtest.py  # Quick test with auto-open")
    print("   • python demo_visualization.py  # Full demo")
    print("   • python settings_manager.py  # This menu")
    
    print(f"\n🚨 Troubleshooting:")
    print("   • If files don't open, check file permissions")
    print("   • On Linux, ensure 'xdg-open' is installed")
    print("   • On macOS, use default applications")
    print("   • Files are saved even if auto-open fails")

if __name__ == "__main__":
    print("🚀 BACKTESTING SETTINGS MANAGER")
    print("Customize your backtesting experience")
    
    # Show current settings first
    show_current_settings()
    
    # Run interactive menu
    interactive_menu()
