"""
Backtesting Configuration Settings
Customize your backtesting behavior here
"""

# Auto-opening settings
AUTO_OPEN_SETTINGS = {
    # Enable/disable automatic opening of results
    'enabled': True,
    
    # What types of files to auto-open
    'open_excel_reports': True,
    'open_chart_images': True,
    
    # Timing settings
    'delay_between_opens': 0.3,  # seconds between opening each file
    
    # Behavior settings
    'ask_before_opening': False,  # Set to True to prompt user before opening
    'create_batch_file': True,    # Create .bat file for Windows users
}

# Chart generation settings
CHART_SETTINGS = {
    # Enable/disable chart generation
    'enabled': True,
    
    # Chart quality and size
    'dpi': 300,              # Resolution (300 for high quality)
    'figsize': (14, 10),     # Figure size in inches
    
    # Chart types to generate
    'comprehensive_chart': True,    # 4-panel overview chart
    'detailed_strategy_chart': True, # Best strategy deep-dive
    
    # Chart styling
    'style': 'professional',  # 'professional', 'dark', 'colorful'
    'save_format': 'png',     # 'png', 'jpg', 'pdf'
}

# Backtesting defaults
BACKTEST_DEFAULTS = {
    # Default parameters
    'initial_capital': 10000,
    'commission': 0.001,     # 0.1% commission
    'timeframe': '4h',
    'days_back': 90,
    
    # Risk management
    'use_risk_management': True,
    'max_position_size': 0.05,  # 5% of capital per trade
    
    # Strategy selection
    'default_strategies': [
        'ema_rsi_crossover',
        'macd_breakout', 
        'ichimoku',
        'ut_bot',
        'hybrid'
    ],
    
    # Data source
    'market_type': 'spot',   # 'spot' or 'futures'
    'exchange': 'binance',   # 'binance' or 'bitget'
}

# Logging settings
LOG_SETTINGS = {
    'log_to_file': True,
    'log_level': 'INFO',     # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    'show_progress': True,   # Show progress bars
    'verbose_output': True,  # Detailed console output
}

def get_auto_open_enabled():
    """Check if auto-opening is enabled."""
    return AUTO_OPEN_SETTINGS.get('enabled', True)

def get_chart_settings():
    """Get chart generation settings."""
    return CHART_SETTINGS

def get_backtest_defaults():
    """Get default backtesting parameters."""
    return BACKTEST_DEFAULTS

def should_ask_before_opening():
    """Check if we should ask user before opening files."""
    return AUTO_OPEN_SETTINGS.get('ask_before_opening', False)

def get_file_open_delay():
    """Get delay between opening files."""
    return AUTO_OPEN_SETTINGS.get('delay_between_opens', 0.3)

# Example usage in your code:
# from config.backtest_config import get_auto_open_enabled
# 
# if get_auto_open_enabled():
#     open_results_automatically()
