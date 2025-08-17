"""
Telegram Notification Bot
Sends trading alerts and updates via Telegram
"""

import asyncio
import aiohttp
from typing import Optional, Dict
from datetime import datetime
import os

from utils.logger import setup_logger

logger = setup_logger(__name__)

def send_telegram_alert(message: str, alert_type: str = "info") -> bool:
    """
    Simple function to send Telegram alerts (placeholder implementation)
    
    Args:
        message: Message to send
        alert_type: Type of alert (info, warning, error, success)
        
    Returns:
        bool: Success status
    """
    try:
        # Check if Telegram is configured
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        chat_id = os.getenv("TELEGRAM_CHAT_ID")
        
        if not bot_token or not chat_id:
            logger.warning("Telegram not configured - skipping alert")
            return False
        
        # Emoji mapping
        emoji_map = {
            'success': '✅',
            'error': '❌',
            'warning': '⚠️',
            'info': 'ℹ️',
            'trade_open': '🟢',
            'trade_close': '🔴',
            'profit': '📈',
            'loss': '📉',
            'neutral': '🔵'
        }
        
        emoji = emoji_map.get(alert_type, '🔵')
        formatted_message = f"{emoji} {message}"
        
        # Log the alert (in a real implementation, this would send to Telegram)
        logger.info(f"Telegram Alert ({alert_type}): {message}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error sending Telegram alert: {e}")
        return False

class TelegramNotifier:
    """Simplified Telegram Notifier for basic operations"""
    
    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.initialized = False
        
        if self.bot_token and self.chat_id:
            logger.info("Telegram notifier initialized with configured credentials")
        else:
            logger.warning("Telegram notifier initialized without credentials")
    
    async def initialize(self):
        """Initialize Telegram bot and verify connection"""
        try:
            if not self.bot_token or not self.chat_id:
                logger.warning("Telegram bot token or chat ID not configured")
                return False
            
            # Test connection
            success = await self.test_connection()
            if success:
                await self.send_message("🤖 Trading Bot Initialized Successfully!")
                self.initialized = True
                logger.info("Telegram notifier initialized successfully")
                return True
            else:
                logger.error("Failed to initialize Telegram notifier")
                return False
                
        except Exception as e:
            logger.error(f"Error initializing Telegram notifier: {e}")
            return False
    
    async def test_connection(self) -> bool:
        """Test Telegram bot connection"""
        try:
            async with aiohttp.ClientSession() as session:
                url = f"https://api.telegram.org/bot{self.bot_token}/getMe"
                async with session.get(url) as response:
                    if response.status == 200:
                        data = await response.json()
                        if data.get('ok'):
                            logger.info(f"Telegram bot connected: {data['result']['username']}")
                            return True
                    
                    logger.error(f"Telegram connection test failed: {response.status}")
                    return False
                    
        except Exception as e:
            logger.error(f"Error testing Telegram connection: {e}")
            return False
    
    async def send_message(self, message: str, parse_mode: str = 'HTML', 
                          disable_notification: bool = False) -> bool:
        """
        Send message to Telegram chat
        
        Args:
            message: Message text to send
            parse_mode: 'HTML' or 'Markdown'
            disable_notification: Silent notification
            
        Returns:
            bool: Success status
        """
        try:
            if not self.bot_token or not self.chat_id:
                logger.warning("Telegram not configured, skipping message")
                return False
            
            # Emoji mapping
            emoji_map = {
                'success': '✅',
                'error': '❌',
                'warning': '⚠️',
                'info': 'ℹ️',
                'trade_open': '🟢',
                'trade_close': '🔴',
                'profit': '📈',
                'loss': '📉',
                'neutral': '🔵'
            }
            
            # Add emoji based on message content
            emoji = '🔵'  # Default
            for key, value in emoji_map.items():
                if key in message.lower():
                    emoji = value
                    break
            
            formatted_message = f"{emoji} {message}"
            
            # Send message via Telegram API
            async with aiohttp.ClientSession() as session:
                url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
                data = {
                    'chat_id': self.chat_id,
                    'text': formatted_message,
                    'parse_mode': parse_mode,
                    'disable_notification': disable_notification
                }
                
                async with session.post(url, json=data) as response:
                    if response.status == 200:
                        result = await response.json()
                        if result.get('ok'):
                            logger.info(f"Telegram message sent successfully")
                            return True
                        else:
                            logger.error(f"Telegram API error: {result}")
                            return False
                    else:
                        logger.error(f"Telegram request failed: {response.status}")
                    return False
                    
        except Exception as e:
            logger.error(f"Error sending Telegram message: {e}")
            return False
    
    async def send_trade_alert(self, trade_data: Dict, alert_type: str = "trade_open") -> bool:
        """Send trade-specific alert"""
        try:
            if alert_type == "trade_open":
                message = (f"🟢 TRADE OPENED\n"
                          f"Symbol: {trade_data.get('symbol', 'N/A')}\n"
                          f"Side: {trade_data.get('side', 'N/A')}\n"
                          f"Entry: ${trade_data.get('entry_price', 0):.6f}\n"
                          f"Size: {trade_data.get('quantity', 0):.6f}\n"
                          f"Stop Loss: ${trade_data.get('stop_loss', 'N/A')}\n"
                          f"Take Profit: ${trade_data.get('take_profit', 'N/A')}")
            
            elif alert_type == "trade_close":
                pnl = trade_data.get('pnl', 0)
                pnl_emoji = "📈" if pnl > 0 else "📉"
                message = (f"{pnl_emoji} TRADE CLOSED\n"
                          f"Symbol: {trade_data.get('symbol', 'N/A')}\n"
                          f"PnL: ${pnl:.2f}\n"
                          f"ROI: {trade_data.get('roi', 0):.2f}%")
                
            else:
                message = f"Trade Update: {trade_data}"
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending trade alert: {e}")
            return False
    
    async def send_error_alert(self, error_message: str, context: str = "") -> bool:
        """Send error alert"""
        try:
            message = f"🚨 ERROR\n{error_message}"
            if context:
                message += f"\nContext: {context}"
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending error alert: {e}")
            return False
    
    async def send_status_update(self, status_data: Dict) -> bool:
        """Send status update"""
        try:
            message = (f"📊 BOT STATUS\n"
                      f"Balance: ${status_data.get('balance', 0):.2f}\n"
                      f"Active Trades: {status_data.get('active_trades', 0)}\n"
                      f"Total PnL: ${status_data.get('total_pnl', 0):.2f}\n"
                      f"Win Rate: {status_data.get('win_rate', 0):.1f}%")
            
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Error sending status update: {e}")
            return False
    
    def is_configured(self) -> bool:
        """Check if Telegram is properly configured"""
        return bool(self.bot_token and self.chat_id)
    
    def get_config_status(self) -> Dict:
        """Get configuration status"""
        return {
            'configured': self.is_configured(),
            'bot_token_set': bool(self.bot_token),
            'chat_id_set': bool(self.chat_id),
            'initialized': self.initialized
        }
