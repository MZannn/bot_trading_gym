"""
utils/logger.py
Sistem logging untuk bot trading
"""

import logging
import os
from datetime import datetime

class TradingLogger:
    def __init__(self, log_dir='logs', log_level=logging.INFO):
        """
        Inisialisasi logger
        """
        # Buat directory log jika belum ada
        os.makedirs(log_dir, exist_ok=True)
        
        # Generate nama file log dengan timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'trading_{timestamp}.log')
        
        # Setup logger
        self.logger = logging.getLogger('TradingBot')
        self.logger.setLevel(log_level)
        
        # Cegah duplicate handlers
        if not self.logger.handlers:
            # File handler
            file_handler = logging.FileHandler(log_file)
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            
            # Console handler
            console_handler = logging.StreamHandler()
            console_formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            
            # Tambahkan handlers ke logger
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
        
        self.log_file = log_file
    
    def info(self, message):
        """Log info message"""
        self.logger.info(message)
    
    def warning(self, message):
        """Log warning message"""
        self.logger.warning(message)
    
    def error(self, message):
        """Log error message"""
        self.logger.error(message)
    
    def critical(self, message):
        """Log critical message"""
        self.logger.critical(message)
    
    def trade_executed(self, ticker, action, price, shares, pnl=0):
        """Log eksekusi trade"""
        action_text = {
            1: "BUY",
            -1: "SELL",
            0: "HOLD"
        }.get(action, "UNKNOWN")
        
        message = f"TRADE: {action_text} {ticker} {shares} lembar @ {price:,.0f}"
        if pnl != 0:
            message += f" | P&L: Rp {pnl:,.0f}"
        
        self.info(message)
    
    def performance_update(self, metrics):
        """Log update performa"""
        message = (
            f"PERFORMANCE: Win Rate: {metrics.get('win_rate', 0):.2%} | "
            f"Total Trades: {metrics.get('total_trades', 0)} | "
            f"Capital: Rp {metrics.get('final_capital', 0):,.0f}"
        )
        self.info(message)
    
    def alert(self, alert_type, message):
        """Log alert"""
        self.warning(f"ALERT [{alert_type}]: {message}")

# Singleton instance
logger = TradingLogger()

# Fungsi helper untuk logging cepat
def log_info(message):
    logger.info(message)

def log_warning(message):
    logger.warning(message)

def log_error(message):
    logger.error(message)

def log_trade(ticker, action, price, shares, pnl=0):
    logger.trade_executed(ticker, action, price, shares, pnl)