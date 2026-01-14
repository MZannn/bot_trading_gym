"""
utils/helpers.py
Fungsi-fungsi helper untuk bot trading
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import holidays

class Helpers:
    @staticmethod
    def is_trading_day(date):
        """
        Cek apakah hari tersebut hari trading
        """
        # Cek weekend
        if date.weekday() >= 5:  # Sabtu atau Minggu
            return False
        
        # Cek hari libur nasional Indonesia (contoh sederhana)
        id_holidays = holidays.Indonesia()
        if date in id_holidays:
            return False
        
        return True
    
    @staticmethod
    def get_next_trading_day(date):
        """
        Mendapatkan hari trading berikutnya
        """
        next_day = date + timedelta(days=1)
        
        while not Helpers.is_trading_day(next_day):
            next_day += timedelta(days=1)
        
        return next_day
    
    @staticmethod
    def calculate_returns(prices):
        """
        Hitung returns dari seri harga
        """
        returns = prices.pct_change()
        returns = returns.replace([np.inf, -np.inf], np.nan)
        returns = returns.fillna(0)
        return returns
    
    @staticmethod
    def calculate_volatility(prices, window=20):
        """
        Hitung volatility (standard deviation returns)
        """
        returns = Helpers.calculate_returns(prices)
        volatility = returns.rolling(window=window).std() * np.sqrt(252)
        return volatility
    
    @staticmethod
    def format_currency(amount):
        """
        Format angka ke format mata uang Indonesia
        """
        if amount >= 1e12:  # Triliun
            return f"Rp {amount/1e12:.2f}T"
        elif amount >= 1e9:  # Miliar
            return f"Rp {amount/1e9:.2f}M"
        elif amount >= 1e6:  # Juta
            return f"Rp {amount/1e6:.2f}J"
        else:
            return f"Rp {amount:,.0f}"
    
    @staticmethod
    def calculate_percentile(value, series):
        """
        Hitung percentile dari sebuah nilai dalam series
        """
        if len(series) == 0:
            return 0
        
        return np.sum(series <= value) / len(series)
    
    @staticmethod
    def normalize_series(series):
        """
        Normalisasi series ke range 0-1
        """
        if len(series) == 0:
            return series
        
        min_val = series.min()
        max_val = series.max()
        
        if max_val == min_val:
            return pd.Series([0.5] * len(series), index=series.index)
        
        return (series - min_val) / (max_val - min_val)
    
    @staticmethod
    def create_date_range(start_date, end_date, freq='B'):
        """
        Buat range tanggal untuk trading days
        """
        dates = pd.date_range(start=start_date, end=end_date, freq=freq)
        # Filter trading days
        trading_days = [date for date in dates if Helpers.is_trading_day(date)]
        return pd.DatetimeIndex(trading_days)
    
    @staticmethod
    def split_train_test(data, test_size=0.2):
        """
        Split data menjadi training dan testing
        """
        split_idx = int(len(data) * (1 - test_size))
        train_data = data[:split_idx]
        test_data = data[split_idx:]
        return train_data, test_data
    
    @staticmethod
    def print_progress(current, total, prefix=""):
        """
        Print progress bar sederhana
        """
        bar_length = 50
        progress = current / total
        arrow = '=' * int(round(bar_length * progress))
        spaces = ' ' * (bar_length - len(arrow))
        
        print(f'\r{prefix}[{arrow}{spaces}] {int(progress * 100)}%', end='')
        
        if current == total:
            print()