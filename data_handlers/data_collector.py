"""
data_handlers/data_collector.py
Mengumpulkan data saham dari berbagai sumber
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataCollector:
    def __init__(self):
        self.cache = {}
    
    def collect_stock_data(self, ticker, start_date, end_date):
        """
        Mengumpulkan data historis saham dari Yahoo Finance
        
        Parameters:
        -----------
        ticker : str
            Kode saham (contoh: 'RATU.JK')
        start_date : str
            Tanggal mulai (format: 'YYYY-MM-DD')
        end_date : str
            Tanggal akhir (format: 'YYYY-MM-DD')
        
        Returns:
        --------
        pd.DataFrame
            Data historis saham
        """
        try:
            print(f"Mengunduh data {ticker} dari {start_date} hingga {end_date}...")
            
            # Download data dari Yahoo Finance
            stock = yf.Ticker(ticker)
            df = stock.history(start=start_date, end=end_date)
            
            if df.empty:
                print(f"⚠️ Data untuk {ticker} kosong")
                return None
            
            # Reset index untuk membuat 'Date' menjadi kolom
            df.reset_index(inplace=True)
            
            # Pastikan ada kolom yang diperlukan
            required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            for col in required_columns:
                if col not in df.columns:
                    print(f"❌ Kolom {col} tidak ditemukan dalam data")
                    return None
            
            print(f"✓ Data {ticker} berhasil diunduh: {len(df)} baris")
            return df
            
        except Exception as e:
            print(f"❌ Error mengunduh data {ticker}: {str(e)}")
            return None
    
    def get_fundamental_data(self, ticker):
        """
        Mendapatkan data fundamental saham
        
        Parameters:
        -----------
        ticker : str
            Kode saham (contoh: 'RATU.JK')
        
        Returns:
        --------
        dict
            Data fundamental
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            fundamental = {
                'pe_ratio': info.get('trailingPE', np.nan),
                'pb_ratio': info.get('priceToBook', np.nan),
                'dividend_yield': info.get('dividendYield', np.nan),
                'market_cap': info.get('marketCap', np.nan),
                'eps': info.get('trailingEps', np.nan),
                'roe': info.get('returnOnEquity', np.nan),
                'company_name': info.get('longName', '')
            }
            
            return fundamental
            
        except:
            return None
    
    def get_multiple_stocks(self, tickers, start_date, end_date):
        """
        Mengumpulkan data untuk beberapa saham sekaligus
        
        Parameters:
        -----------
        tickers : list
            List kode saham
        start_date : str
            Tanggal mulai
        end_date : str
            Tanggal akhir
        
        Returns:
        --------
        dict
            Dictionary dengan ticker sebagai key dan DataFrame sebagai value
        """
        results = {}
        
        for ticker in tickers:
            data = self.collect_stock_data(ticker, start_date, end_date)
            if data is not None:
                results[ticker] = data
        
        return results
    
    def update_data_cache(self, ticker, data):
        """
        Menyimpan data ke cache untuk penggunaan ulang
        """
        self.cache[ticker] = {
            'data': data,
            'timestamp': datetime.now()
        }
    
    def get_cached_data(self, ticker, max_age_hours=24):
        """
        Mendapatkan data dari cache jika masih fresh
        """
        if ticker in self.cache:
            cache_time = self.cache[ticker]['timestamp']
            age_hours = (datetime.now() - cache_time).total_seconds() / 3600
            
            if age_hours < max_age_hours:
                return self.cache[ticker]['data']
        
        return None