"""
trading/trading_system.py
Sistem eksekusi trading dan manajemen posisi
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
import os

class TradingSystem:
    def __init__(self, initial_capital=100000000):
        """
        Inisialisasi sistem trading
        
        Parameters:
        -----------
        initial_capital : float
            Modal awal dalam Rupiah
        """
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = {}  # Posisi terbuka
        self.trade_history = []  # History semua trade
        self.portfolio_value = []  # Track nilai portofolio
        
        # Risk parameters
        self.max_position_size = 0.1  # Maks 10% modal per saham
        self.stop_loss_pct = 0.08  # Stop loss 8%
        self.take_profit_pct = 0.15  # Take profit 15%
        self.trading_fee = 0.0019  # 0.19% (fee + pajak)
        
        # Statistics
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_trades = 0
    
    def execute_strategy(self, ticker, action, price, confidence, date):
        """
        Mengeksekusi strategi trading DENGAN LEARNING
        """
        # Validasi input
        if price <= 0:
            print(f"❌ Harga tidak valid untuk {ticker}: {price}")
            return
        
        # Untuk training awal, gunakan confidence threshold yang lebih rendah
        # Biarkan bot belajar dari lebih banyak trade
        min_confidence = 0.55  # Turunkan threshold untuk learning
        
        if confidence < min_confidence:
            # print(f"⚠️ Confidence rendah untuk {ticker}: {confidence:.2%}")
            return
        
        # Log sebelum eksekusi
        print(f"\n🎯 TRADING SIGNAL: {ticker}")
        print(f"   Action: {'BUY' if action == 1 else 'SELL' if action == -1 else 'HOLD'}")
        print(f"   Price: Rp {price:,.0f}")
        print(f"   Confidence: {confidence:.2%}")
        
        # Eksekusi berdasarkan action
        if action == 1:  # BUY
            self._execute_buy_with_learning(ticker, price, confidence, date)
        elif action == -1:  # SELL
            self._execute_sell_with_learning(ticker, price, confidence, date)
        elif action == 0:  # HOLD
            # print(f"⏸️  Hold {ticker} @ {price:,.0f}")
            pass
        else:
            print(f"❌ Action tidak dikenali: {action}")
    
    def _execute_buy_with_learning(self, ticker, price, confidence, date):
        """
        Eksekusi BUY dengan adaptive learning
        """
        # Cek apakah sudah ada posisi
        if ticker in self.positions and self.positions[ticker]['shares'] > 0:
            # print(f"⚠️  Sudah ada posisi {ticker}, skip BUY")
            return
        
        # Adaptive position sizing berdasarkan confidence
        if confidence > 0.8:
            risk_multiplier = 1.2  # High confidence -> larger position
        elif confidence > 0.6:
            risk_multiplier = 1.0  # Medium confidence -> normal position
        else:
            risk_multiplier = 0.5  # Low confidence -> smaller position
        
        max_investment = self.capital * self.max_position_size * risk_multiplier
        max_shares_value = min(max_investment, self.capital * 0.3)  # Maks 30% modal
        
        # Hitung jumlah lembar
        shares = int((max_shares_value / price) // 100) * 100
        
        if shares < 100:  # Minimal 1 lot
            # print(f"⚠️  Modal tidak cukup untuk beli {ticker}")
            return
        
        # Hitung total cost
        cost = shares * price
        fee = cost * self.trading_fee
        total_cost = cost + fee
        
        # Cek apakah modal mencukupi
        if self.capital < total_cost:
            # Kurangi position size
            shares = int((self.capital * 0.8 / price) // 100) * 100
            if shares < 100:
                return
            
            cost = shares * price
            fee = cost * self.trading_fee
            total_cost = cost + fee
        
        # Eksekusi buy
        self.capital -= total_cost
        
        # Simpan posisi dengan learning parameters
        self.positions[ticker] = {
            'shares': shares,
            'entry_price': price,
            'entry_date': date,
            'total_cost': total_cost,
            'stop_loss': price * (1 - self.stop_loss_pct),
            'take_profit': price * (1 + self.take_profit_pct),
            'confidence': confidence,
            'risk_multiplier': risk_multiplier
        }
        
        # Log trade
        trade_record = {
            'date': date,
            'ticker': ticker,
            'action': 'BUY',
            'shares': shares,
            'price': price,
            'total_cost': total_cost,
            'fee': fee,
            'remaining_capital': self.capital,
            'pnl': 0,
            'pnl_pct': 0,
            'confidence': confidence,
            'risk_multiplier': risk_multiplier
        }
        
        self.trade_history.append(trade_record)
        self.total_trades += 1
        
        print(f"✅ BUY {ticker} {shares} lembar @ {price:,.0f}")
        print(f"   Cost: Rp {cost:,.0f} + Fee: Rp {fee:,.0f}")
        print(f"   Confidence: {confidence:.2%}")
        print(f"   Sisa modal: Rp {self.capital:,.0f}")
    
    def _execute_buy(self, ticker, price, confidence, date):
        """
        Eksekusi order BUY
        """
        # Cek apakah sudah ada posisi
        if ticker in self.positions and self.positions[ticker]['shares'] > 0:
            print(f"⚠️  Sudah ada posisi {ticker}, skip BUY")
            return
        
        # Hitung jumlah lot yang bisa dibeli
        max_investment = self.capital * self.max_position_size
        max_shares_value = min(max_investment, self.capital * 0.5)  # Maks 50% modal
        
        # Adjust berdasarkan confidence
        confidence_multiplier = min(1.5, max(0.5, confidence))
        investment_amount = max_shares_value * confidence_multiplier
        
        # Hitung jumlah lembar (bulatkan ke kelipatan 100)
        shares = int((investment_amount / price) // 100) * 100
        
        if shares < 100:  # Minimal 1 lot
            print(f"⚠️  Modal tidak cukup untuk beli {ticker}")
            return
        
        # Hitung total cost termasuk fee
        cost = shares * price
        fee = cost * self.trading_fee
        total_cost = cost + fee
        
        # Cek apakah modal mencukupi
        if self.capital < total_cost:
            print(f"⚠️  Modal tidak cukup untuk {shares} lembar {ticker}")
            return
        
        # Eksekusi buy
        self.capital -= total_cost
        
        # Simpan posisi
        self.positions[ticker] = {
            'shares': shares,
            'entry_price': price,
            'entry_date': date,
            'total_cost': total_cost,
            'stop_loss': price * (1 - self.stop_loss_pct),
            'take_profit': price * (1 + self.take_profit_pct),
            'confidence': confidence
        }
        
        # Log trade
        trade_record = {
            'date': date,
            'ticker': ticker,
            'action': 'BUY',
            'shares': shares,
            'price': price,
            'total_cost': total_cost,
            'fee': fee,
            'remaining_capital': self.capital,
            'pnl': 0,
            'pnl_pct': 0
        }
        
        self.trade_history.append(trade_record)
        self.total_trades += 1
        
        print(f"✅ BUY {ticker} {shares} lembar @ {price:,.0f}")
        print(f"   Cost: Rp {cost:,.0f} + Fee: Rp {fee:,.0f}")
        print(f"   Sisa modal: Rp {self.capital:,.0f}")
        
    def _execute_sell_with_learning(self, ticker, price, confidence, date):
      """
      Eksekusi SELL dengan adaptive learning
      """
      # Cek apakah ada posisi
      if ticker not in self.positions or self.positions[ticker]['shares'] == 0:
            print(f"⚠️  Tidak ada posisi {ticker} untuk dijual")
            return

      position = self.positions[ticker]
      shares = position['shares']

      # Hitung proceeds
      proceeds = shares * price
      fee = proceeds * self.trading_fee
      net_proceeds = proceeds - fee

      # Hitung P&L
      total_cost = position['total_cost']
      pnl = net_proceeds - total_cost
      pnl_pct = (pnl / total_cost) * 100

      # Update capital
      self.capital += net_proceeds

      # Update statistics
      if pnl > 0:
            self.winning_trades += 1
      else:
            self.losing_trades += 1

      # Log trade
      trade_record = {
            'date': date,
            'ticker': ticker,
            'action': 'SELL',
            'shares': shares,
            'price': price,
            'proceeds': proceeds,
            'fee': fee,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'remaining_capital': self.capital,
            'holding_days': (date - position['entry_date']).days if position['entry_date'] else 0,
            'confidence': confidence
      }

      self.trade_history.append(trade_record)

      # Reset position
      self.positions[ticker]['shares'] = 0

      print(f"✅ SELL {ticker} {shares} lembar @ {price:,.0f}")
      print(f"   P&L: Rp {pnl:,.0f} ({pnl_pct:+.2f}%)")
      print(f"   Confidence: {confidence:.2%}")
      print(f"   Modal sekarang: Rp {self.capital:,.0f}")
    
    
    def _execute_sell(self, ticker, price, confidence, date):
        """
        Eksekusi order SELL
        """
        # Cek apakah ada posisi
        if ticker not in self.positions or self.positions[ticker]['shares'] == 0:
            print(f"⚠️  Tidak ada posisi {ticker} untuk dijual")
            return
        
        position = self.positions[ticker]
        shares = position['shares']
        
        # Hitung proceeds
        proceeds = shares * price
        fee = proceeds * self.trading_fee
        net_proceeds = proceeds - fee
        
        # Hitung P&L
        total_cost = position['total_cost']
        pnl = net_proceeds - total_cost
        pnl_pct = (pnl / total_cost) * 100
        
        # Update capital
        self.capital += net_proceeds
        
        # Update statistics
        if pnl > 0:
            self.winning_trades += 1
        else:
            self.losing_trades += 1
        
        # Log trade
        trade_record = {
            'date': date,
            'ticker': ticker,
            'action': 'SELL',
            'shares': shares,
            'price': price,
            'proceeds': proceeds,
            'fee': fee,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'remaining_capital': self.capital,
            'holding_days': (date - position['entry_date']).days
        }
        
        self.trade_history.append(trade_record)
        
        # Reset position
        self.positions[ticker]['shares'] = 0
        
        # Update portfolio value
        self._update_portfolio_value(date)
        
        print(f"✅ SELL {ticker} {shares} lembar @ {price:,.0f}")
        print(f"   P&L: Rp {pnl:,.0f} ({pnl_pct:+.2f}%)")
        print(f"   Modal sekarang: Rp {self.capital:,.0f}")
    
    def check_stop_loss_take_profit(self, ticker, current_price):
        """
        Cek apakah trigger stop loss atau take profit
        """
        if ticker not in self.positions:
            return None
        
        position = self.positions[ticker]
        
        if position['shares'] == 0:
            return None
        
        entry_price = position['entry_price']
        current_pnl_pct = (current_price - entry_price) / entry_price * 100
        
        # Cek stop loss
        if current_pnl_pct <= -self.stop_loss_pct * 100:
            return 'STOP_LOSS'
        
        # Cek take profit
        if current_pnl_pct >= self.take_profit_pct * 100:
            return 'TAKE_PROFIT'
        
        return None
    
    def get_portfolio_value(self, current_prices):
        """
        Hitung total nilai portofolio
        """
        total_value = self.capital
        
        for ticker, position in self.positions.items():
            if position['shares'] > 0:
                if ticker in current_prices:
                    market_value = position['shares'] * current_prices[ticker]
                    total_value += market_value
        
        return total_value
    
    def _update_portfolio_value(self, date):
        """
        Update tracking portfolio value
        """
        portfolio_value = {
            'date': date,
            'capital': self.capital,
            'total_value': self.capital,  # Untuk simplicity
            'open_positions': len([p for p in self.positions.values() if p['shares'] > 0])
        }
        
        self.portfolio_value.append(portfolio_value)
    
    def calculate_statistics(self):
        """
        Hitung statistik trading
        """
        if self.total_trades == 0:
            return {
                'win_rate': 0,
                'total_trades': 0,
                'total_pnl': 0,
                'avg_pnl': 0
            }
        
        win_rate = self.winning_trades / self.total_trades
        
        # Hitung total P&L dari history
        total_pnl = sum(trade.get('pnl', 0) for trade in self.trade_history)
        avg_pnl = total_pnl / self.total_trades if self.total_trades > 0 else 0
        
        return {
            'win_rate': win_rate,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'total_pnl': total_pnl,
            'avg_pnl': avg_pnl,
            'final_capital': self.capital,
            'return_pct': (self.capital - self.initial_capital) / self.initial_capital * 100
        }
    
    def save_trade_history(self, filename='trading_history.csv'):
        """
        Simpan history trading ke CSV
        """
        if self.trade_history:
            df = pd.DataFrame(self.trade_history)
            df.to_csv(filename, index=False)
            print(f"✓ History trading disimpan ke {filename}")
    
    def print_summary(self):
        """
        Print summary trading
        """
        stats = self.calculate_statistics()
        
        print("\n" + "=" * 60)
        print("TRADING SUMMARY")
        print("=" * 60)
        print(f"Modal Awal      : Rp {self.initial_capital:,.0f}")
        print(f"Modal Akhir     : Rp {self.capital:,.0f}")
        print(f"Total P&L       : Rp {stats['total_pnl']:,.0f}")
        print(f"Return          : {stats['return_pct']:+.2f}%")
        print(f"Total Trades    : {stats['total_trades']}")
        print(f"Winning Trades  : {stats['winning_trades']}")
        print(f"Losing Trades   : {stats['losing_trades']}")
        print(f"Win Rate        : {stats['win_rate']:.2%}")
        print(f"Avg P&L per Trade: Rp {stats['avg_pnl']:,.0f}")
        
        # Posisi terbuka
        open_positions = [t for t, p in self.positions.items() if p['shares'] > 0]
        if open_positions:
            print(f"\nPosisi Terbuka: {', '.join(open_positions)}")
        else:
            print("\nTidak ada posisi terbuka")
        
        print("=" * 60)