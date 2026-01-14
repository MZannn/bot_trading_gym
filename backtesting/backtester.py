"""
backtesting/backtester.py
Backtesting engine untuk bot trading
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

class Backtester:
    def __init__(self, initial_capital=100000000):
        self.initial_capital = initial_capital
        self.results = {}
        
    def run_backtest(self, ticker, data, trading_system):
        """
        Run backtest untuk satu saham
        """
        print(f"\n📊 Backtesting {ticker}...")
        
        if data is None or len(data) < 100:
            print(f"⚠️ Data {ticker} tidak cukup untuk backtest")
            return None
        
        # Reset trading system
        trading_system.capital = self.initial_capital
        trading_system.positions = {}
        trading_system.trade_history = []
        
        # Simulasi trading
        for index, row in data.iterrows():
            # Dummy prediction (dalam implementasi nyata, gunakan model)
            # Untuk testing, kita gunakan simple strategy:
            # Buy jika RSI < 30, Sell jika RSI > 70
            
            if 'rsi_14' in row:
                if row['rsi_14'] < 30:  # Oversold -> BUY
                    action = 1
                    confidence = 0.7
                elif row['rsi_14'] > 70:  # Overbought -> SELL
                    action = -1
                    confidence = 0.7
                else:
                    action = 0
                    confidence = 0.5
            else:
                action = 0
                confidence = 0.5
            
            # Execute trade jika ada action
            if action != 0:
                trading_system.execute_strategy(
                    ticker=ticker,
                    action=action,
                    price=row['Close'],
                    confidence=confidence,
                    date=row['Date'] if 'Date' in row else index
                )
        
        # Calculate performance
        stats = trading_system.calculate_statistics()
        
        # Additional metrics
        trades_df = pd.DataFrame(trading_system.trade_history)
        
        if len(trades_df) > 0:
            # Calculate Sharpe Ratio
            returns = trades_df['pnl'] / self.initial_capital
            if len(returns) > 1:
                sharpe = returns.mean() / returns.std() * np.sqrt(252)
                stats['sharpe_ratio'] = sharpe
            
            # Calculate max drawdown
            capital_history = [self.initial_capital]
            current_capital = self.initial_capital
            
            for trade in trading_system.trade_history:
                current_capital += trade.get('pnl', 0)
                capital_history.append(current_capital)
            
            if capital_history:
                drawdown = self._calculate_max_drawdown(capital_history)
                stats['max_drawdown'] = drawdown
        
        self.results[ticker] = stats
        return stats
    
    def _calculate_max_drawdown(self, capital_history):
        """
        Calculate maximum drawdown
        """
        peak = capital_history[0]
        max_dd = 0
        
        for capital in capital_history:
            if capital > peak:
                peak = capital
            
            dd = (peak - capital) / peak
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
    
    def plot_results(self, save_path='backtest_results.png'):
        """
        Plot backtest results
        """
        if not self.results:
            print("⚠️ Tidak ada hasil backtest untuk diplot")
            return
        
        # Prepare data for plotting
        tickers = list(self.results.keys())
        win_rates = [self.results[t]['win_rate'] for t in tickers]
        total_pnl = [self.results[t]['total_pnl'] for t in tickers]
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Win Rate
        axes[0, 0].bar(tickers, win_rates, color='skyblue')
        axes[0, 0].set_title('Win Rate per Saham')
        axes[0, 0].set_ylabel('Win Rate')
        axes[0, 0].axhline(y=0.6, color='r', linestyle='--', label='Target 60%')
        axes[0, 0].legend()
        
        # Plot 2: Total P&L
        colors = ['green' if pnl > 0 else 'red' for pnl in total_pnl]
        axes[0, 1].bar(tickers, total_pnl, color=colors)
        axes[0, 1].set_title('Total P&L per Saham')
        axes[0, 1].set_ylabel('P&L (Rp)')
        
        # Plot 3: Capital Growth (simulated)
        axes[1, 0].plot(range(len(tickers)), [self.results[t]['final_capital'] for t in tickers], 
                       marker='o', color='blue')
        axes[1, 0].set_title('Capital Akhir')
        axes[1, 0].set_xlabel('Saham')
        axes[1, 0].set_ylabel('Capital (Rp)')
        
        # Plot 4: Trade Count
        trade_counts = [self.results[t]['total_trades'] for t in tickers]
        axes[1, 1].bar(tickers, trade_counts, color='orange')
        axes[1, 1].set_title('Jumlah Trade per Saham')
        axes[1, 1].set_ylabel('Jumlah Trade')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ Chart disimpan ke {save_path}")
    
    def print_summary(self):
        """
        Print summary backtest
        """
        if not self.results:
            print("⚠️ Tidak ada hasil backtest")
            return
        
        print("\n" + "=" * 70)
        print("📈 BACKTEST SUMMARY")
        print("=" * 70)
        
        for ticker, stats in self.results.items():
            print(f"\n{ticker}:")
            print(f"  Win Rate        : {stats.get('win_rate', 0):.2%}")
            print(f"  Total Trades    : {stats.get('total_trades', 0)}")
            print(f"  Total P&L       : Rp {stats.get('total_pnl', 0):,.0f}")
            print(f"  Final Capital   : Rp {stats.get('final_capital', 0):,.0f}")
            print(f"  Return          : {stats.get('return_pct', 0):+.2f}%")
            
            if 'sharpe_ratio' in stats:
                print(f"  Sharpe Ratio    : {stats.get('sharpe_ratio', 0):.2f}")
            
            if 'max_drawdown' in stats:
                print(f"  Max Drawdown    : {stats.get('max_drawdown', 0):.2%}")
        
        # Aggregate statistics
        avg_win_rate = np.mean([stats.get('win_rate', 0) for stats in self.results.values()])
        total_return = sum([stats.get('total_pnl', 0) for stats in self.results.values()])
        
        print("\n" + "-" * 70)
        print("AGGREGATE:")
        print(f"  Average Win Rate : {avg_win_rate:.2%}")
        print(f"  Total Return     : Rp {total_return:,.0f}")
        print("=" * 70)