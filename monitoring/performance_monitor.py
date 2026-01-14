"""
monitoring/performance_monitor.py
Monitoring dan evaluasi performa trading
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class PerformanceMonitor:
    def __init__(self):
        self.metrics_history = []
        self.alerts = []
    
    def calculate_metrics(self, trading_system):
        """
        Hitung berbagai metrik performa
        """
        # Basic metrics
        stats = trading_system.calculate_statistics()
        
        # Additional metrics
        trade_history = trading_system.trade_history
        
        if not trade_history:
            return stats
        
        # Convert to DataFrame
        trades_df = pd.DataFrame(trade_history)
        
        if len(trades_df) > 0:
            # Sharpe Ratio (simplified)
            if 'pnl' in trades_df.columns:
                returns = trades_df['pnl'] / trading_system.initial_capital
                if len(returns) > 1:
                    sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252)
                    stats['sharpe_ratio'] = sharpe_ratio
                else:
                    stats['sharpe_ratio'] = 0
            
            # Profit Factor
            winning_trades = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
            losing_trades = abs(trades_df[trades_df['pnl'] <= 0]['pnl'].sum())
            
            if losing_trades > 0:
                profit_factor = winning_trades / losing_trades
            else:
                profit_factor = float('inf')
            
            stats['profit_factor'] = profit_factor
            
            # Max Drawdown
            capital_history = []
            current_capital = trading_system.initial_capital
            
            for trade in trade_history:
                current_capital += trade.get('pnl', 0)
                capital_history.append(current_capital)
            
            if capital_history:
                drawdown = self._calculate_max_drawdown(capital_history)
                stats['max_drawdown'] = drawdown
        
        # Save metrics to history
        stats['timestamp'] = datetime.now()
        self.metrics_history.append(stats)
        
        return stats
    
    def _calculate_max_drawdown(self, capital_history):
        """
        Hitung maximum drawdown
        """
        if not capital_history:
            return 0
        
        peak = capital_history[0]
        max_dd = 0
        
        for capital in capital_history:
            if capital > peak:
                peak = capital
            
            dd = (peak - capital) / peak
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
    
    def generate_daily_report(self, trading_system):
        """
        Generate laporan harian
        """
        metrics = self.calculate_metrics(trading_system)
        
        report = {
            'date': datetime.now().strftime('%Y-%m-%d'),
            'capital': trading_system.capital,
            'open_positions': len([p for p in trading_system.positions.values() 
                                  if p['shares'] > 0]),
            'daily_trades': len([t for t in trading_system.trade_history 
                                if pd.Timestamp(t['date']).date() == datetime.now().date()]),
            **metrics
        }
        
        return report
    
    def generate_weekly_report(self, trading_system):
        """
        Generate laporan mingguan
        """
        metrics = self.calculate_metrics(trading_system)
        
        # Get trades from last 7 days
        week_ago = datetime.now() - timedelta(days=7)
        weekly_trades = [t for t in trading_system.trade_history 
                        if pd.Timestamp(t['date']) >= week_ago]
        
        if weekly_trades:
            weekly_df = pd.DataFrame(weekly_trades)
            weekly_pnl = weekly_df['pnl'].sum()
            weekly_win_rate = len(weekly_df[weekly_df['pnl'] > 0]) / len(weekly_df)
        else:
            weekly_pnl = 0
            weekly_win_rate = 0
        
        report = {
            'week_start': week_ago.strftime('%Y-%m-%d'),
            'week_end': datetime.now().strftime('%Y-%m-%d'),
            'weekly_trades': len(weekly_trades),
            'weekly_pnl': weekly_pnl,
            'weekly_win_rate': weekly_win_rate,
            **metrics
        }
        
        return report
    
    def generate_final_report(self, trading_system):
        """
        Generate laporan akhir
        """
        metrics = self.calculate_metrics(trading_system)
        
        # Additional analysis
        trades_df = pd.DataFrame(trading_system.trade_history)
        
        if len(trades_df) > 0:
            # Best and worst trades
            best_trade = trades_df.loc[trades_df['pnl'].idxmax()] if 'pnl' in trades_df.columns else None
            worst_trade = trades_df.loc[trades_df['pnl'].idxmin()] if 'pnl' in trades_df.columns else None
            
            # Trade duration analysis
            if 'holding_days' in trades_df.columns:
                avg_holding_days = trades_df['holding_days'].mean()
            else:
                avg_holding_days = 0
            
            report = {
                'final_capital': trading_system.capital,
                'total_return_pct': metrics['return_pct'],
                'best_trade_pnl': best_trade['pnl'] if best_trade is not None else 0,
                'worst_trade_pnl': worst_trade['pnl'] if worst_trade is not None else 0,
                'avg_holding_days': avg_holding_days,
                **metrics
            }
        else:
            report = metrics
        
        return report
    
    def check_alerts(self, trading_system):
        """
        Cek kondisi yang perlu alert
        """
        metrics = self.calculate_metrics(trading_system)
        
        # Alert jika win rate turun
        if metrics['win_rate'] < 0.55:
            alert = {
                'type': 'LOW_WIN_RATE',
                'message': f"Win rate rendah: {metrics['win_rate']:.2%}",
                'timestamp': datetime.now()
            }
            self.alerts.append(alert)
        
        # Alert jika drawdown besar
        if 'max_drawdown' in metrics and metrics['max_drawdown'] > 0.15:
            alert = {
                'type': 'HIGH_DRAWDOWN',
                'message': f"Drawdown tinggi: {metrics['max_drawdown']:.2%}",
                'timestamp': datetime.now()
            }
            self.alerts.append(alert)
        
        # Alert jika banyak loss beruntun
        if metrics['losing_trades'] >= 3:
            alert = {
                'type': 'CONSECUTIVE_LOSSES',
                'message': f"{metrics['losing_trades']} loss beruntun",
                'timestamp': datetime.now()
            }
            self.alerts.append(alert)
        
        return self.alerts
    
    def print_report(self, report):
        """
        Print laporan dengan format rapi
        """
        print("\n📊 LAPORAN PERFORMA")
        print("-" * 40)
        
        for key, value in report.items():
            if 'rate' in key or 'ratio' in key or 'pct' in key:
                if isinstance(value, float):
                    print(f"{key.replace('_', ' ').title():25}: {value:.2%}")
                else:
                    print(f"{key.replace('_', ' ').title():25}: {value}")
            elif 'capital' in key or 'pnl' in key:
                print(f"{key.replace('_', ' ').title():25}: Rp {value:,.0f}")
            else:
                print(f"{key.replace('_', ' ').title():25}: {value}")
    
    def print_final_report(self, report):
        """
        Print laporan akhir
        """
        print("\n" + "=" * 60)
        print("📈 LAPORAN AKHIR TRADING 2025")
        print("=" * 60)
        
        self.print_report(report)
        
        # Print alerts jika ada
        if self.alerts:
            print("\n⚠️  ALERT YANG PERLU PERHATIAN:")
            for alert in self.alerts[-5:]:  # 5 alert terakhir
                print(f"  • {alert['message']}")
        
        print("=" * 60)