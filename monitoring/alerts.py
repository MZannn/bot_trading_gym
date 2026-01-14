"""
monitoring/alerts.py
Sistem alert untuk trading
"""

from datetime import datetime

class AlertSystem:
    def __init__(self):
        self.alerts = []
        self.alert_types = {
            'HIGH_DRAWDOWN': 'Drawdown melebihi batas',
            'LOW_WIN_RATE': 'Win rate terlalu rendah',
            'CONSECUTIVE_LOSSES': 'Loss beruntun',
            'LOW_CAPITAL': 'Modal tersisa rendah',
            'HIGH_VOLATILITY': 'Volatilitas tinggi',
            'MARKET_CLOSED': 'Pasar tutup'
        }
    
    def add_alert(self, alert_type, message, level='WARNING'):
        """
        Tambahkan alert baru
        """
        alert = {
            'timestamp': datetime.now(),
            'type': alert_type,
            'message': message,
            'level': level,
            'read': False
        }
        
        self.alerts.append(alert)
        
        # Print alert
        level_symbol = {
            'INFO': 'ℹ️',
            'WARNING': '⚠️',
            'CRITICAL': '🚨'
        }.get(level, '📌')
        
        print(f"\n{level_symbol} ALERT: {self.alert_types.get(alert_type, alert_type)}")
        print(f"   {message}")
        
        return alert
    
    def check_drawdown_alert(self, current_capital, peak_capital, threshold=0.15):
        """
        Cek alert drawdown
        """
        if peak_capital > 0:
            drawdown = (peak_capital - current_capital) / peak_capital
            
            if drawdown >= threshold:
                self.add_alert(
                    'HIGH_DRAWDOWN',
                    f"Drawdown mencapai {drawdown:.2%} (batas: {threshold:.2%})",
                    'CRITICAL' if drawdown >= 0.2 else 'WARNING'
                )
                return True
        
        return False
    
    def check_win_rate_alert(self, win_rate, threshold=0.55):
        """
        Cek alert win rate
        """
        if win_rate < threshold:
            self.add_alert(
                'LOW_WIN_RATE',
                f"Win rate hanya {win_rate:.2%} (target: {threshold:.2%})",
                'CRITICAL' if win_rate < 0.45 else 'WARNING'
            )
            return True
        
        return False
    
    def check_consecutive_losses_alert(self, consecutive_losses, threshold=3):
        """
        Cek alert loss beruntun
        """
        if consecutive_losses >= threshold:
            self.add_alert(
                'CONSECUTIVE_LOSSES',
                f"Sudah {consecutive_losses} loss beruntun",
                'CRITICAL' if consecutive_losses >= 5 else 'WARNING'
            )
            return True
        
        return False
    
    def check_capital_alert(self, current_capital, initial_capital, threshold=0.5):
        """
        Cek alert modal rendah
        """
        if initial_capital > 0:
            capital_ratio = current_capital / initial_capital
            
            if capital_ratio <= threshold:
                self.add_alert(
                    'LOW_CAPITAL',
                    f"Modal tersisa {capital_ratio:.2%} dari modal awal",
                    'CRITICAL' if capital_ratio <= 0.3 else 'WARNING'
                )
                return True
        
        return False
    
    def get_unread_alerts(self):
        """
        Dapatkan alerts yang belum dibaca
        """
        return [alert for alert in self.alerts if not alert['read']]
    
    def mark_as_read(self, alert_index=None):
        """
        Tandai alert sebagai sudah dibaca
        """
        if alert_index is not None:
            if 0 <= alert_index < len(self.alerts):
                self.alerts[alert_index]['read'] = True
        else:
            for alert in self.alerts:
                alert['read'] = True
    
    def clear_alerts(self):
        """
        Hapus semua alerts
        """
        self.alerts.clear()
    
    def print_alerts_summary(self):
        """
        Print summary alerts
        """
        unread = self.get_unread_alerts()
        
        if unread:
            print("\n" + "=" * 50)
            print("📢 ACTIVE ALERTS")
            print("=" * 50)
            
            for i, alert in enumerate(unread[:5]):  # Max 5 alerts
                time_str = alert['timestamp'].strftime('%H:%M')
                level = alert['level']
                message = alert['message']
                
                print(f"{i+1}. [{time_str}] [{level}] {message}")
            
            if len(unread) > 5:
                print(f"... dan {len(unread) - 5} alerts lainnya")
            
            print("=" * 50)
        else:
            print("✓ Tidak ada active alerts")