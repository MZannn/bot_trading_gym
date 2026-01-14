"""
trading/risk_management.py
Manajemen risiko untuk trading
"""

import numpy as np


class RiskManagement:
    def __init__(self, max_drawdown=0.15, max_consecutive_losses=3):
        self.max_drawdown = max_drawdown
        self.max_consecutive_losses = max_consecutive_losses
        self.consecutive_losses = 0
        self.peak_capital = 0
        self.current_drawdown = 0

    def check_trade_allowed(self, capital, trade_history):
        """
        Cek apakah trading diperbolehkan berdasarkan kondisi risiko
        """
        # Update peak capital
        if capital > self.peak_capital:
            self.peak_capital = capital

        # Calculate current drawdown
        if self.peak_capital > 0:
            self.current_drawdown = (self.peak_capital - capital) / self.peak_capital
        else:
            self.current_drawdown = 0

        # Check drawdown limit
        if self.current_drawdown >= self.max_drawdown:
            print(
                f"⚠️ Trading dihentikan: Drawdown {self.current_drawdown:.2%} melebihi batas {self.max_drawdown:.2%}"
            )
            return False

        # Check consecutive losses
        if len(trade_history) >= self.max_consecutive_losses:
            recent_trades = trade_history[-self.max_consecutive_losses :]
            losses = sum(1 for trade in recent_trades if trade.get("pnl", 0) < 0)

            if losses >= self.max_consecutive_losses:
                print(f"⚠️ Trading dihentikan: {losses} loss beruntun")
                return False

        return True

    def calculate_position_size(
        self, capital, entry_price, stop_loss_price, risk_per_trade=0.02
    ):
        """
        Hitung ukuran posisi berdasarkan risiko
        """
        # Risk per trade (2% dari modal)
        risk_amount = capital * risk_per_trade

        # Risk per share
        risk_per_share = abs(entry_price - stop_loss_price)

        if risk_per_share <= 0:
            return 0

        # Calculate shares
        shares = risk_amount / risk_per_share

        # Round down to lot size (100 shares)
        lots = int(shares // 100) * 100

        return max(lots, 0)

    def calculate_stop_loss(self, entry_price, atr, multiplier=2):
        """
        Hitung stop loss berdasarkan ATR
        """
        # Stop loss = entry_price - (ATR * multiplier)
        stop_loss = entry_price - (atr * multiplier)

        # Minimum stop loss (5% dari entry)
        min_stop_loss = entry_price * 0.95

        return max(stop_loss, min_stop_loss)

    def calculate_take_profit(self, entry_price, stop_loss, risk_reward_ratio=2):
        """
        Hitung take profit berdasarkan risk:reward ratio
        """
        risk = entry_price - stop_loss
        take_profit = entry_price + (risk * risk_reward_ratio)

        return take_profit

    def update_consecutive_losses(self, pnl):
        """
        Update counter consecutive losses
        """
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

    def get_risk_status(self):
        """
        Dapatkan status risiko saat ini
        """
        return {
            "consecutive_losses": self.consecutive_losses,
            "current_drawdown": self.current_drawdown,
            "max_drawdown": self.max_drawdown,
            "max_consecutive_losses": self.max_consecutive_losses,
        }

    def calculate_dynamic_position_size(self, confidence, volatility):
        """Dynamic position sizing untuk win rate tinggi"""
        base_size = 0.1  # 10% base

        # Confidence multiplier
        if confidence > 0.8:
            conf_multiplier = 1.5
        elif confidence > 0.7:
            conf_multiplier = 1.2
        elif confidence > 0.65:
            conf_multiplier = 1.0
        else:
            conf_multiplier = 0.5

        # Volatility multiplier (inverse)
        vol_multiplier = 1 / (1 + volatility * 20)

        # Recent performance multiplier
        recent_win_rate = self._get_recent_win_rate()
        if recent_win_rate > 0.6:
            perf_multiplier = 1.2
        else:
            perf_multiplier = 0.8

        final_size = base_size * conf_multiplier * vol_multiplier * perf_multiplier

        # Cap at 20% max
        return min(final_size, 0.2)

    def dynamic_exit_strategy(self, position, current_price):
        """Dynamic exit untuk maximize win rate"""
        entry_price = position["entry_price"]
        current_pnl_pct = (current_price - entry_price) / entry_price

        # Early exit untuk profit kecil jika confidence rendah
        if position["confidence"] < 0.7 and current_pnl_pct > 0.02:
            return "TAKE_SMALL_PROFIT"

        # Trail stop loss untuk profit besar
        if current_pnl_pct > 0.05:
            new_stop_loss = entry_price * 1.02  # Lock in 2% profit
            if current_price < new_stop_loss:
                return "TRAIL_STOP"

        # Default exit rules
        if current_pnl_pct <= -0.03:  # Stop loss 3%
            return "STOP_LOSS"
        elif current_pnl_pct >= 0.06:  # Take profit 6%
            return "TAKE_PROFIT"

        return "HOLD"
