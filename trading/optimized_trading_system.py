"""
Optimized Trading System dengan Self-Learning
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")


class OptimizedTradingSystem:
    def __init__(self, learning_model, continuous_learner):
        self.model = learning_model
        self.learner = continuous_learner
        self.portfolio_value = 1000000
        self.positions = {}
        self.trade_history = []
        self.daily_performance = []

        # Trading parameters (akan dioptimasi oleh model)
        self.max_positions = 5
        self.position_size = 0.2  # 20% dari portfolio per trade
        self.stop_loss_pct = 0.03  # 3% stop loss
        self.take_profit_pct = 0.06  # 6% take profit
        self.max_holding_days = 5

    def analyze_market(self, symbol, historical_data):
        """Analisis kondisi market untuk simbol tertentu"""
        df = self.model.create_features(historical_data)

        if len(df) < 50:
            return None

        # Ambil data terbaru
        latest = df.iloc[-1]

        # Ekstrak features untuk model
        features = [
            latest["rsi"],
            latest["macd"],
            latest["stoch_k"],
            latest["atr"],
            latest["bb_position"],
            latest["volume_ratio"],
            latest["ma_diff"],
            latest["trend_strength"],
            latest["sr_distance"],
        ]

        # Dapatkan sinyal dari model
        signal, confidence, strength = self.model.predict_signal(features)

        analysis = {
            "symbol": symbol,
            "current_price": latest["close"],
            "signal": signal,
            "confidence": confidence,
            "signal_strength": strength,
            "rsi": latest["rsi"],
            "volume_ratio": latest["volume_ratio"],
            "trend_strength": latest["trend_strength"],
            "features": features,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        return analysis

    def should_enter_trade(self, analysis):
        """Decision making untuk entry trade"""
        if analysis["signal"] == 0:
            return False

        # Filter berdasarkan confidence
        if analysis["confidence"] < self.model.min_confidence:
            return False

        # Filter tambahan berdasarkan kondisi market
        if analysis["rsi"] > 75:  # Overbought
            return False

        if analysis["rsi"] < 25:  # Oversold (tunggu konfirmasi)
            if analysis["volume_ratio"] < 1.2:
                return False

        if analysis["volume_ratio"] < 0.8:  # Volume rendah
            return False

        # Cek apakah sudah ada posisi di simbol ini
        if analysis["symbol"] in self.positions:
            return False

        # Cek jumlah posisi maksimum
        if len(self.positions) >= self.max_positions:
            return False

        return True

    def calculate_position_size(self, confidence, portfolio_value):
        """Hitung position size berdasarkan confidence"""
        base_size = self.position_size

        # Adjust berdasarkan confidence
        if confidence > 0.75:
            size_multiplier = 1.2
        elif confidence > 0.65:
            size_multiplier = 1.0
        else:
            size_multiplier = 0.8

        # Adjust berdasarkan volatilitas market
        position_value = portfolio_value * base_size * size_multiplier

        return min(position_value, portfolio_value * 0.3)  # Maksimal 30%

    def execute_trade(self, analysis, portfolio_value):
        """Eksekusi trade dengan risk management"""
        symbol = analysis["symbol"]
        entry_price = analysis["current_price"]
        confidence = analysis["confidence"]

        # Hitung position size
        position_value = self.calculate_position_size(confidence, portfolio_value)
        quantity = int(position_value / entry_price)

        if quantity == 0:
            return None

        # Set stop loss dan take profit
        stop_loss = entry_price * (1 - self.stop_loss_pct)
        take_profit = entry_price * (1 + self.take_profit_pct)

        # Adjust risk-reward ratio berdasarkan confidence
        if confidence > 0.75:
            # Lebih agresif untuk high confidence
            take_profit = entry_price * (1 + self.take_profit_pct * 1.2)
        elif confidence < 0.6:
            # Lebih konservatif untuk low confidence
            stop_loss = entry_price * (1 - self.stop_loss_pct * 0.8)

        trade = {
            "symbol": symbol,
            "entry_price": entry_price,
            "quantity": quantity,
            "entry_time": datetime.now(),
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "confidence": confidence,
            "position_value": position_value,
            "status": "open",
        }

        # Simpan posisi
        self.positions[symbol] = trade

        print(f"\n[ENTER] {symbol} @ {entry_price:,.0f}")
        print(f"  Qty: {quantity:,} | Confidence: {confidence:.2%}")
        print(f"  SL: {stop_loss:,.0f} | TP: {take_profit:,.0f}")

        return trade

    def monitor_positions(self, market_data):
        """Monitor dan manage posisi terbuka"""
        closed_trades = []

        for symbol, position in list(self.positions.items()):
            if position["status"] != "open":
                continue

            # Dapatkan harga terkini
            if symbol in market_data:
                current_price = market_data[symbol]["close"]
            else:
                continue

            # Cek stop loss
            if current_price <= position["stop_loss"]:
                profit = (current_price - position["entry_price"]) * position[
                    "quantity"
                ]
                profit_pct = (current_price / position["entry_price"] - 1) * 100

                closed_trade = self._close_position(
                    symbol, current_price, "stop_loss", profit, profit_pct
                )
                closed_trades.append(closed_trade)
                continue

            # Cek take profit
            if current_price >= position["take_profit"]:
                profit = (current_price - position["entry_price"]) * position[
                    "quantity"
                ]
                profit_pct = (current_price / position["entry_price"] - 1) * 100

                closed_trade = self._close_position(
                    symbol, current_price, "take_profit", profit, profit_pct
                )
                closed_trades.append(closed_trade)
                continue

            # Cek max holding period
            holding_days = (datetime.now() - position["entry_time"]).days
            if holding_days >= self.max_holding_days:
                profit = (current_price - position["entry_price"]) * position[
                    "quantity"
                ]
                profit_pct = (current_price / position["entry_price"] - 1) * 100

                closed_trade = self._close_position(
                    symbol, current_price, "time_exit", profit, profit_pct
                )
                closed_trades.append(closed_trade)
                continue

        return closed_trades

    def _close_position(self, symbol, exit_price, exit_reason, profit, profit_pct):
        """Close position dan record trade"""
        position = self.positions.pop(symbol)

        holding_days = (datetime.now() - position["entry_time"]).days

        trade_record = {
            "symbol": symbol,
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "quantity": position["quantity"],
            "profit": profit,
            "profit_pct": profit_pct,
            "holding_days": holding_days,
            "entry_time": position["entry_time"],
            "exit_time": datetime.now(),
            "exit_reason": exit_reason,
            "confidence": position["confidence"],
            "win_loss": 1 if profit > 0 else 0,
        }

        # Update portfolio
        self.portfolio_value += profit

        # Record trade untuk learning
        self.trade_history.append(trade_record)

        # Simpan ke continuous learner
        self.learner.record_trade(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": symbol,
                "entry_price": position["entry_price"],
                "exit_price": exit_price,
                "profit": profit,
                "profit_pct": profit_pct,
                "holding_period": holding_days,
                "features": dict(
                    zip(
                        [
                            "rsi",
                            "macd",
                            "stoch_k",
                            "atr",
                            "bb_position",
                            "volume_ratio",
                            "ma_diff",
                            "trend_strength",
                            "sr_distance",
                        ],
                        position.get("entry_features", [0] * 9),
                    )
                ),
                "model_confidence": position["confidence"],
            }
        )

        print(f"\n[EXIT] {symbol} @ {exit_price:,.0f}")
        print(f"  Profit: {profit:+,.0f} ({profit_pct:+.2f}%)")
        print(f"  Reason: {exit_reason}")

        return trade_record

    def run_daily_trading(self, market_data):
        """Jalankan trading harian"""
        print(f"\n{'='*50}")
        print(f"Trading Session: {datetime.now().strftime('%Y-%m-%d')}")
        print(f"Portfolio Value: {self.portfolio_value:,.0f}")
        print(f"Open Positions: {len(self.positions)}")

        # Monitor dan close positions
        closed_trades = self.monitor_positions(market_data)

        # Cari peluang baru
        for symbol, data in market_data.items():
            # Skip jika sudah ada posisi
            if symbol in self.positions:
                continue

            # Analisis simbol
            analysis = self.analyze_market(symbol, data)

            if analysis and self.should_enter_trade(analysis):
                # Execute trade
                trade = self.execute_trade(analysis, self.portfolio_value)

                if trade:
                    # Simpan features untuk learning
                    trade["entry_features"] = analysis["features"]

        # Update model dengan data hari ini
        if closed_trades:
            for trade in closed_trades:
                self.model.learn_from_trade(
                    {
                        "profit": trade["profit"],
                        "profit_pct": trade["profit_pct"],
                        "rsi": trade.get("entry_features", [0] * 9)[0],
                        "macd": trade.get("entry_features", [0] * 9)[1],
                        "stoch_k": trade.get("entry_features", [0] * 9)[2],
                        "atr": trade.get("entry_features", [0] * 9)[3],
                        "bb_position": trade.get("entry_features", [0] * 9)[4],
                        "volume_ratio": trade.get("entry_features", [0] * 9)[5],
                        "ma_diff": trade.get("entry_features", [0] * 9)[6],
                        "trend_strength": trade.get("entry_features", [0] * 9)[7],
                        "sr_distance": trade.get("entry_features", [0] * 9)[8],
                    }
                )

        # Jalankan learning cycle setiap 10 trades
        if len(self.trade_history) % 10 == 0 and len(self.trade_history) > 0:
            self.model = self.learner.run_learning_cycle(self.model)

        # Simpan performance harian
        self._record_daily_performance()

    def _record_daily_performance(self):
        """Record daily performance"""
        daily_record = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "portfolio_value": self.portfolio_value,
            "open_positions": len(self.positions),
            "total_trades": len(self.trade_history),
            "daily_pnl": 0,  # Akan dihitung
        }

        self.daily_performance.append(daily_record)

    def get_performance_report(self):
        """Generate performance report"""
        if not self.trade_history:
            return None

        df = pd.DataFrame(self.trade_history)

        total_trades = len(df)
        winning_trades = df["win_loss"].sum()
        win_rate = winning_trades / total_trades

        total_profit = df["profit"].sum()
        avg_profit = df["profit"].mean()
        avg_win = df[df["profit"] > 0]["profit"].mean()
        avg_loss = df[df["profit"] <= 0]["profit"].mean()

        # Profit factor
        gross_profit = df[df["profit"] > 0]["profit"].sum()
        gross_loss = abs(df[df["profit"] <= 0]["profit"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Maximum drawdown
        cumulative = (1 + df["profit_pct"] / 100).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        return {
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "win_rate": win_rate,
            "total_profit": total_profit,
            "avg_profit": avg_profit,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "max_drawdown": max_drawdown,
            "portfolio_value": self.portfolio_value,
            "return_pct": (self.portfolio_value / 1000000 - 1) * 100,
        }

    # Di optimized_trading_system.py tambahkan:
    def enhanced_should_enter_trade(self, analysis):
        """Enhanced entry rules untuk win rate tinggi"""

        # 1. Confidence threshold (minimal 65%)
        if analysis["confidence"] < 0.65:
            return False

        # 2. RSI conditions
        if analysis["rsi"] > 75 or analysis["rsi"] < 30:
            return False

        # 3. Volume confirmation (minimal 20% di atas average)
        if analysis["volume_ratio"] < 1.2:
            return False

        # 4. Trend strength (minimal moderate trend)
        if analysis["trend_strength"] < 0.3:
            return False

        # 5. Bollinger Band position (tidak di ujung band)
        if analysis["bb_position"] < 0.2 or analysis["bb_position"] > 0.8:
            return False

        # 6. Time filter (avoid first/last hour)
        current_hour = datetime.now().hour
        if current_hour < 10 or current_hour > 14:
            return False

        return True
