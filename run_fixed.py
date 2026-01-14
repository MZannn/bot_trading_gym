import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import random

print("\n" + "=" * 70)
print("🤖 BOT TRADING - VERSI FIX")
print("=" * 70)


def run_fixed_mode(days=10, stocks=2):
    """Mode sederhana yang pasti berjalan"""

    # Import modules yang ada
    try:
        from trading.trading_system import TradingSystem

        print("✓ TradingSystem loaded")
    except:
        print("❌ TradingSystem not found")
        return

    # Setup
    initial_capital = 10000000
    trading_system = TradingSystem(initial_capital=initial_capital)

    # Daftar saham
    symbols = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "TLKM.JK"][:stocks]

    print(f"\n💰 Modal: Rp {initial_capital:,}")
    print(f"📈 Saham: {', '.join(symbols)}")
    print(f"📅 Hari: {days}")

    # Simulasi trading
    start_date = datetime.now() - timedelta(days=365)

    for day in range(days):
        current_date = start_date + timedelta(days=day)

        if current_date.weekday() >= 5:  # Skip weekend
            continue

        print(f"\n📅 Hari {day+1}/{days}: {current_date.strftime('%Y-%m-%d')}")

        # Untuk setiap saham
        for symbol in symbols:
            # Cek modal
            if trading_system.capital < 1000000:
                print("  ⚠️ Modal hampir habis")
                break

            # Generate random signal
            action = random.choice([-1, 0, 1])
            confidence = random.uniform(0.5, 0.8)
            price = random.uniform(1000, 3000)

            # Eksekusi jika confidence cukup
            if action != 0 and confidence > 0.55:
                trading_system.execute_strategy(
                    ticker=symbol,
                    action=action,
                    price=price,
                    confidence=confidence,
                    date=current_date,
                )

                print(f"  {symbol}: {'BUY' if action==1 else 'SELL'} @ {price:,.0f}")

    # Hasil
    print("\n" + "=" * 70)
    print("📊 HASIL TRADING")
    print("=" * 70)

    stats = trading_system.calculate_statistics()

    print(f"Modal Awal     : Rp {initial_capital:,}")
    print(f"Modal Akhir    : Rp {trading_system.capital:,}")
    print(f"Total Trades   : {stats['total_trades']}")

    if stats["total_trades"] > 0:
        print(f"Win Rate       : {stats['win_rate']:.2%}")
        print(f"Total P&L      : Rp {stats['total_pnl']:+,}")
        print(f"Return         : {stats['return_pct']:+.2f}%")

        if stats["win_rate"] > 0.6:
            print("\n🎯 TARGET TERCAPAI! Win Rate > 60%")
        else:
            print(f"\n📊 Progress: {stats['win_rate']:.2%} / 60% target")
    else:
        print("⚠️ Tidak ada trade yang dieksekusi")

    # Simpan history
    trading_system.save_trade_history("fixed_results.csv")
    print("\n✅ Program selesai!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--stocks", type=int, default=2)

    args = parser.parse_args()

    run_fixed_mode(days=args.days, stocks=args.stocks)
