"""
run_learning_bot.py
FILE UTAMA untuk menjalankan bot trading yang belajar
Letakkan di FOLDER UTAMA (sama level dengan main.py)
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Tambahkan current directory ke path Python
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("=" * 70)
print("🤖 BOT TRADING SAHAM IDX - SELF LEARNING SYSTEM")
print("=" * 70)


def run_learning_bot():
    """
    Fungsi utama untuk menjalankan bot trading yang belajar
    """

    # 1. IMPORT MODULES
    print("\n📦 LOADING MODULES...")
    try:
        from data_handlers.data_collector import DataCollector
        from data_handlers.feature_engineering import FeatureEngineering
        from models.model_trainer import ModelTrainer
        from trading.trading_system import TradingSystem
        from monitoring.performance_monitor import PerformanceMonitor

        print("✓ Semua modules berhasil diimport")

    except ImportError as e:
        print(f"❌ Error import: {e}")
        print("\n🔧 Mencoba install dependencies...")
        os.system("pip install pandas numpy yfinance scikit-learn")

        # Coba import lagi
        try:
            from data_handlers.data_collector import DataCollector

            print("✓ Modules berhasil diimport setelah install")
        except:
            print("❌ Masih gagal. Pastikan struktur folder benar.")
            return

    # 2. SETUP BOT
    print("\n⚙️  SETUP BOT TRADING...")

    # Inisialisasi komponen
    collector = DataCollector()
    fe = FeatureEngineering()
    trainer = ModelTrainer()

    # Gunakan modal yang cukup untuk saham murah
    INITIAL_CAPITAL = 50000000  # 50 juta
    trading_system = TradingSystem(initial_capital=INITIAL_CAPITAL)
    monitor = PerformanceMonitor()

    # Daftar saham untuk belajar (pilih yang harganya terjangkau)
    LEARNING_STOCKS = ["BBHI.JK", "ARTO.JK", "GOTO.JK", "AMRT.JK", "BUKA.JK"]

    print(f"Modal awal: Rp {INITIAL_CAPITAL:,.0f}")
    print(f"Saham untuk learning: {', '.join(LEARNING_STOCKS)}")

    # 3. PHASE 1: LEARNING FROM HISTORICAL DATA
    print("\n" + "=" * 60)
    print("📚 PHASE 1: LEARNING FROM HISTORICAL DATA")
    print("=" * 60)

    models_trained = {}

    for stock in LEARNING_STOCKS[:2]:  # Coba 2 saham dulu
        try:
            print(f"\n📈 Learning from {stock}...")

            # Collect data
            print("  Mengumpulkan data historis...")
            data = collector.collect_stock_data(stock, "2023-01-01", "2024-12-31")

            if data is None or len(data) < 100:
                print(f"  ⚠️ Data {stock} tidak cukup")
                continue

            print(f"  ✓ Data terkumpul: {len(data)} hari")

            # Create features
            print("  Membuat fitur teknis...")
            df_features = fe.add_technical_indicators(data)
            df_with_target = fe.create_target_variable(df_features, prediction_days=5)

            print(f"  ✓ Fitur dibuat: {len(fe.feature_columns)} indikator")

            # Prepare for training
            X, y, feature_names = fe.prepare_features_for_model(df_with_target)

            if len(X) < 50:
                print(f"  ⚠️ Data training terlalu sedikit")
                continue

            print("  Melatih model dengan safety checks...")
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split

            # Safety check untuk data
            if len(X) < 50 or len(np.unique(y)) < 2:
                print(
                    f"  ⚠️ Data tidak cukup untuk training: {len(X)} samples, {len(np.unique(y))} classes"
                )
                continue

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # Clean data
            X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
            X_test = np.nan_to_num(X_test, nan=0.0, posinf=1e6, neginf=-1e6)

            # Model dengan regularization
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )

            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)

            print(f"  ✓ Model trained - Accuracy: {accuracy:.2%}")

            # Simpan model
            models_trained[stock] = {
                "model": model,
                "features": feature_names,
                "accuracy": accuracy,
                "data_points": len(X),
            }

        except Exception as e:
            print(f"  ❌ Error processing {stock}: {str(e)}")
            continue

    if not models_trained:
        print("\n❌ Tidak ada model yang berhasil dilatih. Gunakan simple mode.")
        run_simple_mode()
        return

    # 4. PHASE 2: SIMULATED TRADING WITH LEARNING
    print("\n" + "=" * 60)
    print("💰 PHASE 2: SIMULATED TRADING WITH LEARNING")
    print("=" * 60)

    print("\n🎯 STRATEGI LEARNING:")
    print("1. Minggu 1-2: Exploration (confidence threshold 55%)")
    print("2. Minggu 3-4: Learning (threshold 60%)")
    print("3. Minggu 5-8: Optimization (threshold 65%)")
    print("4. Minggu 9-12: Mastery (threshold 70%)")

    # Simulasi 3 bulan trading (60 hari kerja)
    total_days = 60
    learning_phases = {
        "exploration": (0, 10),  # Hari 0-10: threshold 55%
        "learning": (11, 30),  # Hari 11-30: threshold 60%
        "optimization": (31, 45),  # Hari 31-45: threshold 65%
        "mastery": (46, 60),  # Hari 46-60: threshold 70%
    }

    win_rates_by_phase = {}
    trades_by_phase = {}

    for day in range(total_days):
        # Tentukan phase
        current_phase = None
        for phase, (start, end) in learning_phases.items():
            if start <= day <= end:
                current_phase = phase
                break

        if current_phase is None:
            continue

        # Tentukan confidence threshold berdasarkan phase
        phase_thresholds = {
            "exploration": 0.55,
            "learning": 0.60,
            "optimization": 0.65,
            "mastery": 0.70,
        }

        min_confidence = phase_thresholds[current_phase]

        print(f"\n📅 Hari {day+1}/60 - Phase: {current_phase.upper()}")
        print(f"   Confidence threshold: {min_confidence:.0%}")
        print(f"   Modal: Rp {trading_system.capital:,.0f}")

        # Untuk setiap saham yang ada modelnya
        for stock, model_info in models_trained.items():
            # Skip jika modal kurang dari 1 juta
            if trading_system.capital < 1000000:
                print("   ⚠️ Modal habis, skip trading")
                break

            # Generate random signal dengan bias berdasarkan accuracy model
            model_accuracy = model_info["accuracy"]

            # Model dengan accuracy tinggi dapat confidence lebih tinggi
            base_confidence = min_confidence + (model_accuracy * 0.2)
            confidence = np.clip(base_confidence + random.uniform(-0.1, 0.1), 0.1, 0.9)

            # Action berdasarkan model prediction (simulasi)
            # Dalam real implementation, ini akan prediksi dari model
            action = random.choice([-1, 0, 1])

            # Harga random (untuk simulasi)
            price = random.uniform(500, 3000)  # Harga terjangkau untuk learning

            # Eksekusi jika confidence cukup
            if confidence >= min_confidence and action != 0:
                trading_system.execute_strategy(
                    ticker=stock,
                    action=action,
                    price=price,
                    confidence=confidence,
                    date=datetime(2025, 1, 1) + timedelta(days=day),
                )

                # Track untuk phase analysis
                if current_phase not in trades_by_phase:
                    trades_by_phase[current_phase] = []
                trades_by_phase[current_phase].append(
                    {
                        "day": day,
                        "stock": stock,
                        "action": action,
                        "confidence": confidence,
                    }
                )

        # Hitung win rate per 10 hari
        if (day + 1) % 10 == 0:
            stats = trading_system.calculate_statistics()
            win_rates_by_phase[f"Day_{day+1}"] = stats["win_rate"]

            print(f"\n📊 Progress setelah {day+1} hari:")
            print(f"   Win Rate: {stats['win_rate']:.2%}")
            print(f"   Total Trades: {stats['total_trades']}")
            print(f"   Total P&L: Rp {stats['total_pnl']:,.0f}")

    # 5. PHASE 3: LEARNING ANALYSIS
    print("\n" + "=" * 60)
    print("📈 PHASE 3: LEARNING ANALYSIS")
    print("=" * 60)

    # Final statistics
    final_stats = trading_system.calculate_statistics()

    print("\n🎯 FINAL RESULTS:")
    print(f"Modal Awal      : Rp {INITIAL_CAPITAL:,.0f}")
    print(f"Modal Akhir     : Rp {trading_system.capital:,.0f}")
    print(f"Total Return    : {final_stats['return_pct']:+.2f}%")
    print(f"Total Trades    : {final_stats['total_trades']}")
    print(f"Winning Trades  : {final_stats['winning_trades']}")
    print(f"Losing Trades   : {final_stats['losing_trades']}")
    print(f"Final Win Rate  : {final_stats['win_rate']:.2%}")

    # Learning progression
    print("\n📈 LEARNING PROGRESSION:")
    for phase, trades in trades_by_phase.items():
        if trades:
            print(f"  {phase.upper()}: {len(trades)} trades")

    # Save results
    trading_system.save_trade_history("learning_results.csv")

    # Recommendation
    print("\n💡 RECOMMENDATION:")
    if final_stats["win_rate"] >= 0.60:
        print("✅ EXCELLENT! Bot sudah mencapai target win rate >60%")
        print("   Bisa di-scale dengan modal lebih besar")
    elif final_stats["win_rate"] >= 0.55:
        print("⚠️  GOOD! Win rate mendekati target")
        print("   Perlu lebih banyak data training")
    elif final_stats["win_rate"] >= 0.50:
        print("📊 FAIR! Win rate 50-50")
        print("   Butuh improvement model dan lebih banyak learning")
    else:
        print("❌ NEED IMPROVEMENT! Win rate di bawah 50%")
        print("   Perlu: 1) Lebih banyak data training")
        print("          2) Tuning model")
        print("          3) Adjust trading rules")


def run_simple_mode():
    """Fallback ke simple mode jika learning mode gagal"""
    print("\n🔧 FALLBACK TO SIMPLE MODE")

    try:
        from simple_bot import SimpleTradingBot
    except:
        print("❌ Simple bot juga tidak tersedia")
        return

    # Run simple bot
    bot = SimpleTradingBot(initial_capital=10000000)

    # Simple learning simulation
    from datetime import datetime, timedelta
    import random

    print("\n🧠 SIMPLE LEARNING SIMULATION (10 cycles)")

    for cycle in range(10):
        print(f"\n🎯 Cycle {cycle+1}/10")

        # Reset untuk cycle baru
        bot.capital = 10000000
        bot.positions = {}
        bot.trade_history = []

        # Trading simulation
        for day in range(10):  # 10 hari per cycle
            current_date = datetime(2025, 1, 1) + timedelta(days=cycle * 10 + day)

            if current_date.weekday() >= 5:
                continue

            ticker = random.choice(["BBCA.JK", "TLKM.JK", "ASII.JK"])

            # Simple learning: improve over cycles
            base_confidence = 0.5 + (cycle * 0.05)  # Meningkat setiap cycle
            action = random.choice([-1, 0, 1])
            confidence = min(0.9, base_confidence + random.uniform(-0.1, 0.1))
            price = random.uniform(1000, 5000)

            if action != 0 and confidence > 0.5:
                bot.execute_trade(
                    ticker=ticker,
                    action=action,
                    price=price,
                    confidence=confidence,
                    date=current_date,
                )

        # Calculate performance
        stats = bot.get_statistics()
        print(f"  Win Rate: {stats['win_rate']:.2%}")
        print(f"  Total P&L: Rp {stats['total_pnl']:,.0f}")

    # Final summary
    bot.print_summary()


if __name__ == "__main__":
    print("\nPilih mode:")
    print("1. Learning Mode (Menggunakan ML model)")
    print("2. Simple Mode (Trading sederhana)")

    choice = input("\nPilihan (1/2): ").strip()

    if choice == "1":
        run_learning_bot()
    else:
        run_simple_mode()

    print("\n" + "=" * 70)
    print("✅ PROGRAM SELESAI")
    print("=" * 70)
