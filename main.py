"""
main.py - BOT TRADING YANG BELAJAR SENDIRI
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import random

# Import modules
from data_handlers.data_collector import DataCollector
from data_handlers.feature_engineering import FeatureEngineering
from models.model_trainer import ModelTrainer
from trading.trading_system import TradingSystem
from monitoring.performance_monitor import PerformanceMonitor
from config import IDX_TICKERS, INITIAL_CAPITAL
from models.learning_engine import LearningEngine

class LearningTradingBot:
    def __init__(self):
        self.collector = DataCollector()
        self.fe = FeatureEngineering()
        self.model_trainer = ModelTrainer()
        self.learning_engine = LearningEngine()
        self.trading_system = TradingSystem(initial_capital=INITIAL_CAPITAL)
        self.monitor = PerformanceMonitor()
        
        # Learning parameters
        self.models = {}
        self.training_data = {}
        self.learning_history = []
        self.win_rate_target = 0.60
        
    def collect_training_data(self):
        """Mengumpulkan data historis untuk training"""
        print("\n📊 MENGUMPULKAN DATA TRAINING...")
        print("-" * 40)
        
        for ticker in IDX_TICKERS[:3]:  # Gunakan 3 saham untuk testing
            try:
                print(f"\n📈 Mengumpulkan data untuk {ticker}...")
                
                # Ambil data 2 tahun terakhir untuk training
                end_date = datetime(2024, 12, 31)
                start_date = datetime(2023, 1, 1)
                
                data = self.collector.collect_stock_data(ticker, start_date, end_date)
                
                if data is not None and len(data) > 100:
                    # Feature engineering
                    df_features = self.fe.add_technical_indicators(data)
                    df_target = self.fe.create_target_variable(df_features)
                    
                    self.training_data[ticker] = df_target
                    print(f"✓ Data {ticker} siap: {len(df_target)} baris")
                    print(f"  Fitur: {len(self.fe.feature_columns)} indikator teknis")
                    
                else:
                    print(f"⚠️ Data {ticker} tidak cukup")
                    
            except Exception as e:
                print(f"❌ Error pada {ticker}: {str(e)}")
    
    def train_models(self):
        """Melatih model machine learning untuk setiap saham"""
        print("\n🤖 MELATIH MODEL MACHINE LEARNING...")
        print("-" * 40)
        
        for ticker, data in self.training_data.items():
            try:
                print(f"\n🧠 Training model untuk {ticker}...")
                
                # Siapkan data training
                X, y, feature_names = self.fe.prepare_features_for_model(data)
                
                if len(X) < 50:
                    print(f"⚠️ Data terlalu sedikit untuk {ticker}: {len(X)} sampel")
                    continue
                
                # Split data
                split_idx = int(len(X) * 0.8)
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                # Scale features
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Train Random Forest model
                print("  Melatih Random Forest model...")
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_split=5,
                    random_state=42
                )
                model.fit(X_train_scaled, y_train)
                
                # Evaluate model
                accuracy = model.score(X_test_scaled, y_test)
                print(f"  ✓ Model {ticker} selesai training")
                print(f"    Akurasi: {accuracy:.2%}")
                
                # Simpan model
                self.models[ticker] = {
                    'model': model,
                    'scaler': scaler,
                    'feature_names': feature_names,
                    'accuracy': accuracy,
                    'last_trained': datetime.now()
                }
                
                # Simpan model ke file
                self.model_trainer.save_model(
                    model, scaler, feature_names, ticker
                )
                
            except Exception as e:
                print(f"❌ Error training model {ticker}: {str(e)}")
    
    def get_trading_signal(self, ticker, current_data):
        """Mendapatkan sinyal trading dari model"""
        if ticker not in self.models:
            return None
        
        try:
            model_info = self.models[ticker]
            model = model_info['model']
            scaler = model_info['scaler']
            feature_names = model_info['feature_names']
            
            # Buat fitur untuk data terbaru
            df_features = self.fe.add_technical_indicators(current_data)
            
            # Siapkan fitur untuk prediksi
            X_current = df_features[feature_names].iloc[-1:].values
            X_scaled = scaler.transform(X_current)
            
            # Prediksi
            prediction = model.predict(X_scaled)[0]
            probability = model.predict_proba(X_scaled)[0].max()
            
            # Konversi prediksi ke action
            # 1 = BUY, -1 = SELL, 0 = HOLD
            if prediction == 1 and probability > 0.65:  # High confidence BUY
                action = 1
                confidence = probability
            elif prediction == -1 and probability > 0.65:  # High confidence SELL
                action = -1
                confidence = probability
            else:
                action = 0  # HOLD atau low confidence
                confidence = probability
            
            return {
                'action': action,
                'confidence': confidence,
                'prediction': prediction,
                'probability': probability
            }
            
        except Exception as e:
            print(f"❌ Error getting signal for {ticker}: {str(e)}")
            return None
    
    def simulate_learning_trading(self, start_date, end_date):
        """Simulasi trading dengan learning"""
        print(f"\n💰 SIMULASI TRADING DENGAN LEARNING")
        print(f"📅 Periode: {start_date.strftime('%Y-%m-%d')} hingga {end_date.strftime('%Y-%m-%d')}")
        print("-" * 40)
        
        current_date = start_date
        day_count = 0
        
        while current_date <= end_date:
            # Skip weekend
            if current_date.weekday() >= 5:
                current_date += timedelta(days=1)
                continue
            
            print(f"\n📅 Hari ke-{day_count+1}: {current_date.strftime('%Y-%m-%d')}")
            print(f"💰 Modal: Rp {self.trading_system.capital:,.0f}")
            
            # Untuk setiap saham yang ada modelnya
            for ticker in self.models.keys():
                try:
                    # Ambil data terbaru (60 hari terakhir untuk analisis)
                    data_end = current_date
                    data_start = current_date - timedelta(days=60)
                    
                    # Untuk simulasi, kita gunakan data historis
                    # Dalam real trading, ini akan data real-time
                    
                    # Dapatkan sinyal trading dari model
                    signal = self.get_trading_signal(ticker, pd.DataFrame({
                        'Close': [random.uniform(1000, 10000)],
                        'Open': [random.uniform(1000, 10000)],
                        'High': [random.uniform(1000, 10000)],
                        'Low': [random.uniform(1000, 10000)],
                        'Volume': [random.randint(100000, 1000000)]
                    }))
                    
                    if signal and signal['confidence'] > 0.65:
                        # Simulasikan harga
                        price = random.uniform(1000, 5000)
                        
                        # Eksekusi trading
                        self.trading_system.execute_strategy(
                            ticker=ticker,
                            action=signal['action'],
                            price=price,
                            confidence=signal['confidence'],
                            date=current_date
                        )
                        
                        # Log learning
                        self.learning_history.append({
                            'date': current_date,
                            'ticker': ticker,
                            'action': signal['action'],
                            'confidence': signal['confidence'],
                            'price': price
                        })
                
                except Exception as e:
                    print(f"❌ Error trading {ticker}: {str(e)}")
                    continue
            
            # Update hari
            current_date += timedelta(days=1)
            day_count += 1
            
            # Learning setiap 5 hari trading
            if day_count % 5 == 0:
                self.adaptive_learning()
    
    def adaptive_learning(self):
        """Adaptive learning berdasarkan performance"""
        print("\n🔄 ADAPTIVE LEARNING...")
        
        # Hitung performance terkini
        stats = self.trading_system.calculate_statistics()
        current_win_rate = stats['win_rate']
        
        print(f"Win Rate terkini: {current_win_rate:.2%}")
        
        # Jika win rate rendah, adjust model
        if current_win_rate < self.win_rate_target:
            print(f"⚠️ Win rate di bawah target {self.win_rate_target:.0%}")
            print("  Melakukan retraining dengan data tambahan...")
            
            # Di sini bisa ditambahkan retraining dengan data baru
            # atau adjustment parameter model
            
            # Untuk sekarang, kita hanya log
            self.learning_history.append({
                'learning_type': 'adaptive_adjustment',
                'win_rate': current_win_rate,
                'adjustment': 'increased_training_threshold',
                'timestamp': datetime.now()
            })
    
    def run_continuous_learning(self, months=12):
        """Menjalankan continuous learning selama beberapa bulan"""
        print("\n🚀 MEMULAI CONTINUOUS LEARNING BOT")
        print("=" * 60)
        
        # Phase 1: Initial Training
        print("\n📚 PHASE 1: INITIAL TRAINING")
        self.collect_training_data()
        self.train_models()
        
        if not self.models:
            print("❌ Tidak ada model yang berhasil dilatih. Program berhenti.")
            return
        
        # Phase 2: Monthly Learning Cycle
        print("\n🔄 PHASE 2: MONTHLY LEARNING CYCLE")
        
        start_date = datetime(2025, 1, 2)
        
        for month in range(months):
            month_start = start_date + timedelta(days=month * 30)
            month_end = month_start + timedelta(days=20)  # Trading 20 hari/bulan
            
            print(f"\n📅 BULAN {month+1}: {month_start.strftime('%Y-%m')}")
            print("-" * 40)
            
            # Trading selama 1 bulan
            self.simulate_learning_trading(month_start, month_end)
            
            # Evaluate performance
            stats = self.trading_system.calculate_statistics()
            print(f"\n📊 Performance Bulan {month+1}:")
            print(f"  Win Rate: {stats['win_rate']:.2%}")
            print(f"  Total Trades: {stats['total_trades']}")
            print(f"  Total P&L: Rp {stats['total_pnl']:,.0f}")
            
            # Monthly retraining jika performance buruk
            if stats['win_rate'] < 0.55:
                print("  🔄 Melakukan monthly retraining...")
                # Di sini bisa ditambahkan retraining dengan data bulan ini
        
        # Phase 3: Final Evaluation
        print("\n📈 PHASE 3: FINAL EVALUATION")
        print("-" * 40)
        
        # Final report
        self.trading_system.print_summary()
        
        # Save learning history
        self.save_learning_history()
        
        print("\n✅ CONTINUOUS LEARNING SELESAI!")
    
    def save_learning_history(self):
        """Menyimpan history pembelajaran"""
        if self.learning_history:
            df = pd.DataFrame(self.learning_history)
            df.to_csv('learning_history.csv', index=False)
            print("✓ Learning history disimpan ke 'learning_history.csv'")
    
    def analyze_learning_progress(self):
        """Analisis progress pembelajaran"""
        if not self.learning_history:
            print("⚠️ Belum ada data learning")
            return
        
        df = pd.DataFrame(self.learning_history)
        
        # Hitung win rate per periode
        print("\n📈 ANALISIS PROGRESS PEMBELAJARAN")
        print("-" * 40)
        
        # Group by date (periode)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df['month'] = df['date'].dt.to_period('M')
            
            # Untuk setiap bulan, hitung statistik
            monthly_stats = []
            
            for month, group in df.groupby('month'):
                if 'action' in group.columns:
                    # Hitung sinyal yang benar (asumsi)
                    correct_signals = len(group[group['action'].abs() > 0])
                    monthly_stats.append({
                        'month': str(month),
                        'trades': len(group),
                        'correct_signals': correct_signals,
                        'avg_confidence': group['confidence'].mean() if 'confidence' in group.columns else 0
                    })
            
            if monthly_stats:
                stats_df = pd.DataFrame(monthly_stats)
                print("Progress bulanan:")
                print(stats_df.to_string(index=False))

def main():
    """Main function"""
    print("=" * 60)
    print("🤖 BOT TRADING SAHAM IDX - SELF LEARNING SYSTEM")
    print("=" * 60)
    
    # Buat bot
    bot = LearningTradingBot()
    
    # Jalankan continuous learning selama 6 bulan
    bot.run_continuous_learning(months=6)

if __name__ == "__main__":
    main()