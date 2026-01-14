"""
Self-Learning Trading Model dengan Reinforcement Learning
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings

warnings.filterwarnings("ignore")


class SelfLearningTradingModel:
    def __init__(self, initial_capital=1000000):
        self.initial_capital = initial_capital
        self.models = {}
        self.scalers = {}
        self.training_data = []
        self.performance_history = []
        self.win_rate_target = 0.60
        self.min_confidence = 0.65

        # Inisialisasi model
        self._initialize_models()

    def _initialize_models(self):
        """Inisialisasi ensemble model"""
        # Model utama untuk sinyal trading
        self.models["random_forest"] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
        )

        # Model boosting untuk konfirmasi
        self.models["xgboost"] = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42
        )

        # Model untuk risk assessment
        self.models["gradient_boosting"] = GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        )

        # Scaler untuk setiap model
        for model_name in self.models.keys():
            self.scalers[model_name] = StandardScaler()

    def create_features(self, data):
        """Membuat fitur teknikal untuk model - HANDLE CASE SENSITIVE"""
        df = data.copy()

        # NORMALIZE COLUMN NAMES - handle both uppercase and lowercase
        df.columns = df.columns.str.lower()

        # Ensure required columns exist
        required_cols = ["close", "open", "high", "low", "volume"]
        for col in required_cols:
            if col not in df.columns:
                # Try to find with different case
                possible_names = [c for c in df.columns if c.lower() == col]
                if possible_names:
                    df.rename(columns={possible_names[0]: col}, inplace=True)
                else:
                    print(
                        f"⚠️ Warning: Column '{col}' not found in data. Available: {list(df.columns)}"
                    )
                    # Create dummy column if not found
                    df[col] = 0

        # Now proceed with lowercase column names
        df["returns"] = df["close"].pct_change()
        df["high_low_ratio"] = df["high"] / df["low"]
        df["close_open_ratio"] = df["close"] / df["open"]

        # Volume features
        df["volume_ma"] = df["volume"].rolling(window=5).mean()
        df["volume_ratio"] = df["volume"] / df["volume_ma"]

        # Trend indicators
        df["ma5"] = df["close"].rolling(window=5).mean()
        df["ma20"] = df["close"].rolling(window=20).mean()
        df["ma50"] = df["close"].rolling(window=50).mean()
        df["ma_diff"] = (df["ma5"] - df["ma20"]) / df["ma20"]

        # Momentum indicators
        df["rsi"] = self._calculate_rsi(df["close"], period=14)
        df["macd"], df["macd_signal"] = self._calculate_macd(df["close"])
        df["stoch_k"], df["stoch_d"] = self._calculate_stochastic(df, period=14)

        # Volatility indicators
        df["atr"] = self._calculate_atr(df, period=14)
        df["bb_upper"], df["bb_lower"] = self._calculate_bollinger_bands(df["close"])
        df["bb_position"] = (df["close"] - df["bb_lower"]) / (
            df["bb_upper"] - df["bb_lower"]
        )

        # Support Resistance
        df["resistance"] = df["high"].rolling(window=20).max()
        df["support"] = df["low"].rolling(window=20).min()
        df["sr_distance"] = (df["close"] - df["support"]) / (
            df["resistance"] - df["support"]
        )

        # Market condition
        df["trend_strength"] = abs(df["ma5"] - df["ma20"]) / df["atr"]
        df["volatility_ratio"] = df["atr"] / df["close"]

        # Target variable: apakah harga naik 2% dalam 5 candle berikutnya
        df["target"] = (df["close"].shift(-5) > df["close"] * 1.02).astype(int)

        # Fill NaN values
        df = df.fillna(method="ffill").fillna(0)

        return df

    def _calculate_rsi(self, prices, period=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _calculate_macd(self, prices):
        """Calculate MACD"""
        exp1 = prices.ewm(span=12, adjust=False).mean()
        exp2 = prices.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd, signal

    def _calculate_stochastic(self, df, period=14):
        """Calculate Stochastic Oscillator"""
        low_min = df["low"].rolling(window=period).min()
        high_max = df["high"].rolling(window=period).max()
        stoch_k = 100 * ((df["close"] - low_min) / (high_max - low_min))
        stoch_d = stoch_k.rolling(window=3).mean()
        return stoch_k, stoch_d

    def _calculate_atr(self, df, period=14):
        """Calculate Average True Range"""
        high_low = df["high"] - df["low"]
        high_close = abs(df["high"] - df["close"].shift())
        low_close = abs(df["low"] - df["close"].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        atr = true_range.rolling(window=period).mean()
        return atr

    def _calculate_bollinger_bands(self, prices, period=20, std_dev=2):
        """Calculate Bollinger Bands"""
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band, lower_band

    def learn_from_trade(self, trade_data):
        """Belajar dari setiap trade yang dieksekusi"""
        self.training_data.append(trade_data)

        if len(self.training_data) >= 10:  # Retrain setelah 10 trades
            self.retrain_models()

    def retrain_models(self):
        """Retrain semua model dengan data baru"""
        if len(self.training_data) < 20:
            return

        df = pd.DataFrame(self.training_data)

        # Features dan target
        feature_cols = [
            "rsi",
            "macd",
            "stoch_k",
            "atr",
            "bb_position",
            "volume_ratio",
            "ma_diff",
            "trend_strength",
            "sr_distance",
        ]

        X = df[feature_cols]
        y = df["profit"] > 0  # Target: apakah trade profitable

        if len(y.unique()) < 2:
            return  # Tidak cukup variasi dalam data

        # Train setiap model
        for model_name, model in self.models.items():
            try:
                # Scale features
                X_scaled = self.scalers[model_name].fit_transform(X)
                model.fit(X_scaled, y)
                print(f"Model {model_name} retrained dengan {len(df)} samples")
            except Exception as e:
                print(f"Error training {model_name}: {e}")

    def predict_signal(self, current_features):
        """Memprediksi sinyal trading dengan ensemble voting"""
        predictions = []
        confidences = []

        for model_name, model in self.models.items():
            try:
                # Scale features
                X_scaled = self.scalers[model_name].transform([current_features])
                pred = model.predict(X_scaled)[0]
                proba = model.predict_proba(X_scaled)[0]

                predictions.append(pred)
                confidences.append(max(proba))
            except:
                predictions.append(0)
                confidences.append(0)

        # Ensemble voting dengan confidence weighted
        positive_votes = sum(p * c for p, c in zip(predictions, confidences))
        total_confidence = sum(confidences)

        if total_confidence > 0:
            confidence_score = positive_votes / total_confidence
        else:
            confidence_score = 0

        # Hanya return signal jika confidence > threshold
        if confidence_score > self.min_confidence:
            signal_strength = min(confidence_score * 2, 1.0)
            return 1, confidence_score, signal_strength
        else:
            return 0, confidence_score, 0

    def optimize_parameters(self):
        """Optimasi parameter berdasarkan performance history"""
        if len(self.performance_history) < 30:
            return

        recent_perf = pd.DataFrame(self.performance_history[-30:])
        current_win_rate = recent_perf["profit"].mean()

        # Adjust parameters berdasarkan performance
        if current_win_rate < self.win_rate_target:
            # Kurangi risk, tingkatkan selektivitas
            self.min_confidence += 0.01
            print(
                f"Win rate rendah ({current_win_rate:.2%}), meningkatkan confidence threshold ke {self.min_confidence:.2f}"
            )
        elif current_win_rate > self.win_rate_target + 0.05:
            # Tingkatkan exposure
            self.min_confidence = max(0.55, self.min_confidence - 0.005)
            print(
                f"Win rate tinggi ({current_win_rate:.2%}), menurunkan confidence threshold ke {self.min_confidence:.2f}"
            )

    def save_models(self, path="models/saved_models/"):
        """Save trained models"""
        import os

        os.makedirs(path, exist_ok=True)

        for model_name, model in self.models.items():
            joblib.dump(model, f"{path}{model_name}.pkl")
            joblib.dump(self.scalers[model_name], f"{path}{model_name}_scaler.pkl")

        print(f"Models saved to {path}")

    def load_models(self, path="models/saved_models/"):
        """Load trained models"""
        import os

        if not os.path.exists(path):
            print(f"Path {path} tidak ditemukan")
            return

        for model_name in self.models.keys():
            model_path = f"{path}{model_name}.pkl"
            scaler_path = f"{path}{model_name}_scaler.pkl"

            if os.path.exists(model_path):
                self.models[model_name] = joblib.load(model_path)
                self.scalers[model_name] = joblib.load(scaler_path)
                print(f"Model {model_name} loaded")
