"""
feature_engineering.py - VERSI DIPERBAIKI dengan handling numeric stability
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")


class FeatureEngineering:
    def __init__(self):
        self.feature_columns = []

    def add_technical_indicators(self, data, use_ta_lib=True):
        """
        Menambahkan indikator teknis dengan handling numeric stability
        """
        df = data.copy()

        # Normalize column names to lowercase
        df.columns = [col.lower() for col in df.columns]

        # Ensure required columns exist
        required_cols = ["open", "high", "low", "close", "volume"]
        for col in required_cols:
            if col not in df.columns:
                # If not found, try to find with different case
                possible_names = [c for c in df.columns if c.lower() == col]
                if possible_names:
                    df.rename(columns={possible_names[0]: col}, inplace=True)
                else:
                    # If still not found, create a dummy column
                    df[col] = 1.0  # Use 1.0 to avoid division by zero

        # Replace zeros in volume with a small number to avoid division by zero
        if "volume" in df.columns:
            df["volume"] = df["volume"].replace(0, 1.0)

        # Calculate returns with safety
        df["returns"] = df["close"].pct_change()
        df["returns"].replace([np.inf, -np.inf], 0.0, inplace=True)

        # Calculate high/low ratio safely
        df["high_low_ratio"] = np.where(df["low"] != 0, df["high"] / df["low"], 1.0)

        # Calculate close/open ratio safely
        df["close_open_ratio"] = np.where(
            df["open"] != 0, df["close"] / df["open"], 1.0
        )

        # Moving averages
        df["ma5"] = df["close"].rolling(window=5).mean()
        df["ma20"] = df["close"].rolling(window=20).mean()
        df["ma50"] = df["close"].rolling(window=50).mean()

        # MA difference safely
        df["ma_diff"] = np.where(
            df["ma20"] != 0, (df["ma5"] - df["ma20"]) / df["ma20"], 0.0
        )

        # Volume features
        df["volume_ma"] = df["volume"].rolling(window=5).mean()
        df["volume_ratio"] = np.where(
            df["volume_ma"] != 0, df["volume"] / df["volume_ma"], 1.0
        )

        # RSI
        df["rsi"] = self._calculate_rsi(df["close"], period=14)

        # MACD
        df["macd"], df["macd_signal"] = self._calculate_macd(df["close"])

        # Stochastic
        df["stoch_k"], df["stoch_d"] = self._calculate_stochastic(df, period=14)

        # ATR
        df["atr"] = self._calculate_atr(df, period=14)

        # Bollinger Bands
        df["bb_upper"], df["bb_lower"] = self._calculate_bollinger_bands(df["close"])
        # Bollinger Band position safely
        bb_range = df["bb_upper"] - df["bb_lower"]
        df["bb_position"] = np.where(
            bb_range != 0, (df["close"] - df["bb_lower"]) / bb_range, 0.5
        )

        # Support and Resistance
        df["resistance"] = df["high"].rolling(window=20).max()
        df["support"] = df["low"].rolling(window=20).min()
        sr_range = df["resistance"] - df["support"]
        df["sr_distance"] = np.where(
            sr_range != 0, (df["close"] - df["support"]) / sr_range, 0.5
        )

        # Trend strength
        df["trend_strength"] = np.where(
            df["atr"] != 0, abs(df["ma5"] - df["ma20"]) / df["atr"], 0.0
        )

        # Volatility ratio
        df["volatility_ratio"] = np.where(
            df["close"] != 0, df["atr"] / df["close"], 0.0
        )

        # Fill NaN values
        df = df.fillna(method="ffill").fillna(0.0)

        # Replace any remaining infinity or large values
        df = df.replace([np.inf, -np.inf], 0.0)

        # Clip extreme values (optional, but can help)
        for col in df.select_dtypes(include=[np.number]).columns:
            # Skip if all values are the same
            if df[col].std() == 0:
                continue
            # Clip to 3 standard deviations
            mean = df[col].mean()
            std = df[col].std()
            if std > 0:
                df[col] = np.clip(df[col], mean - 3 * std, mean + 3 * std)

        return df

    def _safe_pct_change(self, series):
        """Safe percentage change dengan handling zeros"""
        pct = series.pct_change()
        # Replace inf dengan NaN
        pct.replace([np.inf, -np.inf], np.nan, inplace=True)
        return pct.fillna(0)

    def _safe_rolling_mean(self, series, window):
        """Safe rolling mean dengan min_periods"""
        return series.rolling(window=window, min_periods=1).mean()

    def _safe_rolling_std(self, series, window):
        """Safe rolling std dengan min_periods dan handling NaN"""
        std = series.rolling(window=window, min_periods=1).std()
        return std.fillna(0)

    def _safe_ratio(self, numerator, denominator):
        """Safe ratio dengan handling division by zero"""
        return np.where(
            denominator != 0,
            numerator / denominator,
            np.where(numerator != 0, np.sign(numerator) * 1e6, 0),
        )

    def _safe_ratio_diff(self, a, b):
        """Safe ratio difference (a-b)/b"""
        return np.where(b != 0, (a - b) / b, np.where(a != 0, np.sign(a) * 1e6, 0))

    def _calculate_simple_rsi(self, prices, period=14):
        """Calculate RSI dengan handling numeric stability"""
        delta = prices.diff()

        # Separate gains and losses
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Calculate average gain and loss
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()

        # Calculate RS dengan handling division by zero
        rs = np.where(
            avg_loss != 0, avg_gain / avg_loss, np.where(avg_gain != 0, 1e6, 1)
        )

        # Calculate RSI
        rsi = 100 - (100 / (1 + rs))

        return rsi.fillna(50)  # Fill NaN dengan neutral RSI 50

    # Tambahkan method ini dalam class FeatureEngineering, setelah _calculate_simple_rsi

    def _calculate_rsi(self, prices, period=14):
        """Calculate Relative Strength Index (RSI)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, 1)  # Hindari pembagian dengan nol
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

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
        stoch_k = 100 * ((df["close"] - low_min) / (high_max - low_min).replace(0, 1))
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
        return atr.fillna(0)

    def _calculate_bollinger_bands(self, prices, period=20, std_dev=2):
        """Calculate Bollinger Bands"""
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band, lower_band

    def create_target_variable(self, df_features, prediction_days=5):
        """
        Membuat target variable untuk prediksi

        Parameters:
        -----------
        df_features : pd.DataFrame
            Data dengan fitur-fitur
        prediction_days : int
            Jumlah hari ke depan untuk prediksi

        Returns:
        --------
        pd.DataFrame
            Data dengan target variable
        """
        df = df_features.copy()

        if "close" not in df.columns:
            print("⚠️ Kolom 'close' tidak ditemukan")
            return df

        # Target 1: Binary classification (naik/turun)
        future_price = df["close"].shift(-prediction_days)
        current_price = df["close"]

        # Calculate return dengan handling
        future_return = np.where(
            current_price > 0, (future_price - current_price) / current_price, 0
        )

        # Binary target: 1 jika naik > 2%, 0 jika tidak
        df["target_binary"] = (future_return > 0.02).astype(int)

        # Multi-class target: 1 (buy), -1 (sell), 0 (hold)
        df["target_multi"] = 0  # default: hold
        df.loc[future_return > 0.03, "target_multi"] = 1  # strong buy
        df.loc[future_return < -0.03, "target_multi"] = -1  # strong sell

        # Remove last prediction_days rows (tidak punya future data)
        df = df.iloc[:-prediction_days]

        # Count target distribution
        binary_counts = df["target_binary"].value_counts()
        multi_counts = df["target_multi"].value_counts()

        print(f"✓ Target variable dibuat:")
        print(f"  - Binary: {dict(binary_counts)}")
        print(f"  - Multi: {dict(multi_counts)}")
        print(f"  - Data points: {len(df)}")

        return df

    def prepare_features_for_model(self, df_with_target, target_type="binary"):
        """
        Mempersiapkan data untuk model machine learning

        Parameters:
        -----------
        df_with_target : pd.DataFrame
            Data dengan target variable
        target_type : str
            'binary' atau 'multi'

        Returns:
        --------
        tuple
            X, y, feature_names
        """
        df = df_with_target.copy()

        # Pilih target column
        if target_type == "binary":
            target_col = "target_binary"
        else:
            target_col = "target_multi"

        if target_col not in df.columns:
            print(f"⚠️ Kolom target '{target_col}' tidak ditemukan")
            return None, None, None

        # Pisahkan features dan target
        price_cols = ["open", "high", "low", "close", "volume"]
        target_cols = ["target_binary", "target_multi"]

        # Feature columns adalah semua kolom kecuali price cols dan target cols
        feature_cols = [
            col for col in df.columns if col not in price_cols + target_cols
        ]

        X = df[feature_cols].values
        y = df[target_col].values

        # Clean X: remove NaN, inf, extreme values
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

        # Standardize features (z-score normalization)
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Clip extreme values setelah scaling
        X_scaled = np.clip(X_scaled, -5, 5)  # Clip pada ±5 standard deviations

        print(f"✓ Data siap untuk model:")
        print(f"  - Samples: {len(X_scaled)}")
        print(f"  - Features: {len(feature_cols)}")
        print(f"  - Target: {target_type} ({len(np.unique(y))} classes)")
        print(f"  - X range: [{X_scaled.min():.2f}, {X_scaled.max():.2f}]")

        return X_scaled, y, feature_cols
