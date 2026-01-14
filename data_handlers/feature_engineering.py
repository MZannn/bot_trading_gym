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

        Parameters:
        -----------
        data : pd.DataFrame
            Data harga saham dengan kolom: ['Open', 'High', 'Low', 'Close', 'Volume']
        use_ta_lib : bool
            Gunakan TA-Lib jika tersedia

        Returns:
        --------
        pd.DataFrame
            Data dengan indikator teknis
        """
        df = data.copy()

        # Normalize column names
        df.columns = [col.lower() for col in df.columns]

        # Ensure required columns exist
        required_cols = ["open", "high", "low", "close", "volume"]
        for col in required_cols:
            if col not in df.columns:
                print(f"⚠️ Warning: Column '{col}' not found. Using 0.")
                df[col] = 0

        # Replace zeros in volume dengan nilai kecil untuk hindari division by zero
        if "volume" in df.columns:
            df["volume"] = df["volume"].replace(0, 1)

        # 1. Price-based features dengan SAFE DIVISION
        df["returns"] = self._safe_pct_change(df["close"])

        # Avoid division by zero
        df["high_low_ratio"] = np.where(
            df["low"] > 0, df["high"] / df["low"].replace(0, 1), 1.0
        )

        df["close_open_ratio"] = np.where(
            df["open"] > 0, df["close"] / df["open"].replace(0, 1), 1.0
        )

        # 2. Moving Averages dengan window yang valid
        df["ma5"] = self._safe_rolling_mean(df["close"], window=5)
        df["ma10"] = self._safe_rolling_mean(df["close"], window=10)
        df["ma20"] = self._safe_rolling_mean(df["close"], window=20)
        df["ma50"] = self._safe_rolling_mean(df["close"], window=50)

        # MA differences dengan handling division
        df["ma_diff_5_20"] = self._safe_ratio_diff(df["ma5"], df["ma20"])
        df["ma_diff_10_50"] = self._safe_ratio_diff(df["ma10"], df["ma50"])

        # 3. Volume indicators dengan SAFE OPERATIONS
        df["volume_ma5"] = self._safe_rolling_mean(df["volume"], window=5)
        df["volume_ma20"] = self._safe_rolling_mean(df["volume"], window=20)

        # Volume ratio dengan anti-division-by-zero
        df["volume_ratio_5"] = self._safe_ratio(df["volume"], df["volume_ma5"])
        df["volume_ratio_20"] = self._safe_ratio(df["volume"], df["volume_ma20"])

        # 4. Volatility indicators
        df["volatility_5"] = self._safe_rolling_std(df["returns"], window=5)
        df["volatility_20"] = self._safe_rolling_std(df["returns"], window=20)

        # 5. Momentum indicators (disederhanakan)
        df["momentum_5"] = df["close"] - df["close"].shift(5)
        df["momentum_10"] = df["close"] - df["close"].shift(10)

        # 6. Price position
        df["high_20"] = df["high"].rolling(window=20, min_periods=1).max()
        df["low_20"] = df["low"].rolling(window=20, min_periods=1).min()

        # Price position in range (0-1)
        range_20 = df["high_20"] - df["low_20"]
        df["price_position"] = np.where(
            range_20 > 0, (df["close"] - df["low_20"]) / range_20.replace(0, 1), 0.5
        )

        # 7. Simple RSI calculation (14-period)
        df["rsi"] = self._calculate_simple_rsi(df["close"], period=14)

        # 8. Simple MACD
        df["ema12"] = df["close"].ewm(span=12, adjust=False).mean()
        df["ema26"] = df["close"].ewm(span=26, adjust=False).mean()
        df["macd"] = df["ema12"] - df["ema26"]
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        # 9. Bollinger Bands
        df["bb_middle"] = df["close"].rolling(window=20).mean()
        bb_std = df["close"].rolling(window=20).std()
        df["bb_upper"] = df["bb_middle"] + (bb_std * 2)
        df["bb_lower"] = df["bb_middle"] - (bb_std * 2)

        # Bollinger Band position (0-1)
        bb_range = df["bb_upper"] - df["bb_lower"]
        df["bb_position"] = np.where(
            bb_range > 0, (df["close"] - df["bb_lower"]) / bb_range.replace(0, 1), 0.5
        )

        # 10. Support Resistance levels
        df["resistance_20"] = df["high"].rolling(window=20).max()
        df["support_20"] = df["low"].rolling(window=20).min()

        # Distance from support/resistance
        res_sup_range = df["resistance_20"] - df["support_20"]
        df["sr_distance"] = np.where(
            res_sup_range > 0,
            (df["close"] - df["support_20"]) / res_sup_range.replace(0, 1),
            0.5,
        )

        # 11. Trend strength (simplified)
        price_change = df["close"] - df["close"].shift(20)
        avg_change = abs(price_change).rolling(window=20).mean()
        df["trend_strength"] = np.where(
            avg_change > 0, abs(price_change) / avg_change.replace(0, 1), 0
        )

        # 12. Market condition flags
        df["is_uptrend"] = (df["close"] > df["ma20"]).astype(int)
        df["is_downtrend"] = (df["close"] < df["ma20"]).astype(int)
        df["above_volume_avg"] = (df["volume"] > df["volume_ma20"]).astype(int)

        # 13. Price action features
        df["body_size"] = abs(df["close"] - df["open"]) / df["open"].replace(0, 1)
        df["upper_shadow"] = np.where(
            df["high"] > df[["open", "close"]].max(axis=1),
            df["high"] - df[["open", "close"]].max(axis=1),
            0,
        )
        df["lower_shadow"] = np.where(
            df["low"] < df[["open", "close"]].min(axis=1),
            df[["open", "close"]].min(axis=1) - df["low"],
            0,
        )

        # 14. Gap features
        df["gap_up"] = (df["open"] > df["close"].shift(1)).astype(int)
        df["gap_down"] = (df["open"] < df["close"].shift(1)).astype(int)
        df["gap_size"] = np.where(
            df["close"].shift(1) > 0,
            (df["open"] - df["close"].shift(1)) / df["close"].shift(1).replace(0, 1),
            0,
        )

        # Remove temporary columns
        cols_to_drop = [
            "ema12",
            "ema26",
            "high_20",
            "low_20",
            "bb_middle",
            "resistance_20",
            "support_20",
        ]
        df.drop(
            columns=[col for col in cols_to_drop if col in df.columns],
            inplace=True,
            errors="ignore",
        )

        # Replace inf/-inf dengan NaN lalu fill
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Fill NaN dengan forward fill lalu backward fill
        df = df.fillna(method="ffill").fillna(method="bfill")

        # Jika masih ada NaN, fill dengan 0
        df = df.fillna(0)

        # Clip extreme values untuk hindari overflow
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # Skip binary columns
            if df[col].nunique() <= 2:
                continue

            # Calculate robust bounds
            q1 = df[col].quantile(0.01)
            q99 = df[col].quantile(0.99)

            # Clip outliers
            df[col] = np.clip(df[col], q1, q99)

        # Simpan feature columns
        self.feature_columns = [
            col
            for col in df.columns
            if col not in ["open", "high", "low", "close", "volume"]
        ]

        print(f"✓ {len(self.feature_columns)} indikator teknis berhasil dibuat")
        print(
            f"  Shape: {df.shape}, Range: [{df.min().min():.2f}, {df.max().max():.2f}]"
        )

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
