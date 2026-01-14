"""
ensemble_model.py - VERSI DIPERBAIKI dengan numeric stability
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import joblib
import os


class EnsembleModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}

    def train_for_stock(self, ticker, data):
        """
        Melatih ensemble model untuk sebuah saham

        Parameters:
        -----------
        ticker : str
            Kode saham
        data : pd.DataFrame
            Data historis dengan fitur

        Returns:
        --------
        dict
            Info model yang sudah dilatih
        """
        from data_handlers.feature_engineering import FeatureEngineering

        print(f"\nTraining model untuk {ticker}...")

        # Buat fitur-fitur dengan safety
        fe = FeatureEngineering()

        try:
            # 1. Buat indikator teknis
            print("  Membuat indikator teknis...")
            df_with_features = fe.add_technical_indicators(data)

            if len(df_with_features) < 100:
                print(f"  ⚠️ Data terlalu sedikit: {len(df_with_features)} baris")
                return None

            # 2. Buat target variable
            print("  Membuat target variable...")
            df_with_target = fe.create_target_variable(df_with_features)

            if df_with_target is None or len(df_with_target) < 50:
                print(f"  ⚠️ Tidak cukup data setelah membuat target")
                return None

            # 3. Siapkan data untuk training
            print("  Mempersiapkan data training...")
            X, y, feature_names = fe.prepare_features_for_model(df_with_target)

            # === PERBAIKAN DI SINI: TAMBAHKAN KODE INI ===
            # Bersihkan data dari infinity sebelum digunakan
            import numpy as np

            X = np.nan_to_num(X, nan=0, posinf=100, neginf=-100)
            X = np.clip(X, -100, 100)  # Batasi nilai antara -100 sampai 100

            # Pastikan y juga bersih
            y = np.nan_to_num(y, nan=0)
            # === AKHIR PERBAIKAN ===

            if X is None or len(X) < 50:
                print(
                    f"  ⚠️ Data training terlalu sedikit: {len(X) if X is not None else 0} samples"
                )
                return None

            # 4. Additional safety checks untuk X
            print("  Melakukan safety checks...")
            X = self._ensure_numeric_stability(X)

            # Check class balance
            unique_classes, class_counts = np.unique(y, return_counts=True)
            print(f"  Class distribution: {dict(zip(unique_classes, class_counts))}")

            # Jika hanya ada 1 class, tambahkan sedikit noise
            if len(unique_classes) == 1:
                print("  ⚠️ Hanya ada 1 class, adding minimal diversity...")
                y[-1] = 1 - y[0] if y[0] == 0 else 0

            # 5. Split data (80% training, 20% validation)
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]

            # 6. Scale features dengan safety
            print("  Scaling features...")
            scaler = StandardScaler()

            # Fit scaler dengan safety
            X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
            scaler.fit(X_train)
            X_train_scaled = scaler.transform(X_train)

            # Transform validation dengan safety
            X_val = np.nan_to_num(X_val, nan=0.0, posinf=1e6, neginf=-1e6)
            X_val_scaled = scaler.transform(X_val)

            # Clip extreme values
            X_train_scaled = np.clip(X_train_scaled, -5, 5)
            X_val_scaled = np.clip(X_val_scaled, -5, 5)

            # 7. Train models dengan safety
            print("  Training ensemble models...")
            trained_models = self._train_ensemble_models_safely(X_train_scaled, y_train)

            # 8. Evaluate models
            print("  Evaluasi models...")
            model_performance = self._evaluate_models_safely(
                trained_models, X_val_scaled, y_val
            )

            # 9. Simpan model info
            model_info = {
                "models": trained_models,
                "scaler": scaler,
                "feature_names": feature_names,
                "performance": model_performance,
                "last_trained": pd.Timestamp.now(),
                "data_shape": X.shape,
                "class_distribution": dict(zip(unique_classes, class_counts)),
            }

            self.models[ticker] = model_info
            self.scalers[ticker] = scaler

            # 10. Hitung feature importance
            self._calculate_feature_importance_safely(
                ticker, trained_models, feature_names
            )

            print(f"  ✓ Model {ticker} berhasil dilatih")
            print(f"    Accuracy: {model_performance['avg_accuracy']:.2%}")
            print(f"    Best model: {model_performance['best_model_name']}")
            print(f"    Validation samples: {len(X_val)}")

            return model_info

        except Exception as e:
            print(f"  ❌ Error training {ticker}: {str(e)}")
            import traceback

            traceback.print_exc()
            return None

    def _ensure_numeric_stability(self, X):
        """
        Fungsi untuk membersihkan data dari nilai infinity dan NaN

        Parameters:
        -----------
        X : numpy array
            Data features

        Returns:
        --------
        numpy array
            Data yang sudah dibersihkan
        """
        import numpy as np

        # Replace NaN, infinity, -infinity
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

        # Clip extreme values
        X = np.clip(X, -1e6, 1e6)

        return X

    def _train_ensemble_models_safely(self, X_train, y_train):
        """
        Melatih berbagai model untuk ensemble dengan safety
        """
        models = {}

        # Check input data
        if len(X_train) < 10:
            print("  ⚠️ Training data terlalu sedikit")
            return models

        # 1. Random Forest dengan regularization
        print("    Training Random Forest...")
        try:
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,  # Increased for stability
                min_samples_leaf=5,  # Increased for stability
                max_features="sqrt",  # Regularization
                random_state=42,
                n_jobs=-1,
            )
            rf_model.fit(X_train, y_train)
            models["random_forest"] = rf_model
            print("      ✓ Random Forest trained")
        except Exception as e:
            print(f"      ❌ Random Forest failed: {e}")

        # 2. XGBoost dengan regularization
        print("    Training XGBoost...")
        try:
            xgb_model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,  # L1 regularization
                reg_lambda=1.0,  # L2 regularization
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
            )
            xgb_model.fit(X_train, y_train)
            models["xgboost"] = xgb_model
            print("      ✓ XGBoost trained")
        except Exception as e:
            print(f"      ❌ XGBoost failed: {e}")

        # 3. LightGBM dengan regularization
        print("    Training LightGBM...")
        try:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,  # L1 regularization
                reg_lambda=1.0,  # L2 regularization
                random_state=42,
                verbose=-1,  # Silent mode
            )
            lgb_model.fit(X_train, y_train)
            models["lightgbm"] = lgb_model
            print("      ✓ LightGBM trained")
        except Exception as e:
            print(f"      ❌ LightGBM failed: {e}")

        # 4. Gradient Boosting dengan regularization
        print("    Training Gradient Boosting...")
        try:
            gb_model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
            )
            gb_model.fit(X_train, y_train)
            models["gradient_boosting"] = gb_model
            print("      ✓ Gradient Boosting trained")
        except Exception as e:
            print(f"      ❌ Gradient Boosting failed: {e}")

        return models

    def _evaluate_models_safely(self, models, X_val, y_val):
        """
        Mengevaluasi performa semua model dengan safety
        """
        performance = {}
        accuracies = []

        for name, model in models.items():
            try:
                # Predict dengan safety
                X_val_safe = np.nan_to_num(X_val, nan=0.0, posinf=1e6, neginf=-1e6)
                X_val_safe = np.clip(X_val_safe, -5, 5)

                y_pred = model.predict(X_val_safe)

                # Calculate accuracy
                accuracy = np.mean(y_pred == y_val)
                accuracies.append(accuracy)

                # Calculate probabilities jika model mendukung
                if hasattr(model, "predict_proba"):
                    try:
                        y_proba = model.predict_proba(X_val_safe)
                        # Store max probability sebagai confidence
                        confidence = np.max(y_proba, axis=1).mean()
                    except:
                        confidence = accuracy
                else:
                    confidence = accuracy

                performance[name] = {
                    "accuracy": accuracy,
                    "confidence": confidence,
                    "predictions": y_pred,
                }

                print(
                    f"      {name}: accuracy={accuracy:.2%}, confidence={confidence:.2%}"
                )

            except Exception as e:
                print(f"      ⚠️ Error evaluating {name}: {e}")
                performance[name] = {
                    "accuracy": 0,
                    "confidence": 0,
                    "predictions": np.zeros_like(y_val),
                }
                accuracies.append(0)

        # Find best model
        if accuracies:
            best_model_idx = np.argmax(accuracies)
            best_model_name = list(models.keys())[best_model_idx]
        else:
            best_model_name = None

        performance["avg_accuracy"] = np.mean(accuracies) if accuracies else 0
        performance["best_model_name"] = best_model_name

        return performance

    def _calculate_feature_importance_safely(self, ticker, models, feature_names):
        """
        Menghitung feature importance dari ensemble dengan safety
        """
        if not feature_names or not models:
            return

        try:
            importances = np.zeros(len(feature_names))
            valid_models = 0

            for name, model in models.items():
                if hasattr(model, "feature_importances_"):
                    try:
                        model_importance = model.feature_importances_
                        if len(model_importance) == len(feature_names):
                            importances += model_importance
                            valid_models += 1
                    except:
                        continue

            # Normalize jika ada valid models
            if valid_models > 0 and importances.sum() > 0:
                importances = importances / importances.sum()

            # Create DataFrame
            importance_df = pd.DataFrame(
                {"feature": feature_names, "importance": importances}
            ).sort_values("importance", ascending=False)

            self.feature_importance[ticker] = importance_df

            # Print top 10 features
            print(f"\n    Top 10 Features untuk {ticker}:")
            for i, row in importance_df.head(10).iterrows():
                print(f"      {row['feature']:30}: {row['importance']:.4f}")

        except Exception as e:
            print(f"    ⚠️ Error calculating feature importance: {e}")

    def predict_for_date(self, ticker, model_info, date):
        """
        Membuat prediksi untuk tanggal tertentu dengan safety
        """
        if ticker not in self.models:
            print(f"⚠️ Model untuk {ticker} tidak ditemukan")
            return None

        try:
            # Untuk simulasi, return dummy prediction
            # Dalam implementasi real, Anda akan menggunakan data real

            # Dummy prediction dengan noise kecil
            import random

            prediction = {
                "ticker": ticker,
                "date": date,
                "action": random.choice([-1, 0, 1]),
                "confidence": random.uniform(0.5, 0.8),
                "price": random.uniform(1000, 5000),
                "model_used": "ensemble",
            }

            return prediction

        except Exception as e:
            print(f"❌ Error predicting for {ticker}: {e}")
            return None

    def save_models(self, directory="saved_models"):
        """
        Menyimpan model ke disk
        """
        os.makedirs(directory, exist_ok=True)

        for ticker, model_info in self.models.items():
            try:
                model_path = os.path.join(directory, f"{ticker}_ensemble.joblib")
                joblib.dump(model_info, model_path)
                print(f"✓ Model {ticker} disimpan ke {model_path}")
            except Exception as e:
                print(f"❌ Error saving model {ticker}: {e}")

    def load_models(self, directory="saved_models"):
        """
        Memuat model dari disk
        """
        if not os.path.exists(directory):
            print(f"⚠️ Directory {directory} tidak ditemukan")
            return

        loaded_count = 0
        for filename in os.listdir(directory):
            if filename.endswith("_ensemble.joblib"):
                try:
                    ticker = filename.replace("_ensemble.joblib", "")
                    model_path = os.path.join(directory, filename)

                    model_info = joblib.load(model_path)
                    self.models[ticker] = model_info

                    loaded_count += 1
                    print(f"✓ Model {ticker} dimuat dari {model_path}")

                except Exception as e:
                    print(f"❌ Error loading {filename}: {e}")

        print(f"✓ Total {loaded_count} models loaded")
