"""
models/model_trainer.py
Class untuk melatih dan mengelola model
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from datetime import datetime

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_importances = {}
        
    def prepare_training_data(self, df, target_column='target'):
        """
        Mempersiapkan data untuk training
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data dengan fitur dan target
        target_column : str
            Nama kolom target
        
        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test, feature_names
        """
        # Pisahkan fitur dan target
        if target_column not in df.columns:
            raise ValueError(f"Kolom target '{target_column}' tidak ditemukan")
        
        X = df.drop(columns=[target_column, 'Date'], errors='ignore')
        y = df[target_column]
        
        # Feature names
        feature_names = X.columns.tolist()
        
        # Split data (80% training, 20% testing)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers = scaler
        
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_names
    
    def train_model(self, X_train, y_train, model_type='random_forest'):
        """
        Melatih model berdasarkan tipe yang dipilih
        
        Parameters:
        -----------
        X_train : array
            Fitur training
        y_train : array
            Target training
        model_type : str
            Tipe model: 'random_forest', 'xgboost', 'lightgbm', 'gradient_boosting'
        
        Returns:
        --------
        trained_model
            Model yang sudah dilatih
        """
        if model_type == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        
        elif model_type == 'xgboost':
            import xgboost as xgb
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        
        elif model_type == 'lightgbm':
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
        
        elif model_type == 'gradient_boosting':
            from sklearn.ensemble import GradientBoostingClassifier
            model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        
        else:
            raise ValueError(f"Tipe model tidak dikenal: {model_type}")
        
        # Training model
        print(f"Melatih model {model_type}...")
        model.fit(X_train, y_train)
        
        return model
    
    def evaluate_model(self, model, X_test, y_test):
        """
        Mengevaluasi performa model
        
        Parameters:
        -----------
        model : trained model
            Model yang sudah dilatih
        X_test : array
            Fitur testing
        y_test : array
            Target testing
        
        Returns:
        --------
        dict
            Metrics evaluasi
        """
        # Prediksi
        y_pred = model.predict(X_test)
        
        # Hitung metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        return metrics
    
    def hyperparameter_tuning(self, X_train, y_train, model_type='random_forest'):
        """
        Tuning hyperparameter dengan GridSearchCV
        """
        if model_type == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5, 10]
            }
            model = RandomForestClassifier(random_state=42)
        
        elif model_type == 'xgboost':
            import xgboost as xgb
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2]
            }
            model = xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
        
        else:
            print(f"Hyperparameter tuning untuk {model_type} belum diimplementasi")
            return None
        
        # Grid Search
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def save_model(self, model, scaler, feature_names, ticker, directory='saved_models'):
        """
        Menyimpan model ke disk
        """
        os.makedirs(directory, exist_ok=True)
        
        # Save model
        model_path = os.path.join(directory, f'{ticker}_model.pkl')
        joblib.dump(model, model_path)
        
        # Save scaler
        scaler_path = os.path.join(directory, f'{ticker}_scaler.pkl')
        joblib.dump(scaler, scaler_path)
        
        # Save feature names
        features_path = os.path.join(directory, f'{ticker}_features.pkl')
        joblib.dump(feature_names, features_path)
        
        # Save metadata
        metadata = {
            'ticker': ticker,
            'trained_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': type(model).__name__,
            'feature_count': len(feature_names),
            'model_size_kb': os.path.getsize(model_path) / 1024
        }
        
        metadata_path = os.path.join(directory, f'{ticker}_metadata.pkl')
        joblib.dump(metadata, metadata_path)
        
        print(f"✓ Model {ticker} disimpan di {directory}/")
        print(f"  - Model: {ticker}_model.pkl")
        print(f"  - Scaler: {ticker}_scaler.pkl")
        print(f"  - Features: {ticker}_features.pkl")
        
        return model_path
    
    def load_model(self, ticker, directory='saved_models'):
        """
        Memuat model dari disk
        """
        model_path = os.path.join(directory, f'{ticker}_model.pkl')
        scaler_path = os.path.join(directory, f'{ticker}_scaler.pkl')
        features_path = os.path.join(directory, f'{ticker}_features.pkl')
        metadata_path = os.path.join(directory, f'{ticker}_metadata.pkl')
        
        if not os.path.exists(model_path):
            print(f"❌ Model untuk {ticker} tidak ditemukan")
            return None
        
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            feature_names = joblib.load(features_path)
            metadata = joblib.load(metadata_path)
            
            print(f"✓ Model {ticker} berhasil dimuat")
            print(f"  Trained: {metadata.get('trained_date', 'Unknown')}")
            print(f"  Features: {len(feature_names)}")
            
            return {
                'model': model,
                'scaler': scaler,
                'feature_names': feature_names,
                'metadata': metadata
            }
            
        except Exception as e:
            print(f"❌ Error memuat model {ticker}: {e}")
            return None
    
    def calculate_feature_importance(self, model, feature_names, top_n=10):
        """
        Menghitung dan menampilkan feature importance
        """
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            
            # Buat DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            self.feature_importances = importance_df
            
            # Tampilkan top features
            print(f"\n📊 Top {top_n} Feature Importance:")
            print("-" * 40)
            for i, row in importance_df.head(top_n).iterrows():
                print(f"{row['feature']:30}: {row['importance']:.4f}")
            
            return importance_df
        
        else:
            print("Model tidak memiliki feature_importances_ attribute")
            return None