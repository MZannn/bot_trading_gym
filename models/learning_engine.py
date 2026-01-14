"""
learning_engine.py
Engine pembelajaran untuk bot trading
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

class LearningEngine:
    def __init__(self):
        self.models = {}
        self.performance_history = []
        self.learning_rate = 0.1  # Learning rate untuk adaptive learning
        self.experience_buffer = []
        self.max_experience = 1000
        
    def learn_from_trade(self, trade_result, market_data):
        """
        Belajar dari hasil trade
        """
        experience = {
            'timestamp': datetime.now(),
            'trade_result': trade_result,
            'market_conditions': market_data,
            'learned': False
        }
        
        self.experience_buffer.append(experience)
        
        # Keep buffer size manageable
        if len(self.experience_buffer) > self.max_experience:
            self.experience_buffer = self.experience_buffer[-self.max_experience:]
        
        # Process learning jika sudah cukup experience
        if len(self.experience_buffer) >= 100:
            self._process_experience_batch()
    
    def _process_experience_batch(self):
        """Process batch of experiences untuk learning"""
        print("\n🧠 Processing experience batch for learning...")
        
        successful_trades = []
        failed_trades = []
        
        for exp in self.experience_buffer[-100:]:  # Ambil 100 terakhir
            if exp['trade_result'].get('pnl', 0) > 0:
                successful_trades.append(exp)
            else:
                failed_trades.append(exp)
        
        print(f"  Successful trades: {len(successful_trades)}")
        print(f"  Failed trades: {len(failed_trades)}")
        
        # Update learning berdasarkan pattern
        if successful_trades:
            self._extract_success_patterns(successful_trades)
        
        if failed_trades:
            self._extract_failure_patterns(failed_trades)
        
        # Mark as learned
        for exp in self.experience_buffer[-100:]:
            exp['learned'] = True
    
    def _extract_success_patterns(self, successful_trades):
        """Ekstrak pola dari trade yang sukses"""
        patterns = {
            'best_entry_conditions': [],
            'best_exit_conditions': [],
            'optimal_holding_period': [],
            'market_conditions': []
        }
        
        for trade in successful_trades:
            if 'market_conditions' in trade:
                patterns['market_conditions'].append(
                    trade['market_conditions']
                )
            
            if 'entry_conditions' in trade.get('trade_result', {}):
                patterns['best_entry_conditions'].append(
                    trade['trade_result']['entry_conditions']
                )
        
        # Simpan pola untuk digunakan
        if patterns['market_conditions']:
            self._update_model_with_patterns(patterns, 'success')
    
    def _extract_failure_patterns(self, failed_trades):
        """Ekstrak pola dari trade yang gagal"""
        patterns = {
            'avoid_entry_conditions': [],
            'market_conditions': []
        }
        
        for trade in failed_trades:
            if 'market_conditions' in trade:
                patterns['market_conditions'].append(
                    trade['market_conditions']
                )
        
        if patterns['market_conditions']:
            self._update_model_with_patterns(patterns, 'failure')
    
    def _update_model_with_patterns(self, patterns, pattern_type):
        """Update model dengan pola yang ditemukan"""
        print(f"  📝 Updating model with {pattern_type} patterns...")
        
        # Di sini Anda bisa update model parameters
        # atau adjust trading rules berdasarkan pola
        
        learning_update = {
            'timestamp': datetime.now(),
            'pattern_type': pattern_type,
            'patterns_count': len(patterns.get('market_conditions', [])),
            'update_applied': True
        }
        
        self.performance_history.append(learning_update)
    
    def adaptive_model_tuning(self, current_win_rate, target_win_rate=0.6):
        """
        Tuning model adaptif berdasarkan win rate
        """
        print("\n🎯 Adaptive Model Tuning")
        print(f"Current Win Rate: {current_win_rate:.2%}")
        print(f"Target Win Rate: {target_win_rate:.2%}")
        
        if current_win_rate < target_win_rate:
            adjustment_needed = target_win_rate - current_win_rate
            
            # Calculate adjustment factor
            adjustment_factor = 1 + (adjustment_needed * self.learning_rate)
            
            print(f"Adjustment needed: {adjustment_needed:.2%}")
            print(f"Adjustment factor: {adjustment_factor:.3f}")
            
            # Apply adjustments to trading parameters
            adjustments = {
                'increase_confidence_threshold': adjustment_factor,
                'reduce_position_size': 1 / adjustment_factor,
                'tighten_stop_loss': adjustment_factor,
                'timestamp': datetime.now()
            }
            
            self.performance_history.append(adjustments)
            
            return adjustments
        
        return None
    
    def get_optimal_position_size(self, capital, confidence, volatility):
        """
        Hitung optimal position size berdasarkan learning
        """
        base_position = capital * 0.02  # 2% base
        
        # Adjust berdasarkan confidence
        confidence_multiplier = np.clip(confidence, 0.5, 1.5)
        
        # Adjust berdasarkan volatility (risk management)
        volatility_multiplier = 1 / (1 + volatility * 10)
        
        # Adjust berdasarkan historical performance
        if self.performance_history:
            recent_performance = self._get_recent_performance()
            performance_multiplier = 1 + (recent_performance * 0.5)
        else:
            performance_multiplier = 1.0
        
        optimal_size = base_position * confidence_multiplier * volatility_multiplier * performance_multiplier
        
        return optimal_size
    
    def _get_recent_performance(self, lookback_days=30):
        """Dapatkan recent performance untuk learning"""
        if not self.performance_history:
            return 0.5  # Default
        
        recent = [p for p in self.performance_history 
                 if isinstance(p.get('win_rate'), (int, float))]
        
        if recent:
            return np.mean([p.get('win_rate', 0.5) for p in recent[-10:]])
        
        return 0.5
    
    def save_learning_state(self, filename='learning_state.pkl'):
        """Simpan state learning"""
        learning_state = {
            'models': self.models,
            'performance_history': self.performance_history,
            'experience_buffer': self.experience_buffer[-500:],  # Save last 500
            'saved_at': datetime.now()
        }
        
        joblib.dump(learning_state, filename)
        print(f"✓ Learning state saved to {filename}")
    
    def load_learning_state(self, filename='learning_state.pkl'):
        """Load learning state"""
        if os.path.exists(filename):
            learning_state = joblib.load(filename)
            
            self.models = learning_state.get('models', {})
            self.performance_history = learning_state.get('performance_history', [])
            self.experience_buffer = learning_state.get('experience_buffer', [])
            
            print(f"✓ Learning state loaded from {filename}")
            print(f"  Models: {len(self.models)}")
            print(f"  Performance history: {len(self.performance_history)} records")
            print(f"  Experience buffer: {len(self.experience_buffer)} experiences")
            
            return True
        
        print(f"⚠️ No learning state found at {filename}")
        return False