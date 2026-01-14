"""
models/reinforcement_learning.py
Reinforcement Learning untuk trading (ADVANCED)
"""

import numpy as np
import random
from collections import deque

class SimpleRLTrader:
    """Reinforcement Learning trader sederhana"""
    
    def __init__(self, state_size, action_size=3):
        self.state_size = state_size
        self.action_size = action_size  # 0: Hold, 1: Buy, 2: Sell
        
        # Q-Learning parameters
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        
        # Q-Table (simpan pengetahuan)
        self.q_table = {}
        self.memory = deque(maxlen=2000)
        
        # Performance tracking
        self.rewards = []
        
    def get_state_key(self, state):
        """Convert state to hashable key"""
        # Untuk simplicity, kita discretize state
        discretized = tuple((state * 10).astype(int))  # Simple discretization
        return discretized
    
    def choose_action(self, state):
        """Pilih aksi berdasarkan epsilon-greedy"""
        state_key = self.get_state_key(state)
        
        # Inisialisasi jika state baru
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        
        # Epsilon-greedy strategy
        if np.random.rand() <= self.epsilon:
            # Explore: pilih random action
            return random.randrange(self.action_size)
        else:
            # Exploit: pilih action dengan Q-value tertinggi
            return np.argmax(self.q_table[state_key])
    
    def learn(self, state, action, reward, next_state, done):
        """Q-Learning update"""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        # Inisialisasi jika state baru
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_size)
        
        # Q-Learning formula
        current_q = self.q_table[state_key][action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state_key])
        
        # Update Q-value
        self.q_table[state_key][action] = current_q + self.learning_rate * (target_q - current_q)
        
        # Store experience
        self.memory.append((state, action, reward, next_state, done))
        self.rewards.append(reward)
        
        # Decay epsilon
        if done and self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def get_action_with_confidence(self, state):
        """Dapatkan action dengan confidence score"""
        state_key = self.get_state_key(state)
        
        if state_key not in self.q_table:
            # State baru, return random dengan confidence rendah
            return random.randrange(self.action_size), 0.3
        
        q_values = self.q_table[state_key]
        action = np.argmax(q_values)
        
        # Confidence berdasarkan perbedaan Q-values
        sorted_q = np.sort(q_values)
        if len(sorted_q) > 1:
            confidence = (sorted_q[-1] - sorted_q[-2]) / (abs(sorted_q[-1]) + 1e-10)
            confidence = np.clip(confidence, 0.1, 0.9)
        else:
            confidence = 0.5
        
        return action, confidence
    
    def save_q_table(self, filename='q_table.npy'):
        """Simpan Q-table"""
        np.save(filename, self.q_table)
        print(f"✓ Q-table disimpan ke {filename}")
    
    def load_q_table(self, filename='q_table.npy'):
        """Load Q-table"""
        try:
            self.q_table = np.load(filename, allow_pickle=True).item()
            print(f"✓ Q-table dimuat dari {filename}")
        except:
            print(f"⚠️ Tidak dapat memuat Q-table dari {filename}")