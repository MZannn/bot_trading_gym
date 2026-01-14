"""
Continuous Learning System untuk meningkatkan win rate
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sqlite3
import json

class ContinuousLearner:
    def __init__(self, db_path='trading_data.db'):
        self.db_path = db_path
        self._init_database()
        self.learning_cycle = 0
        self.best_win_rate = 0.0
        
    def _init_database(self):
        """Initialize database untuk menyimpan trading data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Tabel untuk trading records
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY,
                timestamp TEXT,
                symbol TEXT,
                entry_price REAL,
                exit_price REAL,
                profit REAL,
                profit_pct REAL,
                holding_period INTEGER,
                features TEXT,
                model_confidence REAL,
                win_loss INTEGER
            )
        ''')
        
        # Tabel untuk model performance
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_performance (
                id INTEGER PRIMARY KEY,
                date TEXT,
                total_trades INTEGER,
                winning_trades INTEGER,
                win_rate REAL,
                total_profit REAL,
                avg_profit REAL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                parameters TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def record_trade(self, trade_data):
        """Record setiap trade ke database"""
        conn = sqlite3.connect(self.db_path)
        
        features_json = json.dumps(trade_data.get('features', {}))
        
        conn.execute('''
            INSERT INTO trades 
            (timestamp, symbol, entry_price, exit_price, profit, profit_pct, 
             holding_period, features, model_confidence, win_loss)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            trade_data['timestamp'],
            trade_data['symbol'],
            trade_data['entry_price'],
            trade_data['exit_price'],
            trade_data['profit'],
            trade_data['profit_pct'],
            trade_data['holding_period'],
            features_json,
            trade_data.get('model_confidence', 0),
            1 if trade_data['profit'] > 0 else 0
        ))
        
        conn.commit()
        conn.close()
    
    def analyze_performance(self, days=30):
        """Analisis performance untuk periode tertentu"""
        conn = sqlite3.connect(self.db_path)
        
        query = f"""
            SELECT * FROM trades 
            WHERE date(timestamp) >= date('now', '-{days} days')
            ORDER BY timestamp
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if len(df) == 0:
            return None
        
        # Hitung metrics
        total_trades = len(df)
        winning_trades = df['win_loss'].sum()
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        total_profit = df['profit'].sum()
        avg_profit = df['profit'].mean()
        
        # Hitung Sharpe Ratio (sederhana)
        returns = df['profit_pct'] / 100
        sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
        
        # Hitung Maximum Drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'win_rate': win_rate,
            'total_profit': total_profit,
            'avg_profit': avg_profit,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown
        }
    
    def generate_insights(self):
        """Generate insights untuk improvement"""
        conn = sqlite3.connect(self.db_path)
        
        # Analisis berdasarkan confidence level
        query = """
            SELECT 
                CASE 
                    WHEN model_confidence >= 0.7 THEN 'High'
                    WHEN model_confidence >= 0.6 THEN 'Medium'
                    ELSE 'Low'
                END as confidence_level,
                COUNT(*) as total_trades,
                SUM(win_loss) as winning_trades,
                AVG(profit) as avg_profit,
                AVG(profit_pct) as avg_profit_pct
            FROM trades
            GROUP BY confidence_level
            ORDER BY confidence_level DESC
        """
        
        insights_df = pd.read_sql_query(query, conn)
        conn.close()
        
        insights = {}
        
        for _, row in insights_df.iterrows():
            level = row['confidence_level']
            if row['total_trades'] > 0:
                win_rate = row['winning_trades'] / row['total_trades']
                insights[level] = {
                    'win_rate': win_rate,
                    'avg_profit': row['avg_profit'],
                    'trades_count': row['total_trades']
                }
        
        return insights
    
    def optimize_trading_rules(self):
        """Optimasi trading rules berdasarkan historical data"""
        conn = sqlite3.connect(self.db_path)
        
        # Analisis kondisi market yang profitable
        query = """
            SELECT 
                json_extract(features, '$.rsi') as rsi,
                json_extract(features, '$.volume_ratio') as volume_ratio,
                json_extract(features, '$.trend_strength') as trend_strength,
                win_loss
            FROM trades
            WHERE features IS NOT NULL
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if len(df) < 50:
            return None
        
        # Cari pattern yang profitable
        optimal_rules = {}
        
        # Analisis RSI
        df['rsi_bucket'] = pd.cut(df['rsi'], bins=[0, 30, 50, 70, 100])
        rsi_analysis = df.groupby('rsi_bucket')['win_loss'].agg(['count', 'mean'])
        
        # Analisis Volume
        df['volume_bucket'] = pd.cut(df['volume_ratio'], bins=[0, 0.8, 1.2, 3, 10])
        volume_analysis = df.groupby('volume_bucket')['win_loss'].agg(['count', 'mean'])
        
        # Cari kondisi optimal
        best_rsi = rsi_analysis[rsi_analysis['count'] > 10]['mean'].idxmax()
        best_volume = volume_analysis[volume_analysis['count'] > 10]['mean'].idxmax()
        
        return {
            'optimal_rsi_range': str(best_rsi),
            'optimal_volume_ratio': str(best_volume),
            'min_trades_for_analysis': len(df)
        }
    
    def update_model_parameters(self, model):
        """Update model parameters berdasarkan insights"""
        insights = self.generate_insights()
        
        if not insights:
            return model
        
        # Adjust confidence threshold berdasarkan performance
        if 'High' in insights:
            high_conf_perf = insights['High']['win_rate']
            
            if high_conf_perf > 0.7:
                # Model terlalu konservatif, kurangi threshold
                model.min_confidence = max(0.55, model.min_confidence - 0.02)
            elif high_conf_perf < 0.6:
                # Model terlalu agresif, naikkan threshold
                model.min_confidence = min(0.8, model.min_confidence + 0.02)
        
        # Optimasi berdasarkan trading rules
        optimal_rules = self.optimize_trading_rules()
        if optimal_rules:
            print(f"Optimal rules ditemukan: {optimal_rules}")
        
        return model
    
    def run_learning_cycle(self, model):
        """Jalankan satu siklus learning"""
        print(f"\n=== Learning Cycle {self.learning_cycle + 1} ===")
        
        # Analisis performance
        performance = self.analyze_performance(days=30)
        
        if performance:
            print(f"Performance 30 hari:")
            print(f"  Win Rate: {performance['win_rate']:.2%}")
            print(f"  Total Profit: {performance['total_profit']:,.0f}")
            print(f"  Sharpe Ratio: {performance['sharpe_ratio']:.2f}")
            
            # Update best win rate
            if performance['win_rate'] > self.best_win_rate:
                self.best_win_rate = performance['win_rate']
                print(f"  NEW BEST WIN RATE!")
            
            # Update model parameters
            model = self.update_model_parameters(model)
        
        # Generate insights
        insights = self.generate_insights()
        if insights:
            print("\nInsights berdasarkan confidence level:")
            for level, data in insights.items():
                print(f"  {level} Confidence: {data['win_rate']:.2%} win rate ({data['trades_count']} trades)")
        
        self.learning_cycle += 1
        return model