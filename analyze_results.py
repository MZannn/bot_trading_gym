"""
analyze_results.py
Analisis hasil trading dari CSV
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

def analyze_trading_results(file_path):
    """Analisis mendalam hasil trading"""
    
    print(f"\n📊 ANALISIS FILE: {file_path}")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv(file_path)
    
    # Convert date
    df['date'] = pd.to_datetime(df['date'])
    
    # 1. Basic Statistics
    total_trades = len(df)
    buy_trades = len(df[df['action'] == 'BUY'])
    sell_trades = len(df[df['action'] == 'SELL'])
    
    print(f"Total Transaksi: {total_trades}")
    print(f"BUY Transactions: {buy_trades}")
    print(f"SELL Transactions: {sell_trades}")
    
    # 2. Calculate closed trades (BUY + SELL pairs)
    closed_trades = []
    for ticker in df['ticker'].unique():
        ticker_df = df[df['ticker'] == ticker].sort_values('date')
        
        buy_price = None
        buy_date = None
        buy_shares = 0
        
        for _, row in ticker_df.iterrows():
            if row['action'] == 'BUY':
                buy_price = row['price']
                buy_date = row['date']
                buy_shares = row['shares']
            elif row['action'] == 'SELL' and buy_price is not None:
                # Calculate P&L for this closed trade
                sell_price = row['price']
                sell_date = row['date']
                
                # Simple P&L calculation
                profit_loss = (sell_price - buy_price) * buy_shares
                profit_pct = (sell_price / buy_price - 1) * 100
                holding_days = (sell_date - buy_date).days
                
                closed_trades.append({
                    'ticker': ticker,
                    'buy_date': buy_date,
                    'sell_date': sell_date,
                    'buy_price': buy_price,
                    'sell_price': sell_price,
                    'shares': buy_shares,
                    'pnl': profit_loss,
                    'pnl_pct': profit_pct,
                    'holding_days': holding_days,
                    'confidence': row.get('confidence', 0.5)
                })
                
                buy_price = None  # Reset for next trade
    
    # Create closed trades DataFrame
    if closed_trades:
        closed_df = pd.DataFrame(closed_trades)
        
        # 3. Performance Metrics
        winning_trades = len(closed_df[closed_df['pnl'] > 0])
        losing_trades = len(closed_df[closed_df['pnl'] <= 0])
        total_trades_closed = len(closed_df)
        
        win_rate = winning_trades / total_trades_closed if total_trades_closed > 0 else 0
        total_pnl = closed_df['pnl'].sum()
        avg_pnl = closed_df['pnl'].mean()
        avg_win = closed_df[closed_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = closed_df[closed_df['pnl'] <= 0]['pnl'].mean() if losing_trades > 0 else 0
        
        # Risk-Reward Ratio
        risk_reward_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        
        # 4. Sharpe Ratio (simplified)
        returns = closed_df['pnl_pct'] / 100
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if len(returns) > 1 and returns.std() > 0 else 0
        
        # 5. Maximum Drawdown
        cumulative_pnl = closed_df['pnl'].cumsum()
        running_max = cumulative_pnl.cummax()
        drawdown = (running_max - cumulative_pnl) / running_max
        max_drawdown = drawdown.max() if len(drawdown) > 0 else 0
        
        # 6. Profit Factor
        total_profits = closed_df[closed_df['pnl'] > 0]['pnl'].sum()
        total_losses = abs(closed_df[closed_df['pnl'] <= 0]['pnl'].sum())
        profit_factor = total_profits / total_losses if total_losses > 0 else float('inf')
        
        print(f"\n📈 PERFORMANCE METRICS:")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Total Closed Trades: {total_trades_closed}")
        print(f"Winning Trades: {winning_trades}")
        print(f"Losing Trades: {losing_trades}")
        print(f"Total P&L: Rp {total_pnl:,.0f}")
        print(f"Average P&L per Trade: Rp {avg_pnl:,.0f}")
        print(f"Average Win: Rp {avg_win:,.0f}")
        print(f"Average Loss: Rp {avg_loss:,.0f}")
        print(f"Risk-Reward Ratio: {risk_reward_ratio:.2f}")
        print(f"Profit Factor: {profit_factor:.2f}")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")
        print(f"Average Holding Days: {closed_df['holding_days'].mean():.1f}")
        
        # 7. By Ticker Analysis
        print(f"\n📊 PERFORMANCE BY TICKER:")
        ticker_stats = []
        for ticker in closed_df['ticker'].unique():
            ticker_trades = closed_df[closed_df['ticker'] == ticker]
            ticker_pnl = ticker_trades['pnl'].sum()
            ticker_win_rate = len(ticker_trades[ticker_trades['pnl'] > 0]) / len(ticker_trades)
            ticker_stats.append({
                'Ticker': ticker,
                'Trades': len(ticker_trades),
                'Total P&L': ticker_pnl,
                'Win Rate': ticker_win_rate,
                'Avg P&L': ticker_trades['pnl'].mean()
            })
        
        ticker_df_stats = pd.DataFrame(ticker_stats)
        print(ticker_df_stats.to_string(index=False))
        
        # 8. Confidence Analysis
        print(f"\n🎯 CONFIDENCE ANALYSIS:")
        if 'confidence' in closed_df.columns:
            closed_df['confidence_bucket'] = pd.cut(closed_df['confidence'], 
                                                   bins=[0, 0.6, 0.7, 0.8, 0.9, 1.0],
                                                   labels=['<60%', '60-70%', '70-80%', '80-90%', '>90%'])
            
            confidence_stats = closed_df.groupby('confidence_bucket').agg({
                'pnl': ['count', 'mean', 'sum'],
                'pnl_pct': 'mean'
            }).round(2)
            
            print(confidence_stats)
        
        return closed_df
    
    else:
        print("⚠️ Tidak ada transaksi tertutup yang ditemukan")
        return None

def compare_results(file1, file2):
    """Membandingkan dua hasil trading"""
    
    print("\n" + "=" * 70)
    print("🔄 PERBANDINGAN HASIL TRADING")
    print("=" * 70)
    
    # Analyze both files
    results1 = analyze_trading_results(file1)
    results2 = analyze_trading_results(file2)
    
    if results1 is not None and results2 is not None:
        # Compare key metrics
        metrics1 = calculate_summary_metrics(results1)
        metrics2 = calculate_summary_metrics(results2)
        
        print("\n" + "=" * 70)
        print("📈 PERBANDINGAN METRIK UTAMA")
        print("=" * 70)
        
        comparison_df = pd.DataFrame({
            'Metric': ['Win Rate', 'Total Trades', 'Total P&L', 'Avg P&L', 
                      'Profit Factor', 'Sharpe Ratio', 'Max Drawdown'],
            'File1': [
                f"{metrics1['win_rate']:.2%}",
                metrics1['total_trades'],
                f"Rp {metrics1['total_pnl']:,.0f}",
                f"Rp {metrics1['avg_pnl']:,.0f}",
                f"{metrics1['profit_factor']:.2f}",
                f"{metrics1['sharpe_ratio']:.2f}",
                f"{metrics1['max_drawdown']:.2%}"
            ],
            'File2': [
                f"{metrics2['win_rate']:.2%}",
                metrics2['total_trades'],
                f"Rp {metrics2['total_pnl']:,.0f}",
                f"Rp {metrics2['avg_pnl']:,.0f}",
                f"{metrics2['profit_factor']:.2f}",
                f"{metrics2['sharpe_ratio']:.2f}",
                f"{metrics2['max_drawdown']:.2%}"
            ],
            'Improvement': [
                f"{(metrics2['win_rate'] - metrics1['win_rate']):+.2%}",
                f"{metrics2['total_trades'] - metrics1['total_trades']:+.0f}",
                f"Rp {(metrics2['total_pnl'] - metrics1['total_pnl']):+,.0f}",
                f"Rp {(metrics2['avg_pnl'] - metrics1['avg_pnl']):+,.0f}",
                f"{(metrics2['profit_factor'] - metrics1['profit_factor']):+.2f}",
                f"{(metrics2['sharpe_ratio'] - metrics1['sharpe_ratio']):+.2f}",
                f"{(metrics2['max_drawdown'] - metrics1['max_drawdown']):+.2%}"
            ]
        })
        
        print(comparison_df.to_string(index=False))
        
        # Determine if bot is learning
        print("\n" + "=" * 70)
        print("🧠 ANALISIS PEMBELAJARAN BOT")
        print("=" * 70)
        
        improvements = []
        
        if metrics2['win_rate'] > metrics1['win_rate']:
            improvements.append(f"✅ Win Rate meningkat: {metrics1['win_rate']:.2%} → {metrics2['win_rate']:.2%}")
        else:
            improvements.append(f"❌ Win Rate menurun: {metrics1['win_rate']:.2%} → {metrics2['win_rate']:.2%}")
        
        if metrics2['profit_factor'] > metrics1['profit_factor']:
            improvements.append(f"✅ Profit Factor meningkat: {metrics1['profit_factor']:.2f} → {metrics2['profit_factor']:.2f}")
        else:
            improvements.append(f"❌ Profit Factor menurun: {metrics1['profit_factor']:.2f} → {metrics2['profit_factor']:.2f}")
        
        if metrics2['max_drawdown'] < metrics1['max_drawdown']:
            improvements.append(f"✅ Risk management membaik (drawdown turun): {metrics1['max_drawdown']:.2%} → {metrics2['max_drawdown']:.2%}")
        else:
            improvements.append(f"❌ Risk management memburuk (drawdown naik): {metrics1['max_drawdown']:.2%} → {metrics2['max_drawdown']:.2%}")
        
        for imp in improvements:
            print(imp)
        
        # Overall assessment
        positive_changes = sum([
            metrics2['win_rate'] > metrics1['win_rate'],
            metrics2['profit_factor'] > metrics1['profit_factor'],
            metrics2['max_drawdown'] < metrics1['max_drawdown']
        ])
        
        print(f"\n🎯 KESIMPULAN: {positive_changes}/3 metrik menunjukkan perbaikan")
        
        if positive_changes >= 2:
            print("✅ Bot BERHASIL belajar dan meningkatkan performa!")
            print("   Lanjutkan dengan parameter yang sama.")
        elif positive_changes == 1:
            print("⚠️  Bot menunjukkan sedikit peningkatan.")
            print("   Perlu tuning lebih lanjut.")
        else:
            print("❌ Bot TIDAK menunjukkan perbaikan.")
            print("   Perlu strategi belajar yang berbeda.")
    
    return results1, results2

def calculate_summary_metrics(df):
    """Hitung semua metrik dari DataFrame"""
    
    winning_trades = len(df[df['pnl'] > 0])
    losing_trades = len(df[df['pnl'] <= 0])
    total_trades = len(df)
    
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    total_pnl = df['pnl'].sum()
    avg_pnl = df['pnl'].mean()
    
    total_profits = df[df['pnl'] > 0]['pnl'].sum()
    total_losses = abs(df[df['pnl'] <= 0]['pnl'].sum())
    profit_factor = total_profits / total_losses if total_losses > 0 else float('inf')
    
    # Sharpe Ratio
    returns = df['pnl_pct'] / 100
    sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if len(returns) > 1 and returns.std() > 0 else 0
    
    # Max Drawdown
    cumulative_pnl = df['pnl'].cumsum()
    running_max = cumulative_pnl.cummax()
    drawdown = (running_max - cumulative_pnl) / running_max
    max_drawdown = drawdown.max() if len(drawdown) > 0 else 0
    
    return {
        'win_rate': win_rate,
        'total_trades': total_trades,
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'profit_factor': profit_factor,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown
    }

def visualize_results(df, title="Trading Results"):
    """Visualisasi hasil trading"""
    
    if df is None or len(df) == 0:
        print("⚠️ Tidak ada data untuk divisualisasikan")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(title, fontsize=16)
    
    # 1. Cumulative P&L
    df = df.sort_values('sell_date')
    df['cumulative_pnl'] = df['pnl'].cumsum()
    
    axes[0, 0].plot(df['sell_date'], df['cumulative_pnl'], 'b-', linewidth=2)
    axes[0, 0].set_title('Cumulative P&L')
    axes[0, 0].set_ylabel('P&L (Rp)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Individual Trade P&L
    colors = ['green' if pnl > 0 else 'red' for pnl in df['pnl']]
    axes[0, 1].bar(range(len(df)), df['pnl'], color=colors)
    axes[0, 1].set_title('Individual Trade P&L')
    axes[0, 1].set_ylabel('P&L (Rp)')
    axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # 3. Win Rate by Ticker
    ticker_stats = df.groupby('ticker').apply(
        lambda x: len(x[x['pnl'] > 0]) / len(x) * 100
    )
    axes[0, 2].bar(ticker_stats.index, ticker_stats.values)
    axes[0, 2].set_title('Win Rate by Ticker (%)')
    axes[0, 2].set_ylabel('Win Rate %')
    axes[0, 2].axhline(y=60, color='red', linestyle='--', label='Target 60%')
    axes[0, 2].legend()
    
    # 4. Holding Days Distribution
    axes[1, 0].hist(df['holding_days'], bins=20, edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Holding Days Distribution')
    axes[1, 0].set_xlabel('Days')
    axes[1, 0].set_ylabel('Frequency')
    
    # 5. Confidence vs P&L
    if 'confidence' in df.columns:
        axes[1, 1].scatter(df['confidence'], df['pnl_pct'], alpha=0.6)
        axes[1, 1].set_title('Confidence vs P&L %')
        axes[1, 1].set_xlabel('Confidence')
        axes[1, 1].set_ylabel('P&L %')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # 6. Monthly Performance
    df['month'] = df['sell_date'].dt.to_period('M')
    monthly_pnl = df.groupby('month')['pnl'].sum()
    axes[1, 2].bar(monthly_pnl.index.astype(str), monthly_pnl.values)
    axes[1, 2].set_title('Monthly P&L')
    axes[1, 2].set_xlabel('Month')
    axes[1, 2].set_ylabel('P&L (Rp)')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'trading_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def suggest_improvements(df):
    """Sarankan perbaikan berdasarkan analisis"""
    
    print("\n" + "=" * 70)
    print("💡 SARAN PERBAIKAN UNTUK BOT")
    print("=" * 70)
    
    if df is None or len(df) == 0:
        print("⚠️ Tidak ada data untuk dianalisis")
        return
    
    # 1. Analisis Win Rate
    win_rate = len(df[df['pnl'] > 0]) / len(df)
    
    if win_rate < 0.55:
        print("🔴 MASALAH: Win Rate terlalu rendah (< 55%)")
        print("   Saran:")
        print("   1. Naikkan confidence threshold minimal ke 65%")
        print("   2. Tambahkan filter tambahan sebelum entry")
        print("   3. Kurangi jumlah trade, fokus pada quality trade")
    elif win_rate < 0.60:
        print("🟡 PERHATIAN: Win Rate mendekati target (55-60%)")
        print("   Saran:")
        print("   1. Optimasi entry timing")
        print("   2. Perbaiki stop loss placement")
        print("   3. Analisis pattern dari winning trades")
    else:
        print("✅ BAIK: Win Rate di atas 60%")
        print("   Pertahankan!")
    
    # 2. Analisis Risk-Reward
    avg_win = df[df['pnl'] > 0]['pnl'].mean()
    avg_loss = abs(df[df['pnl'] <= 0]['pnl'].mean())
    risk_reward = avg_win / avg_loss if avg_loss != 0 else 0
    
    if risk_reward < 1.5:
        print(f"\n🔴 MASALAH: Risk-Reward Ratio rendah ({risk_reward:.2f})")
        print("   Saran:")
        print("   1. Naikkan take profit target (minimal 2:1)")
        print("   2. Tighten stop loss untuk mengurangi average loss")
        print("   3. Exit lebih cepat saat profit")
    elif risk_reward < 2.0:
        print(f"\n🟡 PERHATIAN: Risk-Reward Ratio cukup ({risk_reward:.2f})")
        print("   Saran:")
        print("   1. Target 2:1 atau lebih")
        print("   2. Adjust position sizing")
    else:
        print(f"\n✅ BAIK: Risk-Reward Ratio baik ({risk_reward:.2f})")
    
    # 3. Analisis Holding Period
    avg_holding = df['holding_days'].mean()
    
    if avg_holding > 5:
        print(f"\n🟡 PERHATIAN: Holding period terlalu lama ({avg_holding:.1f} hari)")
        print("   Saran:")
        print("   1. Pertimbangkan scalping atau swing trading")
        print("   2. Set time-based exit rules")
        print("   3. Monitor momentum lebih ketat")
    
    # 4. Confidence Analysis
    if 'confidence' in df.columns:
        high_conf_trades = df[df['confidence'] >= 0.7]
        low_conf_trades = df[df['confidence'] < 0.7]
        
        if len(high_conf_trades) > 0:
            high_conf_win_rate = len(high_conf_trades[high_conf_trades['pnl'] > 0]) / len(high_conf_trades)
            
            if high_conf_win_rate < 0.6:
                print(f"\n🔴 MASALAH: Confidence tidak akurat (high confidence win rate: {high_conf_win_rate:.2%})")
                print("   Saran:")
                print("   1. Recalibrate confidence model")
                print("   2. Gunakan lebih banyak features untuk confidence calculation")
                print("   3. Implementasi adaptive confidence threshold")
    
    # 5. By Ticker Performance
    print(f"\n📊 REKOMENDASI SAHAM:")
    ticker_stats = []
    
    for ticker in df['ticker'].unique():
        ticker_trades = df[df['ticker'] == ticker]
        ticker_win_rate = len(ticker_trades[ticker_trades['pnl'] > 0]) / len(ticker_trades)
        ticker_pnl = ticker_trades['pnl'].sum()
        
        if ticker_win_rate > 0.6 and ticker_pnl > 0:
            print(f"   ✅ {ticker}: Win Rate {ticker_win_rate:.2%}, P&L Rp {ticker_pnl:,.0f} - LANJUTKAN")
        elif ticker_win_rate < 0.4 or ticker_pnl < 0:
            print(f"   ❌ {ticker}: Win Rate {ticker_win_rate:.2%}, P&L Rp {ticker_pnl:,.0f} - HINDARI/HENTIKAN")
        else:
            print(f"   ⚠️  {ticker}: Win Rate {ticker_win_rate:.2%}, P&L Rp {ticker_pnl:,.0f} - EVALUASI")

def create_learning_plan(current_metrics, target_metrics):
    """Buat rencana pembelajaran untuk bot"""
    
    print("\n" + "=" * 70)
    print("📋 RENCANA PEMBELAJARAN BOT")
    print("=" * 70)
    
    plan = []
    
    # Target metrics
    target_win_rate = 0.65
    target_profit_factor = 2.0
    target_max_drawdown = 0.15
    
    # Current metrics (example, should be calculated)
    current_win_rate = current_metrics.get('win_rate', 0.5)
    current_profit_factor = current_metrics.get('profit_factor', 1.0)
    current_drawdown = current_metrics.get('max_drawdown', 0.2)
    
    print(f"Target: Win Rate > {target_win_rate:.0%}, Profit Factor > {target_profit_factor}, Max Drawdown < {target_max_drawdown:.0%}")
    print(f"Saat ini: Win Rate {current_win_rate:.2%}, Profit Factor {current_profit_factor:.2f}, Max Drawdown {current_drawdown:.2%}")
    
    # Phase 1: Improve Win Rate
    if current_win_rate < target_win_rate:
        gap = target_win_rate - current_win_rate
        plan.append(f"\n🎯 PHASE 1: IMPROVE WIN RATE (gap: {gap:.2%})")
        plan.append("   Action Items:")
        plan.append("   1. Naikkan confidence threshold dari 55% ke 65%")
        plan.append("   2. Tambahkan minimum 2 konfirmasi indikator sebelum entry")
        plan.append("   3. Batasi trading jam aktif (09:30-11:30, 13:30-15:00)")
        plan.append("   4. Fokus pada 2-3 saham terbaik saja")
        plan.append(f"   5. Target: Meningkatkan win rate {gap:.2%} dalam 2 minggu")
    
    # Phase 2: Improve Risk-Reward
    if current_profit_factor < target_profit_factor:
        plan.append(f"\n🎯 PHASE 2: IMPROVE RISK-REWARD (current: {current_profit_factor:.2f})")
        plan.append("   Action Items:")
        plan.append("   1. Set stop loss maksimal 8% dari entry")
        plan.append("   2. Set take profit minimal 16% (risk:reward 1:2)")
        plan.append("   3. Implementasi trailing stop 5% setelah profit 10%")
        plan.append("   4. Adjust position size berdasarkan volatility")
        plan.append(f"   5. Target: Profit Factor > {target_profit_factor}")
    
    # Phase 3: Control Drawdown
    if current_drawdown > target_max_drawdown:
        plan.append(f"\n🎯 PHASE 3: CONTROL DRAWDOWN (current: {current_drawdown:.2%})")
        plan.append("   Action Items:")
        plan.append("   1. Set daily loss limit 3%")
        plan.append("   2. Set weekly loss limit 8%")
        plan.append("   3. Stop trading jika 3 losing trades beruntun")
        plan.append("   4. Reduce position size selama drawdown > 10%")
        plan.append(f"   5. Target: Max Drawdown < {target_max_drawdown:.0%}")
    
    # Phase 4: Continuous Learning
    plan.append("\n🎯 PHASE 4: CONTINUOUS LEARNING")
    plan.append("   Action Items:")
    plan.append("   1. Weekly review performance")
    plan.append("   2. Monthly retraining dengan data terbaru")
    plan.append("   3. Track dan analisis semua trades")
    plan.append("   4. Update trading rules berdasarkan learning")
    
    for item in plan:
        print(item)

if __name__ == "__main__":
    print("🤖 ANALISIS HASIL TRADING BOT")
    print("=" * 70)
    
    # Ganti dengan path file CSV Anda
    file1 = "learning_results.csv"  # Percobaan pertama
    file2 = "learning_results_2.csv"  # Percobaan kedua
    
    try:
        # Analisis masing-masing file
        print("\n📈 ANALISIS PERCOBAAN 1:")
        results1 = analyze_trading_results(file1)
        
        print("\n📈 ANALISIS PERCOBAAN 2:")
        results2 = analyze_trading_results(file2)
        
        # Bandingkan hasil
        if results1 is not None and results2 is not None:
            compare_results(file1, file2)
            
            # Visualisasi
            visualize_results(results1, "Percobaan 1 - Trading Results")
            visualize_results(results2, "Percobaan 2 - Trading Results")
            
            # Sarankan perbaikan
            suggest_improvements(results1)
            
            # Buat learning plan
            metrics1 = calculate_summary_metrics(results1)
            create_learning_plan(metrics1, {
                'win_rate': 0.65,
                'profit_factor': 2.0,
                'max_drawdown': 0.15
            })
        
    except FileNotFoundError as e:
        print(f"❌ File tidak ditemukan: {e}")
        print("\nPastikan file CSV ada di folder yang sama dengan script ini.")
        print("Atau update path file di kode.")
    
    print("\n" + "=" * 70)
    print("✅ ANALISIS SELESAI")
    print("=" * 70)