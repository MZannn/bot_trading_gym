#!/usr/bin/env python3
"""
run_simple_test.py - Test sederhana untuk verifikasi
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("🧪 SIMPLE TEST - Verifikasi semua komponen")
print("=" * 50)

# Test 1: Import modules
print("\n1. Testing imports...")
try:
    from data_handlers.feature_engineering import FeatureEngineering

    print("  ✓ feature_engineering.py OK")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test 2: Create features
print("\n2. Testing feature creation...")
try:
    import pandas as pd
    import numpy as np

    # Create dummy data
    data = pd.DataFrame(
        {
            "Open": np.random.randn(100) * 10 + 1000,
            "High": np.random.randn(100) * 10 + 1020,
            "Low": np.random.randn(100) * 10 + 980,
            "Close": np.random.randn(100) * 10 + 1000,
            "Volume": np.random.randint(1000000, 10000000, 100),
        }
    )

    fe = FeatureEngineering()
    features = fe.add_technical_indicators(data)
    print(f"  ✓ Features created: {features.shape}")
    print(f"  Columns: {list(features.columns)[:10]}...")
except Exception as e:
    print(f"  ❌ Error: {e}")

print("\n" + "=" * 50)
print("✅ TEST COMPLETE")
print("\nJika semua test pass, jalankan:")
print("python run_self_learning_bot.py --mode train --days 5 --stocks 2")
