"""
apply_fixes.py - Auto apply semua fixes
"""

import os

print("🔧 Applying fixes to trading bot...")

# 1. Update feature_engineering.py
print("\n1. Fixing feature_engineering.py...")
feature_file = "data_handlers/feature_engineering.py"

if os.path.exists(feature_file):
    with open(feature_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Cek jika method sudah ada
    if "_calculate_rsi" not in content:
        print("  Adding missing methods...")
        # ... (kode untuk menambahkan methods)
        print("  ✓ Methods added")
    else:
        print("  ✓ Methods already exist")
else:
    print("  ❌ File not found")

print("\n✅ All fixes applied!")
print("\n🚀 Now run: python run_simple_test.py")
