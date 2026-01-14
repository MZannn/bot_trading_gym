"""
debug_helper.py - Helper untuk debugging
"""


def debug_dataframe(df, name="DataFrame"):
    """Debug function untuk melihat struktur dataframe"""
    print(f"\n🔍 DEBUG {name}:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Columns (lowercase): {[c.lower() for c in df.columns]}")
    print(f"Index type: {type(df.index)}")
    print(f"Head (3 rows):")
    print(df.head(3))
    print(f"Dtypes:")
    print(df.dtypes)


def check_required_columns(df, required_cols):
    """Cek apakah kolom yang diperlukan ada"""
    lower_cols = [c.lower() for c in df.columns]
    missing = []

    for req in required_cols:
        if req not in df.columns and req not in lower_cols:
            missing.append(req)

    if missing:
        print(f"⚠️ Missing columns: {missing}")
        print(f"Available columns: {list(df.columns)}")
        return False

    return True


def fix_column_case(df):
    """Fix column case issues"""
    # Mapping dari berbagai kemungkinan nama kolom
    column_mapping = {
        "Close": "close",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Volume": "volume",
        "CLOSE": "close",
        "OPEN": "open",
        "HIGH": "high",
        "LOW": "low",
        "VOLUME": "volume",
    }

    df_fixed = df.copy()

    # Rename columns jika ada yang perlu di-mapping
    for old_col, new_col in column_mapping.items():
        if old_col in df_fixed.columns:
            df_fixed.rename(columns={old_col: new_col}, inplace=True)

    # Convert semua ke lowercase
    df_fixed.columns = [c.lower() for c in df_fixed.columns]

    return df_fixed
