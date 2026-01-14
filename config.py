"""
config.py - Updated dengan saham lebih terjangkau
"""

# Daftar saham IDX dengan harga terjangkau untuk learning
IDX_TICKERS = [
    'BBHI.JK',  # Allo Bank Indonesia - harga terjangkau
    'GOTO.JK',  # GoTo Gojek Tokopedia - high volume
    'ARTO.JK',  # Bank Jago - teknologi
    'CMPP.JK',  # AirAsia - volatil
    'JAYA.JK',  # Armada Berjaya - small cap
    'TARA.JK',  # Agung Semesta - small cap
    'SOHO.JK',  # Soho Global Health
    'AMRT.JK',  # Sumber Alfaria - retail
    'BUKA.JK',  # Bukalapak - ecommerce
    'NICL.JK',  # Pelayaran Nasional
]

# Konfigurasi learning
INITIAL_CAPITAL = 50000000  # 50 juta - lebih kecil untuk learning
MIN_LOT_SIZE = 100
TRADING_FEE = 0.0015

# Learning parameters
LEARNING_RATE = 0.1
MIN_CONFIDENCE_LEARNING = 0.55  # Lebih rendah selama learning
MIN_CONFIDENCE_TRADING = 0.65   # Lebih tinggi setelah belajar
TARGET_WIN_RATE = 0.60

# Risk management untuk learning
MAX_POSITION_SIZE = 0.05  # 5% saja selama learning
STOP_LOSS_PCT = 0.10      # 10% stop loss
TAKE_PROFIT_PCT = 0.20    # 20% take profit

# Data collection
TRAINING_YEARS = 2        # 2 tahun data untuk training
LOOKBACK_DAYS = 60        # 60 hari untuk analisis