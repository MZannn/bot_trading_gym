# test_bot.py
from data_handlers.data_collector import DataCollector

# Test data collection
collector = DataCollector()
data = collector.collect_stock_data('RATU.JK', '2025-01-01', '2025-12-31')

if data is not None:
    print(f"Data berhasil diambil: {len(data)} baris")
    print(data.head())
else:
    print("Gagal mengambil data")