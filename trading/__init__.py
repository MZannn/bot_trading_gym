# trading/__init__.py
from .trading_system import TradingSystem
from .risk_management import RiskManagement

# Try to import new modules
try:
    from .optimized_trading_system import OptimizedTradingSystem

    HAS_OPTIMIZED_SYSTEM = True
except ImportError:
    HAS_OPTIMIZED_SYSTEM = False
    OptimizedTradingSystem = None

__all__ = [
    "TradingSystem",
    "RiskManagement",
    "OptimizedTradingSystem",
    "HAS_OPTIMIZED_SYSTEM",
]
