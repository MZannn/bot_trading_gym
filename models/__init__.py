# models/__init__.py
from .ensemble_model import EnsembleModel
from .model_trainer import ModelTrainer
from .learning_engine import LearningEngine
from .reinforcement_learning import SimpleRLTrader

# Try to import new modules
try:
    from .self_learning_model import SelfLearningTradingModel
    from .continuous_learner import ContinuousLearner

    HAS_SELF_LEARNING = True
except ImportError:
    HAS_SELF_LEARNING = False
    SelfLearningTradingModel = None
    ContinuousLearner = None

__all__ = [
    "EnsembleModel",
    "ModelTrainer",
    "LearningEngine",
    "SimpleRLTrader",
    "SelfLearningTradingModel",
    "ContinuousLearner",
    "HAS_SELF_LEARNING",
]
