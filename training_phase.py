class TrainingPhase:
    def __init__(self, phase="exploration"):
        self.phase = phase
        self.phases = {
            "exploration": {
                "min_confidence": 0.50,
                "max_trades_per_day": 3,
                "stop_loss": 0.08,
                "take_profit": 0.12,
            },
            "learning": {
                "min_confidence": 0.55,
                "max_trades_per_day": 2,
                "stop_loss": 0.06,
                "take_profit": 0.10,
            },
            "optimization": {
                "min_confidence": 0.60,
                "max_trades_per_day": 2,
                "stop_loss": 0.05,
                "take_profit": 0.08,
            },
            "mastery": {
                "min_confidence": 0.65,
                "max_trades_per_day": 1,
                "stop_loss": 0.04,
                "take_profit": 0.06,
            },
        }

    def get_params(self):
        return self.phases.get(self.phase, self.phases["exploration"])

    def advance_phase(self, win_rate, total_trades):
        """Advance to next phase berdasarkan performance"""
        if total_trades < 20:
            return "exploration"
        elif total_trades < 50:
            return "learning"
        elif win_rate > 0.55:
            return "optimization"
        elif win_rate > 0.60:
            return "mastery"
        else:
            return self.phase
