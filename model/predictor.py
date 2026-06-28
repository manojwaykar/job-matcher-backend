import numpy as np
from model.features import (
    FEATURE_NAMES, FEATURE_DESCRIPTIONS,
    extract_features_from_request)
from utils.logger import get_logger

log = get_logger("Predictor")


class MatchPredictor:

    def __init__(self, trainer):
        self.trainer = trainer

    def predict(self, data: dict) -> dict:
        if not self.trainer.is_ready():
            raise RuntimeError("Model not loaded")

        features = extract_features_from_request(data)
        scaled   = self.trainer.scaler.transform(features)
        score    = self.trainer.model.predict(scaled)[0]
        score    = float(np.clip(score, 0, 100))

        # Build detailed breakdown
        f = features[0]
        breakdown = {
            "subskillOverlap":    f"{round(f[0] * 100)}%",
            "skillCategoryMatch": "Yes" if f[1] == 1.0 else "No",
            "experienceScore":    f"{round(f[2] * 100)}%",
            "ratingScore":        f"{round(f[3] * 100)}%",
            "reviewCredibility":  f"{round(f[4] * 100)}%",
            "successRate":        f"{round(f[5] * 100)}%",
            "locationMatch":      "Yes" if f[6] == 1.0 else "No",
            "bidFit":             f"{round(f[7] * 100)}%",
        }

        # Feature importances from model
        if hasattr(self.trainer.model, "feature_importances_"):
            importances = {
                FEATURE_NAMES[i]: round(float(v), 3)
                for i, v in enumerate(
                    self.trainer.model.feature_importances_)
            }
        else:
            importances = {}

        result = {
            "matchPercent":       round(score),
            "matchScore":         round(score, 2),
            "matchTier":          self._get_tier(score),
            "matchLabel":         self._get_label(score),
            "breakdown":          breakdown,
            "featureImportances": importances,
            "modelType":          type(self.trainer.model).__name__,
        }

        log.debug(f"Prediction: {round(score)}% ({result['matchTier']})")
        return result

    def predict_batch(self, requests: list) -> list:
        return [self.predict(r) for r in requests]

    def _get_tier(self, score: float) -> str:
        if score >= 75: return "EXCELLENT"
        if score >= 50: return "GOOD"
        return "PARTIAL"

    def _get_label(self, score: float) -> str:
        if score >= 75: return "Excellent Match"
        if score >= 50: return "Good Match"
        return "Partial Match"