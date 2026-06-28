import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from model.features import (
    FEATURE_NAMES, extract_features_from_dataframe)
from utils.logger import get_logger

log = get_logger("ModelTrainer")


class MatchModelTrainer:

    def __init__(self, config):
        self.config     = config
        self.model      = None
        self.scaler     = None
        self.metrics    = {}

        os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    def train(self, df: pd.DataFrame) -> dict:
        log.info(f"Training on {len(df)} samples...")

        X = extract_features_from_dataframe(df)
        y = df["match_score"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size   = self.config.TEST_SIZE,
            random_state= self.config.RANDOM_STATE
        )

        log.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled  = self.scaler.transform(X_test)

        # Choose best available model
        if XGBOOST_AVAILABLE:
            log.info("Using XGBoost Regressor")
            self.model = XGBRegressor(
                n_estimators      = 300,
                max_depth         = 6,
                learning_rate     = 0.05,
                subsample         = 0.8,
                colsample_bytree  = 0.8,
                min_child_weight  = 3,
                reg_alpha         = 0.1,
                reg_lambda        = 1.0,
                random_state      = self.config.RANDOM_STATE,
                n_jobs            = -1,
                verbosity         = 0,
            )
        else:
            log.info("Using Random Forest Regressor (XGBoost not available)")
            self.model = RandomForestRegressor(
                n_estimators  = 200,
                max_depth     = 8,
                min_samples_split = 5,
                min_samples_leaf  = 2,
                max_features  = "sqrt",
                random_state  = self.config.RANDOM_STATE,
                n_jobs        = -1,
            )

        # Train
        self.model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred     = self.model.predict(X_test_scaled)
        y_pred     = np.clip(y_pred, 0, 100)

        mae        = mean_absolute_error(y_test, y_pred)
        r2         = r2_score(y_test, y_pred)

        # Cross-validation
        cv_scores  = cross_val_score(
            self.model, X_train_scaled, y_train,
            cv=5, scoring="r2")

        # Feature importances
        if hasattr(self.model, "feature_importances_"):
            importances = dict(zip(
                FEATURE_NAMES,
                [round(float(x), 4)
                 for x in self.model.feature_importances_]
            ))
            sorted_imp = sorted(
                importances.items(), key=lambda x: x[1], reverse=True)
            log.info("Feature importances:")
            for feat, imp in sorted_imp:
                log.info(f"  {feat:30s}: {imp:.4f}")
        else:
            importances = {}

        self.metrics = {
            "mae":              round(mae, 3),
            "r2":               round(r2, 4),
            "cv_r2_mean":       round(cv_scores.mean(), 4),
            "cv_r2_std":        round(cv_scores.std(), 4),
            "train_samples":    len(X_train),
            "test_samples":     len(X_test),
            "model_type":       type(self.model).__name__,
            "feature_importances": importances,
        }

        log.info(f"MAE: {mae:.2f} points")
        log.info(f"R2 score: {r2:.4f}")
        log.info(f"CV R2: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Save
        self._save()
        return self.metrics

    def _save(self):
        joblib.dump(self.model,  self.config.MODEL_PATH)
        joblib.dump(self.scaler, self.config.SCALER_PATH)
        log.info(f"Model saved to {self.config.MODEL_PATH}")
        log.info(f"Scaler saved to {self.config.SCALER_PATH}")

    def load(self) -> bool:
        try:
            if (os.path.exists(self.config.MODEL_PATH)
                    and os.path.exists(self.config.SCALER_PATH)):
                self.model  = joblib.load(self.config.MODEL_PATH)
                self.scaler = joblib.load(self.config.SCALER_PATH)
                log.info("Model and scaler loaded from disk")
                return True
            return False
        except Exception as e:
            log.error(f"Failed to load model: {e}")
            return False

    def is_ready(self) -> bool:
        return self.model is not None and self.scaler is not None