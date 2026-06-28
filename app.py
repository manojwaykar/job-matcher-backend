import os
import time
from flask import Flask, request, jsonify
from flask_cors import CORS

from config import Config
from utils.logger import get_logger
from data.generator import generate_dataset, save_dataset, load_dataset
from model.trainer import MatchModelTrainer
from model.predictor import MatchPredictor
from model.features import (
    FEATURE_NAMES, FEATURE_DESCRIPTIONS,
    extract_features_from_dataframe)

import numpy as np

log = get_logger("JobSyncMatchService")

app   = Flask(__name__)
cfg   = Config()
CORS(app, origins=["http://localhost:8080",
                   "http://localhost:5173",
                   "http://localhost:3000"])

# Global instances
trainer   = MatchModelTrainer(cfg)
predictor = None

# ── STARTUP ────────────────────────────────────────────────────────
def startup():
    global predictor
    log.info("=" * 55)
    log.info("  JobSync AI Match Service Starting")
    log.info("=" * 55)

    os.makedirs("model/saved", exist_ok=True)
    os.makedirs("data",        exist_ok=True)

    # Try loading existing model
    if trainer.load():
        log.info("Loaded existing model from disk")
    else:
        log.info("No saved model found — training from scratch")

        # Generate + save dataset
        log.info(f"Generating {cfg.SYNTHETIC_SAMPLES} samples...")
        df = generate_dataset(
            n_samples    = cfg.SYNTHETIC_SAMPLES,
            random_state = cfg.RANDOM_STATE
        )
        save_dataset(df, cfg.DATASET_PATH)

        # Train model
        metrics = trainer.train(df)
        log.info(f"Training complete: MAE={metrics['mae']}, "
                 f"R2={metrics['r2']}")

    predictor = MatchPredictor(trainer)
    log.info("Match service ready")
    log.info("=" * 55)


# ── MIDDLEWARE ─────────────────────────────────────────────────────
def require_api_key():
    """Optional API key check — only if configured"""
    if not cfg.API_KEY:
        return None
    key = request.headers.get("X-API-Key") or \
          request.headers.get("Authorization", "").replace("Bearer ", "")
    if key != cfg.API_KEY:
        return jsonify({"error": "Invalid API key"}), 401
    return None


# ── ROUTES ─────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Health check — Spring Boot calls this on startup"""
    return jsonify({
        "status":    "ok",
        "service":   "JobSync Match Service",
        "modelReady": predictor is not None,
        "modelType":  type(trainer.model).__name__
                      if trainer.model else None,
        "metrics":   trainer.metrics,
    })


@app.route("/predict-match", methods=["POST"])
def predict_match():
    """
    Main endpoint — called from Spring Boot MatchService.java
    
    Request body:
    {
      "workerSubskillIds":     [1, 2, 3],
      "requiredSubskillIds":   [1, 2, 4, 5],
      "workerSkillIds":        [1],
      "jobSkillId":            1,
      "workerExperienceYears": 3,
      "workerAverageRating":   4.2,
      "workerTotalReviews":    8,
      "workerSuccessRate":     0.81,
      "workerArea":            "Tonk",
      "jobArea":               "Tonk",
      "jobSalaryMin":          100,
      "jobSalaryMax":          500,
      "workerPastBidAmount":   350
    }
    """
    auth_error = require_api_key()
    if auth_error: return auth_error

    if predictor is None:
        return jsonify({"error": "Model not ready"}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "Empty request body"}), 400

    # Validate minimum required fields
    if not data.get("workerSubskillIds") is not None:
        return jsonify({"error": "workerSubskillIds required"}), 400
    if not data.get("requiredSubskillIds") is not None:
        return jsonify({"error": "requiredSubskillIds required"}), 400

    try:
        start  = time.time()
        result = predictor.predict(data)
        elapsed= round((time.time() - start) * 1000, 2)
        result["latencyMs"] = elapsed
        return jsonify(result)
    except Exception as e:
        log.error(f"Prediction failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    """Batch prediction — multiple workers for one job"""
    auth_error = require_api_key()
    if auth_error: return auth_error

    if predictor is None:
        return jsonify({"error": "Model not ready"}), 503

    data = request.get_json()
    if not data or "requests" not in data:
        return jsonify({"error": "Expected {requests: [...]}"}), 400

    requests_list = data["requests"]
    if len(requests_list) > 100:
        return jsonify({"error": "Max 100 requests per batch"}), 400

    try:
        start   = time.time()
        results = predictor.predict_batch(requests_list)
        elapsed = round((time.time() - start) * 1000, 2)
        return jsonify({
            "results":   results,
            "count":     len(results),
            "latencyMs": elapsed,
        })
    except Exception as e:
        log.error(f"Batch prediction failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/retrain", methods=["POST"])
def retrain():
    """
    Retrain model with real JobSync application data.
    Call this from admin dashboard after collecting 500+ bids.
    
    Request body:
    {
      "trainingData": [
        {
          "workerSubskillIds":     [1,2,3],
          "requiredSubskillIds":   [1,2,4],
          "workerSkillIds":        [1],
          "jobSkillId":            1,
          "workerExperienceYears": 2,
          "workerAverageRating":   4.1,
          "workerTotalReviews":    5,
          "workerSuccessRate":     0.7,
          "workerArea":            "Tonk",
          "jobArea":               "Tonk",
          "jobSalaryMin":          100,
          "jobSalaryMax":          400,
          "workerPastBidAmount":   250,
          "wasHired":              true,
          "finalRating":           4
        }
      ]
    }
    """
    auth_error = require_api_key()
    if auth_error: return auth_error

    data = request.get_json()
    if not data or "trainingData" not in data:
        return jsonify({"error": "trainingData required"}), 400

    real_data = data["trainingData"]

    if len(real_data) < cfg.MIN_SAMPLES_RETRAIN:
        return jsonify({
            "error": f"Need at least {cfg.MIN_SAMPLES_RETRAIN} samples",
            "provided": len(real_data)
        }), 400

    try:
        log.info(f"Retraining with {len(real_data)} real samples...")

        # Convert real data to training DataFrame
        import pandas as pd
        from model.features import extract_features_from_request

        rows = []
        for d in real_data:
            features = extract_features_from_request(d).flatten()

            # Compute match score from outcome
            was_hired    = d.get("wasHired", False)
            final_rating = d.get("finalRating", 0) or 0

            # Derive score from outcome
            # hired + high rating → high score
            # not hired → lower score
            if was_hired:
                base  = 60 + (final_rating / 5.0) * 35
            else:
                base  = 20 + features[0] * 30

            import numpy as np
            score = float(np.clip(
                base + np.random.normal(0, 5), 0, 100))

            rows.append({
                "subskill_overlap":     features[0],
                "skill_category_match": features[1],
                "experience_years":     d.get("workerExperienceYears", 0),
                "avg_rating":           d.get("workerAverageRating",   0),
                "total_reviews":        d.get("workerTotalReviews",    0),
                "success_rate":         d.get("workerSuccessRate",   0.5),
                "same_area":            features[6],
                "bid_fit":              features[7],
                "required_subskills":   len(d.get("requiredSubskillIds", [])),
                "worker_subskills":     len(d.get("workerSubskillIds",   [])),
                "match_score":          score,
                "was_hired":            int(was_hired),
                "final_rating":         final_rating,
            })

        df      = pd.DataFrame(rows)
        metrics = trainer.train(df)

        global predictor
        predictor = MatchPredictor(trainer)

        log.info("Retraining complete")
        return jsonify({
            "message":  "Model retrained successfully",
            "samples":  len(real_data),
            "metrics":  metrics,
        })

    except Exception as e:
        log.error(f"Retrain failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/explain", methods=["POST"])
def explain():
    """
    Explain why a worker got their match score.
    Returns human-readable explanation.
    """
    if predictor is None:
        return jsonify({"error": "Model not ready"}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "Empty body"}), 400

    try:
        result = predictor.predict(data)
        score  = result["matchPercent"]
        bd     = result["breakdown"]

        # Generate natural language explanation
        reasons = []

        overlap = int(bd["subskillOverlap"].replace("%", ""))
        if overlap >= 80:
            reasons.append("has most of the required subskills")
        elif overlap >= 50:
            reasons.append("has some of the required subskills")
        else:
            reasons.append("is missing many required subskills")

        if bd["skillCategoryMatch"] == "Yes":
            reasons.append("works in the same trade category")
        else:
            reasons.append("works in a different trade")

        exp_score = int(bd["experienceScore"].replace("%", ""))
        if exp_score >= 50:
            reasons.append("has good experience")
        elif exp_score > 0:
            reasons.append("has some experience")
        else:
            reasons.append("is a new worker")

        rating = int(bd["ratingScore"].replace("%", ""))
        if rating >= 80:
            reasons.append("has excellent ratings")
        elif rating >= 60:
            reasons.append("has good ratings")
        elif rating > 0:
            reasons.append("has average ratings")

        if bd["locationMatch"] == "Yes":
            reasons.append("is in the same area as the job")
        else:
            reasons.append("is in a different area")

        # Summary sentence
        if score >= 75:
            summary = (f"Strong match ({score}%). This worker "
                       + " and ".join(reasons[:3]) + ".")
        elif score >= 50:
            summary = (f"Moderate match ({score}%). This worker "
                       + " and ".join(reasons[:2])
                       + ", but " + reasons[-1] + ".")
        else:
            summary = (f"Weak match ({score}%). This worker "
                       + reasons[0] + ".")

        result["explanation"] = summary
        result["reasons"]     = reasons
        return jsonify(result)

    except Exception as e:
        log.error(f"Explain failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/dataset/stats", methods=["GET"])
def dataset_stats():
    """View current training dataset statistics"""
    try:
        import pandas as pd
        if not os.path.exists(cfg.DATASET_PATH):
            return jsonify({"error": "No dataset found"}), 404

        df    = load_dataset(cfg.DATASET_PATH)
        stats = {
            "total_rows":      len(df),
            "columns":         list(df.columns),
            "hire_rate":       round(df["was_hired"].mean(), 3),
            "avg_match_score": round(df["match_score"].mean(), 2),
            "score_std":       round(df["match_score"].std(), 2),
            "skill_dist":      df["skill_name"].value_counts().to_dict(),
            "area_dist":       df["worker_area"].value_counts().head(5).to_dict(),
            "score_buckets": {
                "partial (0-49)":   int((df["match_score"] < 50).sum()),
                "good (50-74)":     int(((df["match_score"] >= 50) & (df["match_score"] < 75)).sum()),
                "excellent (75+)":  int((df["match_score"] >= 75).sum()),
            }
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/model/info", methods=["GET"])
def model_info():
    """Return model metadata and feature importance"""
    if not trainer.is_ready():
        return jsonify({"error": "Model not loaded"}), 503

    return jsonify({
        "modelType":          type(trainer.model).__name__,
        "metrics":            trainer.metrics,
        "features":           FEATURE_NAMES,
        "featureDescriptions":FEATURE_DESCRIPTIONS,
    })


@app.route("/test", methods=["GET"])
def test_prediction():
    """Quick test endpoint with sample data"""
    if predictor is None:
        return jsonify({"error": "Model not ready"}), 503

    sample = {
        "workerSubskillIds":     [1, 2, 3],
        "requiredSubskillIds":   [1, 2, 4, 5],
        "workerSkillIds":        [1],
        "jobSkillId":            1,
        "workerExperienceYears": 3,
        "workerAverageRating":   4.2,
        "workerTotalReviews":    8,
        "workerSuccessRate":     0.81,
        "workerArea":            "Tonk",
        "jobArea":               "Tonk",
        "jobSalaryMin":          100,
        "jobSalaryMax":          500,
        "workerPastBidAmount":   300,
    }

    result = predictor.predict(sample)
    result["sampleInput"] = sample
    return jsonify(result)


# ── START ──────────────────────────────────────────────────────────
startup()

if __name__ == "__main__":
    app.run(
        host  = cfg.HOST,
        port  = cfg.PORT,
        debug = cfg.DEBUG,
    )