import numpy as np
import pandas as pd
from utils.logger import get_logger

log = get_logger("FeatureEngineering")

FEATURE_NAMES = [
    "subskill_overlap",
    "skill_category_match",
    "experience_score",
    "rating_score",
    "review_credibility",
    "success_rate",
    "same_area",
    "bid_fit",
    "required_subskills_count",
    "worker_subskills_count",
    "experience_bucket",
    "is_new_worker",
]

FEATURE_DESCRIPTIONS = {
    "subskill_overlap":         "Fraction of required subskills worker has",
    "skill_category_match":     "Worker's trade matches job trade (0 or 1)",
    "experience_score":         "Years experience normalized 0-1 (cap 10yr)",
    "rating_score":             "Average rating normalized 0-1 (0-5 scale)",
    "review_credibility":       "Review count credibility (log-normalized)",
    "success_rate":             "Fraction of past bids that were accepted",
    "same_area":                "Worker and job in same area (0 or 1)",
    "bid_fit":                  "How well past bids fit job salary range",
    "required_subskills_count": "How many subskills job requires (normalized)",
    "worker_subskills_count":   "How many subskills worker has (normalized)",
    "experience_bucket":        "0=new, 0.33=junior, 0.66=mid, 1.0=senior",
    "is_new_worker":            "1 if worker has no reviews yet",
}


def extract_features_from_request(data: dict) -> np.ndarray:
    """
    Convert JSON request from Spring Boot into ML feature vector.
    
    Input JSON structure:
    {
      "workerSubskillIds":     [1, 2, 3],
      "requiredSubskillIds":   [1, 2, 4, 5],
      "workerSkillIds":        [1, 3],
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
    worker_subs   = set(data.get("workerSubskillIds",   []))
    required_subs = set(data.get("requiredSubskillIds", []))
    worker_skills = set(data.get("workerSkillIds",      []))
    job_skill     = data.get("jobSkillId", -1)

    # 1. Subskill overlap ratio
    if required_subs:
        subskill_overlap = len(worker_subs & required_subs) / len(required_subs)
    else:
        subskill_overlap = 1.0

    # 2. Skill category match
    skill_match = 1.0 if job_skill in worker_skills else 0.0

    # 3. Experience score (normalized, cap at 10 years)
    exp_years      = data.get("workerExperienceYears", 0) or 0
    experience_score = min(exp_years, 10) / 10.0

    # 4. Rating score (0-5 → 0-1)
    rating         = data.get("workerAverageRating", 0.0) or 0.0
    rating_score   = min(rating, 5.0) / 5.0

    # 5. Review credibility (log scale)
    # 0 reviews → 0.0, 5 reviews → 0.47, 20+ reviews → ~1.0
    reviews        = data.get("workerTotalReviews", 0) or 0
    review_cred    = np.log1p(reviews) / np.log1p(25)
    review_cred    = min(review_cred, 1.0)

    # 6. Success rate (fraction of bids accepted)
    success        = data.get("workerSuccessRate", 0.5) or 0.5
    success        = max(0.0, min(1.0, success))

    # 7. Location match
    w_area = (data.get("workerArea", "") or "").strip().lower()
    j_area = (data.get("jobArea",    "") or "").strip().lower()
    same_area = 1.0 if (w_area and j_area and w_area == j_area) else 0.0

    # 8. Bid fit score
    sal_min   = data.get("jobSalaryMin", 0)     or 0
    sal_max   = data.get("jobSalaryMax", 99999) or 99999
    past_bid  = data.get("workerPastBidAmount", 0) or 0

    if sal_max > sal_min and past_bid > 0:
        market_rate = (sal_min + sal_max) / 2
        bid_fit = 1.0 - abs(past_bid - market_rate) / (sal_max - sal_min)
        bid_fit = max(0.0, min(1.0, bid_fit))
    else:
        bid_fit = 0.5   # neutral when unknown

    # 9. Required subskills count (how demanding is the job)
    req_count      = min(len(required_subs), 10) / 10.0

    # 10. Worker subskills count (how skilled is the worker)
    worker_count   = min(len(worker_subs), 10) / 10.0

    # 11. Experience bucket (categorical → ordinal)
    if exp_years == 0:
        exp_bucket = 0.0
    elif exp_years <= 2:
        exp_bucket = 0.33
    elif exp_years <= 5:
        exp_bucket = 0.66
    else:
        exp_bucket = 1.0

    # 12. Is new worker (no reviews at all)
    is_new = 1.0 if reviews == 0 else 0.0

    features = np.array([[
        subskill_overlap,    # most important
        skill_match,
        experience_score,
        rating_score,
        review_cred,
        success,
        same_area,
        bid_fit,
        req_count,
        worker_count,
        exp_bucket,
        is_new,
    ]])

    return features


def extract_features_from_dataframe(df: pd.DataFrame) -> np.ndarray:
    """
    Extract features from training dataset CSV.
    Maps CSV columns → same feature vector as API requests.
    """
    X = np.column_stack([
        df["subskill_overlap"].fillna(0).values,
        df["skill_category_match"].fillna(0).values,
        (df["experience_years"].fillna(0).clip(0, 10) / 10.0).values,
        (df["avg_rating"].fillna(0).clip(0, 5) / 5.0).values,
        (np.log1p(df["total_reviews"].fillna(0)) / np.log1p(25)).clip(0, 1).values,
        df["success_rate"].fillna(0.5).clip(0, 1).values,
        df["same_area"].fillna(0).values,
        df["bid_fit"].fillna(0.5).values,
        (df["required_subskills"].fillna(1).clip(1, 10) / 10.0).values,
        (df["worker_subskills"].fillna(1).clip(1, 10) / 10.0).values,
        pd.cut(df["experience_years"].fillna(0),
               bins=[-1, 0, 2, 5, 100],
               labels=[0.0, 0.33, 0.66, 1.0]).astype(float).values,
        (df["total_reviews"].fillna(0) == 0).astype(float).values,
    ])
    return X