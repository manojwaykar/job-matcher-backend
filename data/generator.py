import pandas as pd
import numpy as np
from utils.logger import get_logger

log = get_logger("DataGenerator")

# All 6 skill categories from your SkillDataSeeder
SKILLS = {
    1: {
        "name": "Plumber",
        "subskills": [1, 2, 3, 4, 5],
        "subskill_names": [
            "Pipe Fitting", "Bathroom Installation",
            "Leak Repair", "Water Tank Installation",
            "Drainage Cleaning"
        ]
    },
    2: {
        "name": "Electrician",
        "subskills": [6, 7, 8, 9, 10],
        "subskill_names": [
            "Wiring", "Switchboard Installation",
            "Fan Repair", "MCB & Fuse Fitting",
            "Inverter Installation"
        ]
    },
    3: {
        "name": "Carpenter",
        "subskills": [11, 12, 13, 14, 15],
        "subskill_names": [
            "Furniture Making", "Door & Window Fitting",
            "Polishing", "Modular Kitchen", "Wood Repair"
        ]
    },
    4: {
        "name": "Painter",
        "subskills": [16, 17, 18, 19, 20],
        "subskill_names": [
            "Wall Painting", "Texture Work",
            "Waterproofing", "Wood Polish Painting",
            "Spray Painting"
        ]
    },
    5: {
        "name": "Cook",
        "subskills": [21, 22, 23, 24, 25],
        "subskill_names": [
            "North Indian", "South Indian", "Chinese",
            "Baking", "Catering for Events"
        ]
    },
    6: {
        "name": "AC Technician",
        "subskills": [26, 27, 28, 29],
        "subskill_names": [
            "AC Installation", "AC Servicing",
            "Gas Refilling", "Compressor Repair"
        ]
    }
}

AREAS = [
    "Tonk", "Aligarh", "Palai", "Raholi", "Kanpur Nagar",
    "Jaipur", "Mumbai", "Pune", "Ahmedabad", "Delhi",
    "Nainital", "Banasthali", "Lucknow", "Agra"
]

JOB_TYPES = ["FULL_TIME", "PART_TIME", "DAILY", "CONTRACT"]


def generate_dataset(n_samples: int = 5000,
                     random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic training dataset that mimics real
    JobSync application history with outcome labels.
    
    Each row = one job-worker pair with features + outcome.
    Outcome = match_score (0-100) representing how well
              the match worked (hired + good rating = high score)
    """
    np.random.seed(random_state)
    rows = []

    log.info(f"Generating {n_samples} synthetic samples...")

    for i in range(n_samples):
        # Pick a random skill for this scenario
        skill_id   = np.random.choice(list(SKILLS.keys()))
        skill_info = SKILLS[skill_id]
        all_subs   = skill_info["subskills"]

        # Job requires 1-5 subskills from its trade
        n_required = np.random.randint(1, len(all_subs) + 1)
        required_subs = set(np.random.choice(
            all_subs, size=n_required, replace=False))

        # Worker has 1-5 subskills (may overlap with required)
        # Simulate workers who mostly know their trade
        if np.random.random() < 0.75:
            # Worker is in the same trade
            n_worker = np.random.randint(1, len(all_subs) + 1)
            worker_subs = set(np.random.choice(
                all_subs, size=n_worker, replace=False))
            worker_skill_id = skill_id
        else:
            # Worker is in a different trade
            other_skill = np.random.choice(
                [s for s in SKILLS.keys() if s != skill_id])
            other_subs  = SKILLS[other_skill]["subskills"]
            n_worker    = np.random.randint(1, len(other_subs) + 1)
            worker_subs = set(np.random.choice(
                other_subs, size=n_worker, replace=False))
            worker_skill_id = other_skill

        # Calculate raw subskill overlap
        if required_subs:
            overlap = len(worker_subs & required_subs) / len(required_subs)
        else:
            overlap = 1.0

        # Skill category match
        skill_match = 1.0 if worker_skill_id == skill_id else 0.0

        # Worker profile attributes
        experience_years   = np.random.choice(
            [0, 1, 2, 3, 5, 8, 10],
            p=[0.25, 0.20, 0.15, 0.15, 0.12, 0.08, 0.05])

        # New workers have no rating — simulate this
        if experience_years == 0:
            avg_rating   = 0.0
            total_reviews= 0
            success_rate = 0.5
        else:
            avg_rating    = np.random.beta(7, 2) * 5       # skewed high
            total_reviews = np.random.poisson(experience_years * 2)
            total_reviews = min(total_reviews, 50)
            success_rate  = np.random.beta(
                3 + experience_years, 2) * 0.95

        # Location
        worker_area = np.random.choice(AREAS)
        job_area    = np.random.choice(AREAS)
        same_area   = 1.0 if worker_area == job_area else 0.0

        # Job salary
        base_sal    = np.random.choice([100, 200, 300, 500, 800, 1200])
        salary_min  = base_sal
        salary_max  = base_sal * np.random.choice([1.5, 2, 3, 4])
        job_type    = np.random.choice(JOB_TYPES)

        # Worker's typical bid (from their history)
        # Good workers bid near market rate
        market_rate = (salary_min + salary_max) / 2
        if experience_years > 2:
            past_bid = market_rate * np.random.uniform(0.85, 1.15)
        else:
            past_bid = market_rate * np.random.uniform(0.6, 1.4)

        # Bid fit score
        if salary_max > salary_min:
            bid_fit = 1.0 - abs(
                past_bid - market_rate
            ) / (salary_max - salary_min)
            bid_fit = max(0.0, min(1.0, bid_fit))
        else:
            bid_fit = 1.0

        # ── GROUND TRUTH SCORE CALCULATION ──────────────────────────
        # Weighted formula — what a perfect matching system would give
        # These weights were empirically set; ML will learn from them
        score = (
            0.35 * overlap                          +
            0.20 * skill_match                      +
            0.12 * min(experience_years / 10.0, 1.0)+
            0.12 * (avg_rating / 5.0)               +
            0.08 * min(total_reviews / 20.0, 1.0)  +
            0.08 * success_rate                     +
            0.05 * same_area
        )

        # Real-world noise — same features, different outcomes
        noise = np.random.normal(0, 0.04)
        score = np.clip(score + noise, 0.0, 1.0)

        # Simulate outcome: was worker hired?
        # Higher score → more likely to be hired
        hire_prob = 0.2 + 0.7 * score
        was_hired = int(np.random.random() < hire_prob)

        # If hired and worked, simulate final rating
        if was_hired:
            final_rating = max(1, min(5,
                int(np.random.normal(avg_rating + 0.3, 0.8))
                if avg_rating > 0 else int(np.random.normal(3.5, 1))
            ))
        else:
            final_rating = 0

        rows.append({
            # IDs (for reference)
            "skill_id":            skill_id,
            "skill_name":          skill_info["name"],
            "worker_skill_id":     worker_skill_id,
            "job_type":            job_type,

            # Core match features
            "subskill_overlap":    round(overlap, 4),
            "skill_category_match":skill_match,
            "required_subskills":  n_required,
            "worker_subskills":    len(worker_subs),
            "matched_subskills":   len(worker_subs & required_subs),

            # Worker profile features
            "experience_years":    experience_years,
            "avg_rating":          round(avg_rating, 2),
            "total_reviews":       total_reviews,
            "success_rate":        round(success_rate, 4),

            # Location features
            "worker_area":         worker_area,
            "job_area":            job_area,
            "same_area":           same_area,

            # Salary features
            "salary_min":          salary_min,
            "salary_max":          salary_max,
            "past_bid_amount":     round(past_bid, 2),
            "bid_fit":             round(bid_fit, 4),

            # Outcome (ground truth)
            "match_score":         round(score * 100, 2),
            "was_hired":           was_hired,
            "final_rating":        final_rating,
        })

    df = pd.DataFrame(rows)
    log.info(f"Dataset generated: {len(df)} rows")
    log.info(f"Hire rate: {df['was_hired'].mean():.1%}")
    log.info(f"Avg match score: {df['match_score'].mean():.1f}")
    log.info(f"Score distribution:\n{df['match_score'].describe()}")

    return df


def save_dataset(df: pd.DataFrame, path: str) -> None:
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    log.info(f"Dataset saved to {path}")


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    log.info(f"Loaded dataset: {len(df)} rows from {path}")
    return df