import os

class Config:
    # Server
    HOST             = os.getenv("HOST", "0.0.0.0")
    PORT             = int(os.getenv("PORT", 5000))
    DEBUG            = os.getenv("DEBUG", "false").lower() == "true"

    # Model
    MODEL_PATH       = os.getenv("MODEL_PATH", "model/saved/match_model.pkl")
    SCALER_PATH      = os.getenv("SCALER_PATH", "model/saved/scaler.pkl")
    ENCODER_PATH     = os.getenv("ENCODER_PATH", "model/saved/encoder.pkl")

    # Dataset
    DATASET_PATH     = os.getenv("DATASET_PATH", "data/jobsync_dataset.csv")
    SYNTHETIC_SAMPLES = int(os.getenv("SYNTHETIC_SAMPLES", "5000"))

    # Training
    MIN_SAMPLES_RETRAIN = int(os.getenv("MIN_SAMPLES_RETRAIN", "100"))
    TEST_SIZE           = float(os.getenv("TEST_SIZE", "0.2"))
    RANDOM_STATE        = int(os.getenv("RANDOM_STATE", "42"))

    # API
    API_KEY = os.getenv("API_KEY", "jobsync-secret-key-2026")