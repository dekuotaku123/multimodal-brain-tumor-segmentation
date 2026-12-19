import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Settings:
    def __init__(self):
        self.model_checkpoint = Path(os.getenv("MODEL_CHECKPOINT", ROOT / "artifacts" / "checkpoints" / "deploy" / "model.pt"))
        self.results_dir = Path(os.getenv("RESULTS_DIR", ROOT / "artifacts" / "predictions" / "api"))
        self.samples_dir = Path(os.getenv("SAMPLES_DIR", ROOT / "artifacts" / "samples"))
        self.device = os.getenv("DEVICE") or None  # "cuda" | "cpu" | None=auto
        self.max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "200"))
        self.cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:8080").split(",") if o.strip()]
        self.max_results = int(os.getenv("MAX_RESULTS", "50"))


settings = Settings()
