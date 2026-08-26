"""Every path the app uses, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FRONTEND_DIR = ROOT / "frontend"
DATA_DIR = ROOT / "data"
FEATURES_DIR = DATA_DIR / "features"          # feature databases live here
SESSIONS_DIR = DATA_DIR / "sessions"          # one folder per uploaded dataset
RUNS_DIR = DATA_DIR / "runs"                  # one folder per pipeline run
CACHE_DIR = DATA_DIR / "cache"                # content-addressed step cache
SAVED_MODELS_DIR = DATA_DIR / "saved_models"  # user-kept model bundles
REQUESTS_DIR = DATA_DIR / "calculation_requests"  # descriptor jobs to compute

for _d in (FEATURES_DIR, SESSIONS_DIR, RUNS_DIR, CACHE_DIR, SAVED_MODELS_DIR, REQUESTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
