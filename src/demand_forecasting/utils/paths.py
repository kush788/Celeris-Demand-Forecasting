from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_FEATURES = PROJECT_ROOT / "data" / "features"
DATA_FORECASTS = PROJECT_ROOT / "data" / "forecasts"
REPORTS = PROJECT_ROOT / "reports"
MODELS = PROJECT_ROOT / "models"

for directory in [DATA_INTERIM, DATA_PROCESSED, DATA_FEATURES,
                  DATA_FORECASTS, REPORTS, MODELS]:
    directory.mkdir(parents=True, exist_ok=True)
