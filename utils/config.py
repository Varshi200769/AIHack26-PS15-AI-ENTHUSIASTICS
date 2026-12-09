"""All settings in one place: file paths, risk rules and colours."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

DEFAULT_DATA = RAW_DIR / "KaggleV2-May-2016.csv"
MODEL_PATH = MODEL_DIR / "noshow_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
SHAP_GLOBAL_PATH = MODEL_DIR / "shap_global.csv"
FAIRNESS_PATH = MODEL_DIR / "fairness.csv"
SCORED_PATH = PROCESSED_DIR / "scored_holdout.csv"

TARGET_AUC = 0.70          # hackathon requirement
# Risk levels are relative to the clinic's normal no-show rate (base rate).
LOW_MULT = 0.8             # Low  = below 0.8 x base rate
HIGH_MULT = 1.5            # High = at or above 1.5 x base rate
FAIR_GAP = 0.10            # fairness: max allowed gap in error rates between groups

BURGUNDY = "#641E32"
ORANGE = "#B84A24"
RISK_COLORS = {"Low": "#F3E3D0", "Medium": "#E8A25F", "High": "#FF6B35"}
