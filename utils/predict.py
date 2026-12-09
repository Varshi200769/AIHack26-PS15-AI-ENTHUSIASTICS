"""Prediction: load the trained model, score patients, assign risk levels."""
import joblib
import numpy as np
import pandas as pd

from .config import HIGH_MULT, LOW_MULT, MODEL_PATH
from .data import FEATURES, add_history, build_features, clean


class ModelNotTrainedError(RuntimeError):
    pass


def load_bundle():
    if not MODEL_PATH.exists():
        raise ModelNotTrainedError("No trained model found. Run: python -m models.train")
    return joblib.load(MODEL_PATH)


def make_thresholds(base_rate: float) -> dict:
    return {"low_max": LOW_MULT * base_rate, "high_min": HIGH_MULT * base_rate}


def risk_level(prob, th: dict):
    """Low / Medium / High for one probability or an array of them."""
    p = np.asarray(prob, dtype=float)
    out = np.where(p >= th["high_min"], "High", np.where(p < th["low_max"], "Low", "Medium"))
    return out if out.ndim else str(out)


def predict_proba(bundle, X: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(X[bundle["features"]])[:, 1]


def validate_single(inp: dict) -> list:
    """Return a list of plain-English problems with a manually entered patient."""
    errors = []
    if not 0 <= inp["Age"] <= 110:
        errors.append("Age must be between 0 and 110.")
    if inp["appt_date"] < inp["sched_date"]:
        errors.append("The visit date cannot be before the booking date.")
    if inp["prior_no_shows"] > inp["prior_appts"]:
        errors.append("Past no-shows cannot be more than past appointments.")
    return errors


def single_row(inp: dict, bundle) -> pd.DataFrame:
    prior_n, prior_ns = inp["prior_appts"], inp["prior_no_shows"]
    row = {
        "Age": inp["Age"], "Gender": {"Female": 0, "Male": 1}.get(inp["Gender"], np.nan),
        "Scholarship": inp["Scholarship"], "Hypertension": inp["Hypertension"],
        "Diabetes": inp["Diabetes"], "Alcoholism": inp["Alcoholism"],
        "Handicap": inp["Handicap"], "SMS_received": inp["SMS_received"],
        "lead_days": (pd.Timestamp(inp["appt_date"]) - pd.Timestamp(inp["sched_date"])).days,
        "appt_weekday": pd.Timestamp(inp["appt_date"]).dayofweek, "sched_hour": inp["sched_hour"],
        "prior_appts": prior_n, "prior_no_shows": prior_ns,
        "prior_noshow_rate": (prior_ns + 0.2 * 2) / (prior_n + 2),
        "neighbourhood_freq": bundle["hood_freq"].get(inp["Neighbourhood"], 0.0)}
    return pd.DataFrame([row])[FEATURES].astype(float)


def score_file(df_raw: pd.DataFrame, bundle) -> pd.DataFrame:
    """Score a whole uploaded table (cleans it first). Works with or without outcomes."""
    df = add_history(clean(df_raw, require_target=False))
    X = build_features(df, bundle["hood_freq"])
    df["risk_prob"] = predict_proba(bundle, X)
    df["risk_level"] = risk_level(df["risk_prob"].values, bundle["thresholds"])
    return df
