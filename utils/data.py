"""Load, clean and turn raw appointment rows into model features."""
from pathlib import Path

import numpy as np
import pandas as pd

RENAME = {"Hipertension": "Hypertension", "Handcap": "Handicap", "No-show": "NoShow",
          "No_show": "NoShow", "PatientID": "PatientId", "Neighborhood": "Neighbourhood"}
REQUIRED = ["Gender", "ScheduledDay", "AppointmentDay", "Age"]
BINARY_COLS = ["Scholarship", "Hypertension", "Diabetes", "Alcoholism", "SMS_received"]
PRIOR_RATE, PRIOR_WEIGHT = 0.20, 2   # smoothing for patients with little history

FEATURES = ["Age", "Gender", "Scholarship", "Hypertension", "Diabetes", "Alcoholism",
            "Handicap", "SMS_received", "lead_days", "appt_weekday", "sched_hour",
            "prior_appts", "prior_no_shows", "prior_noshow_rate", "neighbourhood_freq"]

FEATURE_LABELS = {
    "Age": "Age", "Gender": "Gender", "Scholarship": "Welfare scholarship",
    "Hypertension": "Hypertension", "Diabetes": "Diabetes", "Alcoholism": "Alcoholism",
    "Handicap": "Handicap level", "SMS_received": "SMS reminder received",
    "lead_days": "Days between booking and visit", "appt_weekday": "Weekday of visit",
    "sched_hour": "Hour of booking", "prior_appts": "Past appointments",
    "prior_no_shows": "Past no-shows", "prior_noshow_rate": "Past no-show rate",
    "neighbourhood_freq": "Neighbourhood size"}


class DataError(ValueError):
    """Raised with a friendly message when the data cannot be used."""


def load_raw(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"Dataset not found: {path}. Download the Kaggle 'Medical Appointment "
                        f"No Shows' CSV and put it in data/raw/.")
    try:
        return pd.read_csv(path)
    except Exception as exc:  # corrupt file, wrong format ...
        raise DataError(f"Could not read {path.name}: {exc}") from exc


def clean(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Fix names, dates, missing values and impossible values."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {', '.join(missing)}")

    # Dates: unreadable dates are dropped, impossible ones (visit before booking) too.
    df["sched_dt"] = pd.to_datetime(df["ScheduledDay"], errors="coerce", utc=True).dt.tz_localize(None)
    df["appt_dt"] = pd.to_datetime(df["AppointmentDay"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["sched_dt", "appt_dt"]).copy()
    df["appt_date"] = df["appt_dt"].dt.normalize()
    df["sched_date"] = df["sched_dt"].dt.normalize()
    df["lead_days"] = (df["appt_date"] - df["sched_date"]).dt.days
    df = df[df["lead_days"] >= 0].copy()
    if df.empty:
        raise DataError("No valid rows left after cleaning. Check the date columns.")

    age = pd.to_numeric(df["Age"], errors="coerce")
    age = age.where((age >= 0) & (age <= 110))          # impossible ages -> missing
    df["Age"] = age.fillna(age.median() if age.notna().any() else 30)

    df["Gender_label"] = (df["Gender"].astype(str).str.strip().str.upper()
                          .map({"F": "Female", "M": "Male"}).fillna("Unknown"))
    df["Gender"] = df["Gender_label"].map({"Female": 0, "Male": 1})   # Unknown stays missing

    def column(name, default):   # optional columns may be missing in uploaded files
        return df[name] if name in df.columns else pd.Series(default, index=df.index)

    for col in BINARY_COLS:
        df[col] = pd.to_numeric(column(col, 0), errors="coerce").fillna(0).clip(0, 1).astype(int)
    df["Handicap"] = pd.to_numeric(column("Handicap", 0), errors="coerce").fillna(0).clip(0, 4).astype(int)
    df["Neighbourhood"] = column("Neighbourhood", "UNKNOWN").fillna("UNKNOWN").astype(str).str.strip().str.upper()
    df["PatientId"] = df["PatientId"].astype(str) if "PatientId" in df.columns else pd.Series(
        np.arange(len(df)).astype(str), index=df.index)
    if "AppointmentID" not in df.columns:
        df["AppointmentID"] = np.arange(len(df))

    df["sched_hour"] = df["sched_dt"].dt.hour
    df["appt_weekday"] = df["appt_dt"].dt.dayofweek

    if "NoShow" in df.columns:
        df["no_show"] = df["NoShow"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
    elif require_target:
        raise DataError("The data has no 'No-show' column, so the model cannot learn from it.")
    return df.reset_index(drop=True)


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add each patient's PAST appointments and no-shows (only visits on EARLIER days,
    so the model never peeks at the future)."""
    df = df.copy()
    ns = df["no_show"] if "no_show" in df.columns else pd.Series(0, index=df.index)
    tmp = pd.DataFrame({"PatientId": df["PatientId"], "appt_date": df["appt_date"], "ns": ns.fillna(0)})
    daily = (tmp.groupby(["PatientId", "appt_date"], as_index=False)
             .agg(n=("ns", "size"), ns=("ns", "sum")).sort_values(["PatientId", "appt_date"]))
    daily["prior_appts"] = daily.groupby("PatientId")["n"].cumsum() - daily["n"]
    daily["prior_no_shows"] = daily.groupby("PatientId")["ns"].cumsum() - daily["ns"]
    df = df.merge(daily[["PatientId", "appt_date", "prior_appts", "prior_no_shows"]],
                  on=["PatientId", "appt_date"], how="left")
    df["prior_noshow_rate"] = (df["prior_no_shows"] + PRIOR_RATE * PRIOR_WEIGHT) / (df["prior_appts"] + PRIOR_WEIGHT)
    return df


def build_features(df: pd.DataFrame, hood_freq: dict) -> pd.DataFrame:
    """Return the numeric table the model uses."""
    X = pd.DataFrame(index=df.index)
    for col in FEATURES:
        if col != "neighbourhood_freq":
            X[col] = df[col]
    X["neighbourhood_freq"] = df["Neighbourhood"].map(hood_freq).fillna(0.0)
    return X[FEATURES].astype(float)
