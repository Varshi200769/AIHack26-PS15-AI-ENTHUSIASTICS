"""Smart reminder prioritisation: who to call first and what to do for each risk level."""
import numpy as np
import pandas as pd

ACTIONS = {
    "High": "Phone call 2 days before + SMS the day before. Offer an easy reschedule or a waitlist swap.",
    "Medium": "SMS 2 days before + SMS the day before. Ask for a reply to confirm.",
    "Low": "Standard automatic SMS the day before."}


def priority_list(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values("risk_prob", ascending=False).reset_index(drop=True).copy()
    d.insert(0, "Priority", np.arange(1, len(d) + 1))
    d["Risk %"] = (d["risk_prob"] * 100).round(1)
    d["Recommended action"] = d["risk_level"].map(ACTIONS)
    return d


def gains_curve(d: pd.DataFrame):
    """If you call patients from highest risk down, what share of no-shows do you reach?"""
    y = d.sort_values("risk_prob", ascending=False)["no_show"].values
    x = np.arange(1, len(y) + 1) / len(y)
    return x, np.cumsum(y) / max(y.sum(), 1)


def call_impact(d: pd.DataFrame, capacity: int) -> dict:
    top = d.sort_values("risk_prob", ascending=False).head(capacity)
    total_ns = d["no_show"].sum()
    return {"called": len(top), "reached": int(top["no_show"].sum()),
            "share_reached": float(top["no_show"].sum() / total_ns) if total_ns else 0.0,
            "rate_called": float(top["no_show"].mean()) if len(top) else 0.0,
            "rate_all": float(d["no_show"].mean())}
