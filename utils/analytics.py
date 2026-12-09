"""Numbers and tables for the dashboard."""
import numpy as np
import pandas as pd


def kpis(s: pd.DataFrame) -> dict:
    return {"total": len(s), "expected": float(s["risk_prob"].sum()),
            "actual": int(s["no_show"].sum()), "high": int((s["risk_level"] == "High").sum()),
            "utilisation": float(1 - s["no_show"].mean()), "lead": float(s["lead_days"].mean())}


def daily(s):
    return (s.groupby("appt_date").agg(booked=("no_show", "size"), expected=("risk_prob", "sum"),
                                       actual=("no_show", "sum")).reset_index())


def by_risk(s):
    return (s.groupby("risk_level").agg(patients=("no_show", "size"), actual_rate=("no_show", "mean"))
            .reindex(["Low", "Medium", "High"]).reset_index())


def by_lead(s):
    b = pd.cut(s["lead_days"], [-1, 0, 3, 7, 14, 30, 400],
               labels=["Same day", "1-3 d", "4-7 d", "8-14 d", "15-30 d", "30+ d"])
    return (s.groupby(b, observed=True).agg(patients=("no_show", "size"), actual=("no_show", "mean"),
                                            predicted=("risk_prob", "mean")).reset_index()
            .rename(columns={"lead_days": "wait"}))
