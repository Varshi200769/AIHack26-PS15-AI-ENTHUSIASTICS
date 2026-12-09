"""Fairness checks: does the model make similar kinds of errors for every patient group?"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import FAIR_GAP

AGE_BINS, AGE_LABELS = [-1, 17, 39, 59, 200], ["0-17", "18-39", "40-59", "60+"]


def _groups(df):
    d = df.copy()
    d["Gender"] = d["Gender_label"]
    d["Age group"] = pd.cut(d["Age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    d["Welfare scholarship"] = d["Scholarship"].map({0: "No", 1: "Yes"})
    return d


def fairness_detail(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per patient group with the main fairness numbers."""
    d = _groups(scored)
    rows = []
    for attr in ["Gender", "Age group", "Welfare scholarship"]:
        for grp, g in d.groupby(attr):
            y = g["no_show"].values
            high = (g["risk_level"] == "High").values
            pos, neg = y == 1, y == 0
            rows.append({
                "attribute": attr, "group": grp, "patients": len(g),
                "actual_noshow_rate": y.mean(), "avg_predicted_risk": g["risk_prob"].mean(),
                "high_risk_rate": high.mean(),
                "true_positive_rate": high[pos].mean() if pos.any() else np.nan,
                "false_positive_rate": high[neg].mean() if neg.any() else np.nan,
                "auc": roc_auc_score(y, g["risk_prob"]) if pos.any() and neg.any() else np.nan})
    return pd.DataFrame(rows)


def fairness_summary(detail: pd.DataFrame, min_group: int = 100) -> pd.DataFrame:
    """Gap between best and worst group, with a Pass/Review verdict."""
    rows = []
    for attr, g in detail[detail["patients"] >= min_group].groupby("attribute"):
        if len(g) < 2:
            continue
        gap = lambda c: float(g[c].max() - g[c].min())
        tpr, fpr = gap("true_positive_rate"), gap("false_positive_rate")
        rows.append({"attribute": attr, "high_risk_rate_gap": gap("high_risk_rate"),
                     "true_positive_rate_gap": tpr, "false_positive_rate_gap": fpr,
                     "auc_gap": gap("auc"),
                     "verdict": "Pass" if max(tpr, fpr) <= FAIR_GAP else "Review"})
    return pd.DataFrame(rows)
