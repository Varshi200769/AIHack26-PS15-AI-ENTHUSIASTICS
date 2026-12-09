"""Explainable AI with SHAP."""
import numpy as np
import shap

from .data import FEATURE_LABELS

_cache = {}


def shap_values(model, X):
    """SHAP values (one number per feature per row, in log-odds) and the base value."""
    key = id(model)
    if key not in _cache:
        _cache[key] = shap.TreeExplainer(model)
    explainer = _cache[key]
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, float(np.ravel(explainer.expected_value)[-1])


def top_factors(sv_row, x_row, k=6):
    """Top k factors for ONE patient as plain-English rows."""
    order = np.argsort(-np.abs(sv_row))[:k]
    rows = []
    for i in order:
        name = x_row.index[i]
        rows.append({"feature": FEATURE_LABELS.get(name, name), "value": x_row.iloc[i],
                     "impact": float(sv_row[i]),
                     "direction": "raises risk" if sv_row[i] > 0 else "lowers risk"})
    return rows
