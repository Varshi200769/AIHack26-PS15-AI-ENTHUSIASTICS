"""Cached loading, so the app stays fast and reloads automatically after retraining."""
import json

import pandas as pd
import streamlit as st

from .config import FAIRNESS_PATH, METRICS_PATH, MODEL_PATH, SCORED_PATH, SHAP_GLOBAL_PATH
from .predict import load_bundle


@st.cache_resource
def _bundle(mtime):
    return load_bundle()


@st.cache_data
def _scored(mtime):
    return pd.read_csv(SCORED_PATH, parse_dates=["appt_date", "sched_date"])


def bundle():
    return _bundle(MODEL_PATH.stat().st_mtime)


def scored():
    return _scored(SCORED_PATH.stat().st_mtime)


def metrics():
    return json.loads(METRICS_PATH.read_text())


def fairness():
    return pd.read_csv(FAIRNESS_PATH)


def shap_global():
    return pd.read_csv(SHAP_GLOBAL_PATH)
