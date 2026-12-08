"""SmartCare AI - appointment no-show prediction and smart scheduling.
Run with:  streamlit run app.py
"""
import streamlit as st

from utils.config import METRICS_PATH, MODEL_PATH, SCORED_PATH
from utils.theme import hero, inject_css

st.set_page_config(page_title="SmartCare AI", page_icon="🩺", layout="wide")
inject_css()

PAGES = ["Dashboard", "Predict", "Reminders", "Scheduling", "Model insights"]

with st.sidebar:
    st.markdown("## 🩺 SmartCare AI")
    st.caption("No-show prediction and smart scheduling")
    page = st.radio("Go to", PAGES, label_visibility="collapsed")

if not (MODEL_PATH.exists() and SCORED_PATH.exists() and METRICS_PATH.exists()):
    hero("Almost ready", "The model has not been trained yet")
    st.markdown("Put the Kaggle file in `data/raw/` (named `KaggleV2-May-2016.csv`), then run:")
    st.code("python -m models.train", language="bash")
    st.stop()

from utils.loaders import metrics  # noqa: E402  (after the check above)

if "synthetic" in metrics()["data_file"].lower():
    st.warning("This model was trained on SYNTHETIC test data. Retrain on the real Kaggle file.")

if page == "Dashboard":
    from views import dashboard as v
elif page == "Predict":
    from views import predict_view as v
elif page == "Reminders":
    from views import reminders_view as v
elif page == "Scheduling":
    from views import scheduling_view as v
else:
    from views import insights_view as v
v.render()
