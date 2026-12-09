"""No-show prediction for one patient or a whole uploaded file, with SHAP reasons."""
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data import DataError
from utils.explain import shap_values, top_factors
from utils.loaders import bundle
from utils.predict import predict_proba, risk_level, score_file, single_row, validate_single
from utils.reminders import priority_list
from utils.theme import RISK_COLORS, badge, hero, note, show, table


def _gauge(p):
    f = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                               gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#FF6B35"},
                                      "bgcolor": "rgba(255,255,255,.08)"}))
    show(f, 250)


def _single(b):
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 0, 120, 35)
        gender = c1.selectbox("Gender", ["Female", "Male"])
        hoods = ["(other / unknown)"] + sorted(b["hood_freq"])
        hood = c1.selectbox("Neighbourhood", hoods)
        sched = c2.date_input("Booking date", date.today())
        appt = c2.date_input("Visit date", date.today() + timedelta(days=7))
        hour = c2.slider("Hour of booking", 0, 23, 10)
        sms = c3.checkbox("SMS reminder sent")
        schol = c3.checkbox("Welfare scholarship")
        c4, c5 = st.columns(2)
        prior_n = c4.number_input("Past appointments", 0, 500, 0)
        prior_ns = c5.number_input("Past no-shows", 0, 500, 0)
        cond = st.multiselect("Health conditions", ["Hypertension", "Diabetes", "Alcoholism"])
        hc = st.select_slider("Handicap level", [0, 1, 2, 3, 4])
        go_btn = st.form_submit_button("Predict")
    if not go_btn:
        return
    inp = {"Age": age, "Gender": gender, "Neighbourhood": "" if hood.startswith("(") else hood,
           "sched_date": sched, "appt_date": appt, "sched_hour": hour, "SMS_received": int(sms),
           "Scholarship": int(schol), "prior_appts": prior_n, "prior_no_shows": prior_ns,
           "Hypertension": int("Hypertension" in cond), "Diabetes": int("Diabetes" in cond),
           "Alcoholism": int("Alcoholism" in cond), "Handicap": hc}
    errs = validate_single(inp)
    if errs:
        for e in errs:
            st.error(e)
        return
    X = single_row(inp, b)
    p = float(predict_proba(b, X)[0])
    lvl = risk_level(p, b["thresholds"])
    left, right = st.columns([1, 1.4])
    with left:
        _gauge(p)
        badge(lvl)
        st.write(f"**No-show probability:** {p:.1%}")
        st.write(f"**Model confidence in its call:** {max(p, 1 - p):.1%} "
                 f"({'will miss' if p >= .5 else 'will attend'})")
        st.caption(f"Clinic average is {b['base_rate']:.1%}. Low < {b['thresholds']['low_max']:.0%}, "
                   f"High ≥ {b['thresholds']['high_min']:.0%}.")
    with right:
        sv, _ = shap_values(b["model"], X)
        rows = top_factors(sv[0], X.iloc[0])
        f = go.Figure(go.Bar(y=[r["feature"] for r in rows][::-1], x=[r["impact"] for r in rows][::-1],
                             orientation="h",
                             marker_color=["#FF6B35" if r["impact"] > 0 else "#F3E3D0" for r in rows][::-1]))
        f.update_layout(title="Why? Top factors (orange raises risk, cream lowers it)",
                        xaxis_title="Push on risk (SHAP value)")
        show(f, 330)
        for r in rows[:3]:
            st.write(f"• **{r['feature']}** = {r['value']:.3g} → {r['direction']}")


def _batch(b):
    note("Upload a CSV with the Kaggle columns (Gender, ScheduledDay, AppointmentDay, Age, ...). "
         "Missing values are filled safely; unreadable rows are skipped.")
    up = st.file_uploader("Appointments CSV", type="csv")
    if not up:
        return
    try:
        out = score_file(pd.read_csv(up), b)
    except (DataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        st.error(f"Could not use this file: {e}")
        return
    st.success(f"Scored {len(out):,} appointments.")
    pl = priority_list(out)
    cols = [c for c in ["Priority", "AppointmentID", "PatientId", "Age", "Neighbourhood", "lead_days",
                        "Risk %", "risk_level", "Recommended action"] if c in pl.columns]
    table(pl[cols].head(500))
    st.download_button("Download full priority list (CSV)", pl[cols].to_csv(index=False), "priority_list.csv")


def render():
    hero("Predict no-shows", "Probability, risk level and the reasons behind it")
    b = bundle()
    t1, t2 = st.tabs(["One patient", "Upload a file"])
    with t1:
        _single(b)
    with t2:
        _batch(b)
