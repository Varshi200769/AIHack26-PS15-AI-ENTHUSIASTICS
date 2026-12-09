"""Analytics dashboard."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from utils import analytics
from utils.loaders import metrics, scored
from utils.scheduling import DayConfig, compare_doctors, doctor_days
from utils.theme import RISK_COLORS, hero, kpi_strip, show, table


@st.cache_data(show_spinner="Running scheduling simulation ...")
def _bench(day_str, mtime):
    s = scored()
    day = s[s["appt_date"].astype(str) == day_str]
    return compare_doctors(doctor_days(day, 5, 16), DayConfig(), runs=100)[1]


def render():
    s, m = scored(), metrics()
    hero("Clinic overview", f"Held-out appointments the model never saw while learning "
                            f"({s['appt_date'].min():%d %b} to {s['appt_date'].max():%d %b %Y})")
    k = analytics.kpis(s)
    busiest = str(s.groupby("appt_date").size().idxmax().date())
    bench = _bench(busiest, m["trained_at"])
    kpi_strip([("Appointments", f"{k['total']:,}"),
               ("Predicted no-shows", f"{k['expected']:,.0f}"),
               ("High-risk patients", f"{k['high']:,}"),
               ("Slot utilisation", f"{k['utilisation']:.1%}"),
               ("Avg days waiting for visit", f"{k['lead']:.1f}"),
               ("ROC-AUC", f"{m['roc_auc']:.3f}")])

    c1, c2 = st.columns(2)
    d = analytics.daily(s)
    f = go.Figure()
    f.add_bar(x=d["appt_date"], y=d["booked"], name="Booked", marker_color="rgba(243,227,208,.35)")
    f.add_scatter(x=d["appt_date"], y=d["expected"], name="Predicted no-shows", mode="lines+markers",
                  line=dict(color="#FF6B35", width=3))
    f.add_scatter(x=d["appt_date"], y=d["actual"], name="Actual no-shows", mode="lines+markers",
                  line=dict(color="#FFFFFF", dash="dot"))
    f.update_layout(title="Daily bookings and no-shows", xaxis=dict(type="category"))
    f.update_xaxes(tickformat="%d %b")
    with c1:
        show(f)
    r = analytics.by_risk(s)
    f = go.Figure(go.Bar(x=r["risk_level"], y=r["actual_rate"] * 100,
                         marker_color=[RISK_COLORS[x] for x in r["risk_level"]],
                         text=[f"{v:.1f}%" for v in r["actual_rate"] * 100], textposition="outside"))
    f.add_hline(y=s["no_show"].mean() * 100, line_dash="dot", line_color="#fff",
                annotation_text="clinic average")
    f.update_layout(title="Real no-show rate by predicted risk level", yaxis_title="% who missed")
    with c2:
        show(f)

    c3, c4 = st.columns(2)
    b = analytics.by_lead(s)
    f = go.Figure()
    f.add_bar(x=b["wait"].astype(str), y=b["actual"] * 100, name="Actual", marker_color="#F3E3D0")
    f.add_bar(x=b["wait"].astype(str), y=b["predicted"] * 100, name="Predicted", marker_color="#FF6B35")
    f.update_layout(title="No-show % by days between booking and visit", barmode="group",
                    yaxis_title="% no-show")
    with c3:
        show(f)
    fpr, tpr, _ = roc_curve(s["no_show"], s["risk_prob"])
    f = go.Figure()
    f.add_scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC {m['roc_auc']:.3f})",
                  line=dict(color="#FF6B35", width=3), fill="tozeroy", fillcolor="rgba(184,74,36,.25)")
    f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Guessing", line=dict(color="#fff", dash="dot"))
    f.update_layout(title="ROC curve (higher curve = better model)", xaxis_title="False alarm rate",
                    yaxis_title="No-shows caught")
    with c4:
        show(f)

    st.subheader("Scheduling impact (simulated, 5 doctors, busiest test day)")
    t = bench.rename(columns={"strategy": "Strategy", "patients_seen": "Patients seen",
                              "utilisation": "Doctor utilisation", "avg_wait_min": "Avg wait (min)",
                              "overtime_min": "Overtime (min)"})
    t["Doctor utilisation"] = (t["Doctor utilisation"] * 100).round(1).astype(str) + "%"
    table(t[["Strategy", "Patients seen", "Doctor utilisation", "Avg wait (min)", "Overtime (min)"]].round(1))

    with st.expander("Model performance details"):
        table(__import__("pandas").DataFrame({
            "Metric": ["ROC-AUC (target 0.70)", "PR-AUC", "Brier score (lower is better)",
                       "Simple baseline ROC-AUC", "High-risk precision", "High-risk recall"],
            "Value": [f"{m['roc_auc']:.3f}", f"{m['pr_auc']:.3f}", f"{m['brier']:.3f}",
                      f"{m['baseline_logreg_auc']:.3f}", f"{m['high_risk_precision']:.1%}",
                      f"{m['high_risk_recall']:.1%}"]}))
