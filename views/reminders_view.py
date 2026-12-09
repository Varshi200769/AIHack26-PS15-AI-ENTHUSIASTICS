"""Smart reminder prioritisation: who to call first."""
import plotly.graph_objects as go
import streamlit as st

from utils.loaders import scored
from utils.reminders import ACTIONS, call_impact, gains_curve, priority_list
from utils.theme import hero, kpi_strip, note, show, table


def render():
    hero("Reminder priorities", "Call the patients most likely to miss first")
    s = scored()
    days = sorted(s["appt_date"].dt.date.unique())
    day = st.selectbox("Visit day", days, index=len(days) - 1)
    d = priority_list(s[s["appt_date"].dt.date == day])
    cap = st.slider("How many calls can your staff make?", 10, max(20, len(d)), min(100, len(d)), step=10)
    imp = call_impact(d, cap)
    kpi_strip([("Visits that day", f"{len(d):,}"), ("Calls planned", f"{imp['called']:,}"),
               ("No-show rate among called", f"{imp['rate_called']:.0%}"),
               ("Normal no-show rate", f"{imp['rate_all']:.0%}"),
               ("No-shows reached", f"{imp['share_reached']:.0%}")])
    note("This is a back-test: these visits already happened, so we can check how well the ranking "
         "would have worked. A smart list should beat calling people at random.")

    left, right = st.columns([1.6, 1])
    with left:
        cols = ["Priority", "AppointmentID", "PatientId", "Age", "Neighbourhood", "lead_days",
                "Risk %", "risk_level", "Recommended action"]
        try:
            table(d[cols].head(300), column_config={"Risk %": st.column_config.ProgressColumn(
                "Risk %", min_value=0, max_value=100, format="%.0f")})
        except Exception:
            table(d[cols].head(300))
        st.download_button("Download call list (CSV)", d[cols].head(cap).to_csv(index=False),
                           f"call_list_{day}.csv")
    with right:
        x, y = gains_curve(d)
        f = go.Figure()
        f.add_scatter(x=x * 100, y=y * 100, mode="lines", name="Ranked by AI",
                      line=dict(color="#FF6B35", width=3), fill="tozeroy", fillcolor="rgba(184,74,36,.25)")
        f.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="Random calling",
                      line=dict(color="#fff", dash="dot"))
        f.update_layout(title="No-shows reached vs patients contacted", xaxis_title="% of patients contacted",
                        yaxis_title="% of no-shows reached")
        show(f, 330)
        st.markdown("**What to do for each risk level**")
        for lvl, text in ACTIONS.items():
            st.write(f"**{lvl}:** {text}")
