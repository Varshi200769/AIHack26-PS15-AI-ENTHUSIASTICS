"""Smart scheduling simulator (overbooking strategy for each doctor's day)."""
import plotly.graph_objects as go
import streamlit as st

from utils.loaders import scored
from utils.scheduling import STRATEGIES, DayConfig, compare_doctors, doctor_days
from utils.theme import hero, note, show, table


def render():
    hero("Smart scheduling simulator", "Try overbooking plans on a simulated doctor's day")
    s = scored()
    note("The dataset has no doctor column, so patients from the chosen day are dealt out to doctors. "
         "Each simulated patient misses with the probability the AI predicted. "
         "Visit length and arrival time are random. Results are averages of many simulated days.")
    c1, c2, c3, c4 = st.columns(4)
    days = sorted(s["appt_date"].dt.date.unique())
    day = c1.selectbox("Day", days, index=len(days) - 1)
    doctors = c2.slider("Doctors", 1, 10, 5)
    slots = c3.slider("Slots per doctor", 8, 24, 16)
    minutes = c4.select_slider("Minutes per slot", [15, 20, 30, 45, 60], 30)
    c5, c6, c7, c8 = st.columns(4)
    extra = c5.slider("Fixed plan: extra bookings", 0, 6, 2)
    aggr = c6.slider("AI plan: aggressiveness", 0.0, 1.0, 0.7, 0.1,
                     help="Extra bookings = expected no-shows x this number")
    runs = c7.select_slider("Simulated days", [50, 100, 200, 500], 200)
    max_wait = c8.slider("Max average wait OK (min)", 5, 60, 15)

    cfg = DayConfig(slots=slots, slot_minutes=minutes)
    probs = doctor_days(s[s["appt_date"].dt.date == day], doctors, slots)
    if len(probs) < doctors:
        st.warning(f"That day only has enough patients for {len(probs)} doctor(s).")
    with st.spinner("Simulating ..."):
        per_doc, avg = compare_doctors(probs, cfg, runs=runs, fixed_extra=extra, aggressiveness=aggr)

    f = go.Figure()
    for col, name, colr in [("utilisation", "Doctor utilisation (%)", "#FF6B35"),
                            ("avg_wait_min", "Average wait (min)", "#F3E3D0"),
                            ("overtime_min", "Overtime (min)", "#E8A25F")]:
        vals = avg[col] * (100 if col == "utilisation" else 1)
        f.add_bar(x=avg["strategy"], y=vals, name=name, marker_color=colr,
                  text=[f"{v:.1f}" for v in vals], textposition="outside")
    f.update_layout(barmode="group", title="Strategy comparison (average per doctor)")
    show(f, 380)

    ok = avg[avg["avg_wait_min"] <= max_wait]
    if ok.empty:
        st.warning("No strategy keeps the average wait under your limit. Lower the extra bookings or aggressiveness.")
    else:
        best = ok.sort_values(["patients_seen", "overtime_min"], ascending=[False, True]).iloc[0]
        base = avg.iloc[0]
        st.success(f"**Best within your wait limit: {best['strategy']}** — "
                   f"{best['patients_seen'] - base['patients_seen']:+.1f} patients seen per doctor and "
                   f"{(best['unused_slots'] - base['unused_slots']):+.1f} unused slots compared with no overbooking.")
    show_cols = {"strategy": "Strategy", "patients_booked": "Booked", "patients_seen": "Seen",
                 "no_shows": "No-shows", "unused_slots": "Unused slots", "utilisation": "Utilisation",
                 "avg_wait_min": "Avg wait (min)", "p90_wait_min": "90% wait under (min)",
                 "overtime_min": "Overtime (min)"}
    t = avg[list(show_cols)].rename(columns=show_cols).copy()
    t["Utilisation"] = (t["Utilisation"] * 100).round(1).astype(str) + "%"
    table(t.round(2))
    with st.expander("Per-doctor results"):
        p = per_doc[list(show_cols) + ["doctor"]].rename(columns=show_cols)
        p["Utilisation"] = (p["Utilisation"] * 100).round(1)
        table(p.round(2))
