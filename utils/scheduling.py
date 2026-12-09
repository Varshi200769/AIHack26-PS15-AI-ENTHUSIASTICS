"""Smart scheduling: simulate one doctor's day with SimPy and compare overbooking plans."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import simpy

STRATEGIES = ["No overbooking", "Fixed overbooking", "Smart overbooking (AI)"]


@dataclass
class DayConfig:
    slots: int = 16               # booked slots in the doctor's day
    slot_minutes: int = 30
    consult_factor: float = 0.9   # average visit = 90% of a slot
    consult_cv: float = 0.35      # how much visit length varies
    arrival_sd: float = 5.0       # minutes patients arrive early/late

    @property
    def session_minutes(self):
        return self.slots * self.slot_minutes


def plan_day(probs, strategy, cfg, fixed_extra=2, aggressiveness=0.7):
    """Return a list of (scheduled_minute, no_show_probability) including extra bookings."""
    probs = np.asarray(probs, float)[: cfg.slots]
    plan = [(i * cfg.slot_minutes, float(p)) for i, p in enumerate(probs)]
    if len(probs) == 0 or strategy == STRATEGIES[0]:
        return plan
    avg_p = float(probs.mean())                       # extra patient = a typical patient
    if strategy == STRATEGIES[1]:                     # same number of extras, spread evenly
        k = min(int(fixed_extra), len(probs))
        targets = np.linspace(0, len(probs) - 1, k, dtype=int) if k else []
    else:                                             # AI: extras = expected no-shows x aggressiveness,
        k = min(int(round(probs.sum() * aggressiveness)), len(probs))   # put into the RISKIEST slots
        targets = np.argsort(-probs)[:k]
    return plan + [(int(i) * cfg.slot_minutes, avg_p) for i in targets]


def simulate_once(plan, cfg, rng):
    """One simulated day. Patients who show up queue for the single doctor (SimPy)."""
    env = simpy.Environment()
    doctor = simpy.Resource(env, capacity=1)
    s = {"waits": [], "busy": 0.0, "seen": 0, "noshow": 0, "finish": 0.0}
    sigma2 = np.log(1 + cfg.consult_cv ** 2)
    mu = np.log(cfg.slot_minutes * cfg.consult_factor) - sigma2 / 2

    def patient(arrive, duration):
        yield env.timeout(arrive)
        t0 = env.now
        with doctor.request() as req:
            yield req
            s["waits"].append(env.now - t0)
            yield env.timeout(duration)
            s["busy"] += duration
            s["seen"] += 1
            s["finish"] = env.now

    for t, p in plan:
        if rng.random() < p:
            s["noshow"] += 1
            continue
        env.process(patient(max(0.0, t + rng.normal(0, cfg.arrival_sd)),
                            max(5.0, rng.lognormal(mu, np.sqrt(sigma2)))))
    env.run()
    session = cfg.session_minutes
    return {"patients_booked": len(plan), "patients_seen": s["seen"], "no_shows": s["noshow"],
            "utilisation": min(s["busy"], session) / session,
            "unused_slots": max(0.0, session - s["busy"]) / cfg.slot_minutes,
            "avg_wait_min": float(np.mean(s["waits"])) if s["waits"] else 0.0,
            "p90_wait_min": float(np.percentile(s["waits"], 90)) if s["waits"] else 0.0,
            "overtime_min": max(0.0, s["finish"] - session) if s["seen"] else 0.0}


def compare_strategies(probs, cfg, runs=200, seed=0, fixed_extra=2, aggressiveness=0.7):
    """Average many simulated days for each strategy -> one row per strategy."""
    rows = []
    for name in STRATEGIES:
        plan = plan_day(probs, name, cfg, fixed_extra, aggressiveness)
        rng = np.random.default_rng(seed)
        res = pd.DataFrame([simulate_once(plan, cfg, rng) for _ in range(runs)])
        rows.append({"strategy": name, **res.mean().to_dict()})
    return pd.DataFrame(rows)


def compare_doctors(prob_lists, cfg, **kw):
    """Run the comparison for several doctors. Returns (per-doctor table, average table)."""
    parts = []
    for i, probs in enumerate(prob_lists, 1):
        t = compare_strategies(probs, cfg, seed=i, **kw)
        t.insert(0, "doctor", f"Doctor {i}")
        parts.append(t)
    per_doc = pd.concat(parts, ignore_index=True)
    avg = per_doc.drop(columns="doctor").groupby("strategy", sort=False).mean().reset_index()
    return per_doc, avg


def doctor_days(day_df, doctors, slots, seed=0):
    """The dataset has no doctor column, so we deal one day's patients out to doctors."""
    need = doctors * slots
    d = day_df.sample(min(need, len(day_df)), random_state=seed)
    probs = d["risk_prob"].values
    n_docs = max(1, len(probs) // slots)
    return [probs[i * slots:(i + 1) * slots] for i in range(n_docs)]
