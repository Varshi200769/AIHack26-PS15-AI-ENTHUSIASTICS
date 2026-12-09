"""Run:  pytest -q    (needs a trained model: python -m models.train)"""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

from utils.data import DataError, add_history, build_features, clean
from utils.scheduling import DayConfig, compare_strategies


def test_clean_handles_bad_rows():
    raw = pd.DataFrame({"Gender": ["F", "M", "X"], "ScheduledDay": ["2016-05-01T10:00:00Z", "bad", "2016-05-05T10:00:00Z"],
                        "AppointmentDay": ["2016-05-03T00:00:00Z", "2016-05-03T00:00:00Z", "2016-05-02T00:00:00Z"],
                        "Age": [30, 200, -4], "No-show": ["No", "Yes", "No"], "PatientId": [1, 2, 3]})
    out = clean(raw)
    assert len(out) == 1 and out["lead_days"].iloc[0] == 2   # bad date and negative lead removed


def test_missing_columns_message():
    with pytest.raises(DataError):
        clean(pd.DataFrame({"Age": [1]}))


def test_history_has_no_future_leak():
    raw = pd.DataFrame({"Gender": ["F"] * 3, "PatientId": [1, 1, 1], "Age": [30] * 3,
                        "ScheduledDay": ["2016-05-01T10:00:00Z"] * 3,
                        "AppointmentDay": ["2016-05-02T00:00:00Z", "2016-05-03T00:00:00Z", "2016-05-04T00:00:00Z"],
                        "No-show": ["Yes", "No", "No"]})
    h = add_history(clean(raw)).sort_values("appt_date")
    assert h["prior_appts"].tolist() == [0, 1, 2] and h["prior_no_shows"].tolist() == [0, 1, 1]


def test_overbooking_raises_utilisation():
    res = compare_strategies(np.full(16, 0.3), DayConfig(), runs=100)
    assert res["utilisation"].iloc[2] > res["utilisation"].iloc[0]


@pytest.mark.parametrize("page", ["Dashboard", "Predict", "Reminders", "Scheduling", "Model insights"])
def test_pages_run(page):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
