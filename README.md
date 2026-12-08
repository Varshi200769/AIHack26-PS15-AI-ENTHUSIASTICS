# SmartCare AI — Appointment No-Show Prediction & Smart Scheduling (PS-15)

SmartCare AI predicts which patients will miss their appointment, tells staff who to call first,
and simulates overbooking so doctors waste less time.

## 1. Install (5 minutes)

1. Install Python 3.10 or newer.
2. Open a terminal inside this folder.
3. (Recommended) make a clean environment:
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
4. Install the libraries: `pip install -r requirements.txt`

## 2. Run

1. The dataset is already in `data/raw/KaggleV2-May-2016.csv` (Kaggle "Medical Appointment No Shows").
2. Train the model (about 1 minute). Do this once, and do it again if you see a version warning:
   `python -m models.train`
3. Start the app: `streamlit run app.py`
4. Your browser opens at http://localhost:8501

## 3. Retrain with new data (one command)

`python -m models.train --data data/raw/your_new_file.csv`

The new file needs the same columns as the Kaggle file. Refresh the browser afterwards.

## 4. Test

`pytest -q` (checks cleaning, no future-data leak, the simulator, and that every page opens)

## 5. The pages

| Page | What it does |
|---|---|
| Dashboard | Totals, predicted no-shows, high-risk patients, utilisation, waiting, ROC curve, scheduling impact |
| Predict | Type in one patient (or upload a CSV) and get the probability, risk level and SHAP reasons |
| Reminders | Ranked call list with a recommended action; chart shows how many no-shows you reach |
| Scheduling | SimPy simulator comparing no overbooking, fixed overbooking and AI overbooking |
| Model insights | SHAP charts, fairness check, model details and retrain command |

## 6. How the project works, module by module

**`utils/config.py`** — File paths, colours and the rules for Low / Medium / High risk.
High means at least 1.5 x the clinic's normal no-show rate. Low means below 0.8 x.

**`utils/data.py`** — Reads the CSV and cleans it: fixes column names, removes unreadable dates, visits
before booking and impossible ages, fills missing values. It builds the features: age, health flags, SMS,
days between booking and visit (`lead_days`), weekday, booking hour, neighbourhood size, and each patient's
past appointments and past no-shows. Past history only counts EARLIER days, so the model never sees the future.

**`models/train.py`** — Splits data by time (oldest 70% to learn, next 15% to tune, newest 15% to test).
This copies real life: the model predicts the future from the past. Trains LightGBM, scores the test set,
compares with a simple baseline, then saves the model, test results, SHAP summary and fairness table.

**`utils/predict.py`** — Loads the model, checks manual inputs, and turns probabilities into Low / Medium / High.

**`utils/explain.py`** — SHAP. For each patient it shows which factors pushed the risk up or down.

**`utils/reminders.py`** — Sorts patients by risk, attaches an action, and measures how much better than random
calling the ranking is.

**`utils/scheduling.py`** — SimPy simulation of one doctor. Patients who show up queue for the doctor.
Three plans are compared: no overbooking, fixed extra bookings, and AI plan (extra bookings equal to expected
no-shows times a setting, placed in the riskiest slots).

**`utils/fairness.py`** — Compares gender, age group and welfare-scholarship groups on how often they are
flagged, how many real no-shows are caught, and false alarms.

**`utils/analytics.py`, `utils/theme.py`, `utils/loaders.py`** — Dashboard numbers, the burgundy/orange look, and cached loading.

**`views/`** — One file per page. **`app.py`** — the menu that connects all pages.

## 7. Honest limits

- The dataset has no doctor column, so patients from one day are dealt out to simulated doctors.
- The simulator uses the model's predicted probabilities as the chance of missing. Visit lengths and arrival
  times are assumed (you can change slots and minutes in the app).
- The data is one city's clinics over about 6 weeks, so history features are short. Retrain on your own clinic's data before real use.
- The fairness page reports gaps; it does not fix them.
