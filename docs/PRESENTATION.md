# SmartCare AI — Presentation outline (10 slides)

1. **Title** — SmartCare AI: predict no-shows, schedule smarter. PS-15. Team name.
2. **The problem** — Missed appointments waste doctor time and delay care for other patients. About 1 in 5 visits in our data is missed (20.2%).
3. **Our idea** — Predict risk, prioritise reminders, simulate overbooking. Diagram: Data → Model → Risk → Reminders + Scheduling.
4. **Data** — Kaggle Medical Appointment No Shows: 110,527 appointments. Cleaning: 5 invalid rows removed, missing and impossible values handled.
5. **The model** — LightGBM with 15 features (waiting time, age, patient history ...). Tested on the NEWEST 15% of appointments (a real-world test, not a random split).
6. **Results** — ROC-AUC 0.742 (target 0.70). Simple baseline 0.678. Real no-show rate: Low 4.7%, Medium 22.2%, High 34.7%.
7. **Explainable AI** — SHAP: longer wait between booking and visit is the biggest factor, then age and past no-shows. Show a patient's top reasons.
8. **Smart reminders and scheduling** — Ranked call list with actions. SimPy results (default settings): doctor utilisation about 72% to 81% with overbooking; trade-off is longer waits and some overtime, which the clinic controls with sliders.
9. **Fairness** — Gender: Pass. Age group and scholarship: Review (younger and scholarship patients are flagged more because they really miss more). Our plan: monitor after every retrain, add extra outreach for groups caught less.
10. **Next steps** — Real doctor schedules, clinic's own data, SMS integration, one-command retraining already built. Live demo.

**Demo order (3 minutes):** Dashboard → Predict one patient (show SHAP) → Reminders → Scheduling sliders → Fairness.
