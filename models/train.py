"""Train (or RETRAIN) the no-show model.   One command:

    python -m models.train                       # uses data/raw/KaggleV2-May-2016.csv
    python -m models.train --data path/new.csv   # retrain on new data
"""
import argparse
import json
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import config as C
from utils.data import FEATURES, add_history, build_features, clean, load_raw
from utils.explain import shap_values
from utils.fairness import fairness_detail
from utils.predict import make_thresholds, risk_level


def train(data_path=C.DEFAULT_DATA):
    print("Step 1/6  Loading and cleaning data ...")
    raw = load_raw(data_path)
    df = add_history(clean(raw)).sort_values(["appt_date", "sched_dt"]).reset_index(drop=True)
    print(f"          {len(raw):,} rows in, {len(df):,} usable rows")

    print("Step 2/6  Splitting by TIME (train 70% / validation 15% / test 15%) ...")
    n = len(df)
    tr, va, te = df.iloc[:int(.70 * n)], df.iloc[int(.70 * n):int(.85 * n)], df.iloc[int(.85 * n):]
    hood_freq = tr["Neighbourhood"].value_counts(normalize=True).to_dict()
    Xtr, Xva, Xte = (build_features(d, hood_freq) for d in (tr, va, te))
    ytr, yva, yte = tr["no_show"], va["no_show"], te["no_show"]

    print("Step 3/6  Training LightGBM ...")
    model = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.03, num_leaves=31,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])

    print("Step 4/6  Testing on unseen future appointments ...")
    p = model.predict_proba(Xte)[:, 1]
    base_rate = float(ytr.mean())
    th = make_thresholds(base_rate)
    levels = risk_level(p, th)
    high = levels == "High"
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500))
    base.fit(Xtr, ytr)
    metrics = {
        "roc_auc": float(roc_auc_score(yte, p)), "pr_auc": float(average_precision_score(yte, p)),
        "brier": float(brier_score_loss(yte, p)),
        "baseline_logreg_auc": float(roc_auc_score(yte, base.predict_proba(Xte)[:, 1])),
        "base_rate": base_rate, "test_rows": int(len(te)), "train_rows": int(len(tr)),
        "high_risk_precision": float(precision_score(yte, high, zero_division=0)),
        "high_risk_recall": float(recall_score(yte, high, zero_division=0)),
        "high_risk_share": float(high.mean()),
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "target_auc": C.TARGET_AUC, "meets_target": bool(roc_auc_score(yte, p) >= C.TARGET_AUC),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_file": str(getattr(data_path, "name", data_path)).split("/")[-1]}

    print("Step 5/6  Saving model, scored test set, fairness and SHAP files ...")
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = te[["AppointmentID", "PatientId", "appt_date", "sched_date", "Neighbourhood", "Gender_label"]]
    scored = pd.concat([meta, Xte.drop(columns=[])], axis=1)
    scored["no_show"], scored["risk_prob"], scored["risk_level"] = yte.values, p, levels
    scored.to_csv(C.SCORED_PATH, index=False)
    fairness_detail(scored).to_csv(C.FAIRNESS_PATH, index=False)
    sample = Xte.sample(min(2000, len(Xte)), random_state=0)
    sv, _ = shap_values(model, sample)
    pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False).to_csv(C.SHAP_GLOBAL_PATH, index=False)
    joblib.dump({"model": model, "features": FEATURES, "hood_freq": hood_freq, "thresholds": th,
                 "base_rate": base_rate, "metrics": metrics}, C.MODEL_PATH)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print("Step 6/6  Done.")
    print(f"          ROC-AUC {metrics['roc_auc']:.3f}  (target >= {C.TARGET_AUC}: "
          f"{'PASS' if metrics['meets_target'] else 'FAIL'})   baseline logistic regression {metrics['baseline_logreg_auc']:.3f}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train or retrain the SmartCare AI model")
    ap.add_argument("--data", default=str(C.DEFAULT_DATA), help="CSV with the Kaggle columns")
    train(ap.parse_args().data)
