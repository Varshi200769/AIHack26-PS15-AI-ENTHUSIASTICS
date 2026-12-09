"""Model insights: SHAP, fairness and retraining."""
import plotly.graph_objects as go
import streamlit as st

from utils.config import FAIR_GAP
from utils.data import FEATURE_LABELS, FEATURES
from utils.explain import shap_values
from utils.fairness import fairness_summary
from utils.loaders import bundle, fairness, metrics, scored, shap_global
from utils.theme import hero, note, show, table


@st.cache_data
def _dependence(mtime):
    s = scored()
    X = s[FEATURES].sample(min(1500, len(s)), random_state=1)
    sv, _ = shap_values(bundle()["model"], X)
    return X, sv


def render():
    hero("Model insights", "What drives predictions, whether they are fair, and how to retrain")
    t1, t2, t3 = st.tabs(["What drives predictions", "Fairness check", "Model and retraining"])
    m = metrics()

    with t1:
        g = shap_global().head(10).iloc[::-1]
        f = go.Figure(go.Bar(y=[FEATURE_LABELS[x] for x in g["feature"]], x=g["mean_abs_shap"],
                             orientation="h", marker_color="#FF6B35"))
        f.update_layout(title="Average size of each factor's push on predictions (SHAP)")
        show(f, 380)
        feat = st.selectbox("See how one factor changes risk", FEATURES, format_func=FEATURE_LABELS.get)
        X, sv = _dependence(m["trained_at"])
        i = FEATURES.index(feat)
        f = go.Figure(go.Scatter(x=X[feat], y=sv[:, i], mode="markers",
                                 marker=dict(color="#FF6B35", opacity=.45, size=6)))
        f.add_hline(y=0, line_dash="dot", line_color="#fff")
        f.update_layout(title=f"{FEATURE_LABELS[feat]}: above the line raises risk, below lowers it",
                        xaxis_title=FEATURE_LABELS[feat], yaxis_title="SHAP value")
        show(f, 340)

    with t2:
        det = fairness()
        summ = fairness_summary(det)
        note(f"We check each group (gender, age, welfare scholarship). A group is flagged <b>Review</b> if its "
             f"catch rate (true positive rate) or false-alarm rate differs from another group by more than "
             f"{FAIR_GAP:.0%}. Small groups (under 100 patients) are ignored.")
        s2 = summ.rename(columns={"attribute": "Group type", "high_risk_rate_gap": "Flag-rate gap",
                                  "true_positive_rate_gap": "Catch-rate gap",
                                  "false_positive_rate_gap": "False-alarm gap", "auc_gap": "AUC gap",
                                  "verdict": "Verdict"})
        table(s2.round(3))
        attr = st.selectbox("Show groups for", det["attribute"].unique())
        d = det[det["attribute"] == attr]
        f = go.Figure()
        for col, nm, colr in [("actual_noshow_rate", "Real no-show rate", "#F3E3D0"),
                              ("high_risk_rate", "Flagged high-risk", "#FF6B35"),
                              ("true_positive_rate", "Catch rate", "#E8A25F"),
                              ("false_positive_rate", "False-alarm rate", "#FFFFFF")]:
            f.add_bar(x=d["group"], y=d[col] * 100, name=nm, marker_color=colr)
        f.update_layout(barmode="group", yaxis_title="%", title=f"Fairness by {attr.lower()}")
        show(f, 360)
        st.markdown("**How to read this:** the model is not told anyone's group, but groups with a higher real "
                    "no-show rate (for example younger adults) get flagged more often, which creates a gap in "
                    "catch rate. Flagging only means *an extra reminder*, not a penalty, so the harm is low, but "
                    "older patients are caught less often. A clinic can respond by also phoning older patients with "
                    "a past no-show, and by re-checking this page after every retrain.")

    with t3:
        table(__import__("pandas").DataFrame({
            "Item": ["Algorithm", "Trained on", "Trained at", "Training / test rows", "ROC-AUC",
                     "Requirement (>= 0.70)"],
            "Value": ["LightGBM (gradient boosted trees)", m["data_file"], m["trained_at"],
                      f"{m['train_rows']:,} / {m['test_rows']:,} (test = latest dates)",
                      f"{m['roc_auc']:.3f}", "PASS" if m["meets_target"] else "FAIL"]}))
        st.markdown("**Retrain with new data (one command, run in the project folder):**")
        st.code("python -m models.train --data data/raw/your_new_file.csv", language="bash")
        st.caption("The app reloads the new model automatically. Refresh the page after training.")
