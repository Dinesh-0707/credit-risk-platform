"""streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk import DISCLAIMER, SYNTHETIC_WARNING, policy  # noqa: E402
from creditrisk.service import Scorer  # noqa: E402

st.set_page_config(page_title="Credit risk research prototype", layout="wide")
st.title("Explainable credit risk: research prototype")
st.warning(DISCLAIMER)

try:
    scorer = Scorer()
except FileNotFoundError as exc:
    st.info(str(exc))
    st.stop()
if scorer.synthetic:
    st.error(SYNTHETIC_WARNING)

results = scorer.results
summary = json.loads((results / "metrics.json").read_text(encoding="utf-8"))


def table(name):
    return pd.read_csv(results / f"{name}.csv")


applicant_tab, policy_tab, drivers_tab, fairness_tab, model_tab = st.tabs(
    ["Applicant explanation", "Threshold simulator", "Risk drivers", "Fairness", "Performance and stability"])

with applicant_tab:
    ids = scorer.data.sort_values("pd_estimate", ascending=False)["SK_ID_CURR"]
    step = max(len(ids) // 200, 1)
    choice = st.selectbox("Held-out applicant (a spread from highest to lowest risk)", ids.iloc[::step].tolist())
    scored = scorer.score(choice)
    left, right = st.columns(2)
    left.metric("Estimated probability of default", f"{scored['probability_of_default']:.1%}")
    right.metric("Simulated decision", scored["simulated_decision"])
    right.caption(f"Approve below {scored['threshold']:.1%}")
    items = pd.DataFrame(scorer.explanation(choice, top=12))
    items["value"] = items["value"].map(lambda v: "missing" if pd.isna(v) else str(v))
    st.bar_chart(items, x="feature", y="contribution_log_odds", horizontal=True,
                 sort="-contribution_log_odds", height=420)
    st.dataframe(items, hide_index=True, width="stretch")
    st.caption("SHAP values describe how the model reached its score. They are not causes of default "
               "and are not advice on what an applicant should change.")

with policy_tab:
    base = summary["policy"]
    c1, c2, c3, c4 = st.columns(4)
    threshold = c1.slider("Approve when PD is below", 0.01, 0.60, float(base["threshold"]), 0.005, format="%.3f")
    lgd = c2.slider("Loss given default (assumed)", 0.05, 1.0, float(base["lgd"]), 0.05)
    ead = c3.slider("Exposure at default (assumed)", 0.05, 1.5, float(base["ead"]), 0.05)
    margin = c4.slider("Net margin (assumed)", 0.0, 0.5, float(base["margin"]), 0.01)
    now = scorer.simulate(threshold, lgd, ead, margin)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Approval rate", f"{now['approval_rate']:.1%}")
    m2.metric("Expected loss", f"{now['expected_loss'] / 1e6:,.0f}m")
    m3.metric("Expected profit", f"{now['expected_profit'] / 1e6:,.0f}m")
    m4.metric("Backtest profit", f"{now['backtest_profit'] / 1e6:,.0f}m")
    data = scorer.data
    curve = policy.curve(data["pd_estimate"], data["credit_amount"], lgd, ead, margin, data["TARGET"])
    st.line_chart(curve.set_index("threshold")[["expected_loss", "expected_profit", "backtest_profit"]])
    st.caption(f"Break-even PD under these assumptions: {policy.break_even_pd(lgd, ead, margin):.1%}. "
               "Currency units are those of the dataset. Only previously granted loans have outcomes, "
               "so the effect of lending to people who were refused is unknown.")

with drivers_tab:
    st.subheader("Mean absolute SHAP value")
    st.bar_chart(table("importance").head(20), x="feature", y="mean_abs_shap", horizontal=True,
                 sort="-mean_abs_shap", height=560)

with fairness_tab:
    st.caption("Protected attributes are used only for this audit, never as model inputs. "
               "Rates are withheld for small groups. Figures use the pipeline's chosen threshold, "
               "not the simulator slider.")
    st.dataframe(table("fairness"), hide_index=True, width="stretch")
    st.subheader("Proxy check")
    st.dataframe(table("proxy"), hide_index=True)

with model_tab:
    st.subheader(f"Champion: {summary['champion']} (calibration: {summary['calibration_method']})")
    st.dataframe(table("model_comparison"), hide_index=True, width="stretch")
    st.image(str(results / "calibration.png"))
    st.subheader("By amount of credit history")
    st.dataframe(table("segments"), hide_index=True, width="stretch")
    st.subheader("Lift by risk decile")
    st.dataframe(table("lift"), hide_index=True, width="stretch")
    st.info("No out-of-time validation: the dataset has no application date.")
    if (results / "psi_unlabelled.csv").exists():
        st.subheader("PSI against application_test")
        st.dataframe(table("psi_unlabelled").head(15), hide_index=True)
