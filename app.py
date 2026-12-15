"""Streamlit app: estimate the recorded closure time of a 311 service request.

The employee enters a new request, sees the model's estimate and an
explanation, then ACCEPTS it or ADJUSTS it. The employee makes the final call.

Run:  streamlit run app.py
"""

from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "models/closure_time_model.joblib"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FRIENDLY = {
    "complaint_type": "Request type",
    "agency": "Responsible agency",
    "borough": "Borough",
    "request_month": "Month received",
    "request_weekday": "Day of week received",
}


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def explain_linear(bundle, row):
    """Exact breakdown for the linear model (it was trained on log(1 + days)).

    Each input moves the prediction up or down compared with an average past
    request. Effects are multiplicative because the model works on a log scale.
    """
    pipe = bundle["model"].regressor_
    prep, lin = pipe.named_steps["prep"], pipe.named_steps["model"]
    x = prep.transform(row)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    diff = (x - np.array(bundle["encoded_means"])) * lin.coef_
    names = prep.get_feature_names_out()
    effects = {}
    for name, value in zip(names, diff):
        col = name.split("__", 1)[1]
        feature = next(f for f in bundle["features"] if col == f or col.startswith(f + "_"))
        effects[feature] = effects.get(feature, 0.0) + value
    # In this sample every request type belongs to exactly one agency, so the
    # model cannot separate the two effects: show them together.
    if "complaint_type" in effects and "agency" in effects:
        effects["complaint_type"] += effects.pop("agency")
    labels = {**FRIENDLY, "complaint_type": "Request type (and its agency)"}
    return {labels[f]: float(np.exp(v)) for f, v in effects.items()}


st.set_page_config(page_title="311 Request Closure Time Estimate", page_icon="🗂️")
bundle = load_bundle()

st.title("311 Request Closure Time Estimate")
st.caption(
    "Teaching prototype (BAIE 5230). Trained on a public sample of NYC 311 requests "
    "from 2024. The estimate is advisory: it is **not** a promised deadline and "
    "does not decide how the request is handled."
)

if "decisions" not in st.session_state:
    st.session_state.decisions = []
if "estimate" not in st.session_state:
    st.session_state.estimate = None

# --- 1. Input ---------------------------------------------------------------
st.subheader("1. New request")
types = sorted(bundle["type_to_agency"])
c1, c2 = st.columns(2)
with c1:
    complaint_type = st.selectbox("Request type", types, index=types.index("Street Light Condition"))
    agency = bundle["type_to_agency"][complaint_type]
    st.text_input("Responsible agency (assigned)", agency, disabled=True)
with c2:
    created = st.date_input("Date received", value=date(2024, 12, 2))
    st.caption("Example values only. Change them to match the case.")

row = pd.DataFrame([{
    "complaint_type": complaint_type,
    "agency": agency,
    "borough": "UNKNOWN",  # not used by the selected model
    "request_month": created.month,
    "request_weekday": created.weekday(),
}])[bundle["features"]]

if st.button("Predict closure time", type="primary"):
    days = float(np.clip(bundle["model"].predict(row)[0], 0, None))
    st.session_state.estimate = {
        "complaint_type": complaint_type, "agency": agency,
        "date_received": str(created), "estimate": round(days, 1),
    }

# --- 2. Recommendation + explanation ----------------------------------------
est = st.session_state.estimate
if est:
    st.subheader("2. Model estimate")
    st.metric("Estimated days until the request is closed in the 311 system", f"{est['estimate']:.1f} days")
    low, high = bundle["train_range_by_type"][est["complaint_type"]]
    st.write(
        f"For comparison: in past **{est['complaint_type']}** requests, half were closed "
        f"between **{low} and {high} days** (middle 50% of training data)."
    )
    st.info(
        f"Model: {bundle['model_name']}. On held-out requests (Nov–Dec 2024) its average "
        f"error was about **{bundle['test_mae']:.1f} days**, mainly because a few requests "
        "stay open for months. The model tends to **under-estimate** long cases, so a "
        "cautious employee may want to round up."
    )

    with st.expander("Why this estimate?", expanded=True):
        if bundle["model_name"] == "Linear Regression":
            effects = explain_linear(bundle, row)
            table = pd.DataFrame(
                [{"Input": k,
                  "Effect vs. an average past request": f"× {v:.2f}",
                  "Direction": "longer" if v > 1.02 else ("shorter" if v < 0.98 else "about the same")}
                 for k, v in effects.items()]
            )
            st.table(table)
            st.caption("× 2.00 means this input roughly doubles the typical time; × 0.50 halves it.")
        st.write(
            "**Plain-language explanation for the citizen:** "
            f"\"Requests of the type *{est['complaint_type']}*, handled by {est['agency']}, "
            f"were usually closed in about {est['estimate']:.0f}–{max(high, est['estimate']):.0f} days "
            "in past records. This is an estimate based on similar past requests, not a "
            "guarantee. A city employee has reviewed it.\""
        )

    # --- 3. Employee decision --------------------------------------------------
    st.subheader("3. Employee decision")
    a, b = st.columns(2)
    with a:
        if st.button("✅ Accept estimate"):
            st.session_state.decisions.append({**est, "final_days": est["estimate"], "action": "accepted"})
            st.success(f"Accepted: {est['estimate']:.1f} days will be communicated.")
    with b:
        new_value = st.number_input("Adjusted estimate (days)", min_value=0.0, max_value=365.0,
                                    value=float(est["estimate"]), step=0.5)
        reason = st.text_input("Reason for change (optional)")
        if st.button("✏️ Save adjusted estimate"):
            st.session_state.decisions.append(
                {**est, "final_days": round(new_value, 1), "action": "adjusted", "reason": reason})
            st.success(f"Adjusted: {new_value:.1f} days will be communicated (employee decision).")

# --- Decision log (this session only, no database) ---------------------------
if st.session_state.decisions:
    st.subheader("Decisions in this session")
    st.dataframe(pd.DataFrame(st.session_state.decisions), hide_index=True)
