"""Packaging Damage Predictor - Streamlit app.

RUN WITH:   streamlit run app.py
(NOT `python app.py` - that gives 'missing ScriptRunContext' warnings and no web page.)
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from common import *          # noqa: E402,F403
from optimize import recommend  # noqa: E402
from predict import score       # noqa: E402

st.set_page_config(page_title="Packaging Damage Predictor", page_icon="📦")
st.title("📦 Packaging Damage Predictor")
st.caption("Enter shipment details, click **Predict**, and get the damage risk plus the cheapest safe packaging.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run these first:  `cd src && python generate_data.py && python train.py`")
    st.stop()

# Category sits OUTSIDE the form so changing it can update the default fragility.
cat = st.selectbox("Product category", CATEGORIES)

with st.form("shipment_form"):
    c1, c2 = st.columns(2)
    with c1:
        weight = st.number_input("Weight (kg)", 0.1, 25.0, 2.0)
        volume = st.number_input("Box volume (L)", 0.5, 80.0, 8.0)
        frag = st.slider("Fragility (1-10)", 1, 10, FRAGILITY[cat], key=f"frag_{cat}")
        stacked = int(st.checkbox("Likely to be stacked", True))
        void = st.slider("Void fill (%) - how full the box is", 30, 100, 85)
    with c2:
        dist = st.number_input("Distance (km)", 20, 3500, 1200)
        carrier = st.selectbox("Carrier", CARRIERS)
        hand = st.slider("Handoffs", 1, 12, 4)
        days = st.slider("Transit days", 1, 14, 4)
        temp = st.slider("Avg temperature (°C)", 0, 50, 30)
        hum = st.slider("Humidity (%)", 15, 100, 70)

    st.subheader("Your current packaging")
    m = st.selectbox("Box material", MATERIALS)
    cu = st.selectbox("Cushioning", CUSHIONING)
    th = st.slider("Wall thickness (mm)", 2.0, 7.0, 3.0, 0.5)

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    ship = dict(product_category=cat, product_weight_kg=weight, fragility_score=frag,
                void_fill_pct=void, box_volume_l=volume, distance_km=dist, carrier=carrier,
                n_handoffs=hand, transit_days=days, avg_temp_c=temp, humidity_pct=hum, stacked=stacked)
    current = pd.DataFrame([{**ship, "box_material": m, "cushioning": cu, "wall_thickness_mm": th}])
    res = score(current).iloc[0]
    cost_now = packaging_cost(m, cu, volume, th)

    st.subheader("Result")
    a, b, c = st.columns(3)
    a.metric("Damage probability", f"{res.p_damage:.1%}")
    b.metric("Packaging cost", f"₹{cost_now:,.0f}")
    c.metric("Risk level", "HIGH" if res.high_risk else "OK")
    if res.high_risk:
        st.warning("This shipment is above the cost-optimal risk threshold. Consider upgrading the packaging below.")
    else:
        st.success("Risk is within the acceptable range for this packaging.")

    st.subheader("Recommended packaging (lowest expected total cost)")
    st.dataframe(recommend(ship).round(3), width="stretch")
else:
    st.info("Fill in the details above and press **Predict**.")