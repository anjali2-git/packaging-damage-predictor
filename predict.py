"""Score one shipment (or a CSV of shipments) with the trained model.
Usage:  python src/predict.py                -> runs a demo shipment
        python src/predict.py new_orders.csv -> adds p_damage + high_risk columns"""
import sys
import joblib
import pandas as pd
from common import *

def score(df: pd.DataFrame) -> pd.DataFrame:
    b = joblib.load(MODEL_PATH)
    out = df.copy()
    out["p_damage"] = b["model"].predict_proba(df[NUMERIC + CATEGORICAL])[:, 1].round(3)
    out["high_risk"] = out["p_damage"] >= b["threshold"]
    return out

if __name__ == "__main__":
    if len(sys.argv) > 1:
        res = score(pd.read_csv(sys.argv[1]))
        res.to_csv("scored_shipments.csv", index=False); print(res.head())
    else:
        demo = pd.DataFrame([dict(product_category="ceramics", product_weight_kg=3, fragility_score=8,
            box_material="single_wall", cushioning="paper", wall_thickness_mm=3, void_fill_pct=60,
            box_volume_l=10, distance_km=2000, carrier="B", n_handoffs=6, transit_days=5,
            avg_temp_c=30, humidity_pct=85, stacked=1)])
        print(score(demo)[["p_damage", "high_risk"]])
