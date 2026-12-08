"""Packaging recommender: for a given shipment, try every packaging combo and pick the
one with the lowest EXPECTED total cost = packaging cost + P(damage) * claim cost."""
import itertools
import joblib
import pandas as pd
from common import *

CLAIM_COST = 1500


def recommend(shipment: dict, top_n: int = 5) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    rows = []
    for mat, cush, thick in itertools.product(MATERIALS, CUSHIONING, [3, 4, 5, 6]):
        if mat == "plastic_crate" and thick < 4:
            continue
        r = {**shipment, "box_material": mat, "cushioning": cush, "wall_thickness_mm": thick}
        r["packaging_cost_inr"] = packaging_cost(mat, cush, r["box_volume_l"], thick)
        rows.append(r)
    opts = pd.DataFrame(rows)
    opts["p_damage"] = model.predict_proba(opts[NUMERIC + CATEGORICAL])[:, 1]
    opts["expected_total_cost"] = opts.packaging_cost_inr + opts.p_damage * CLAIM_COST
    cols = ["box_material", "cushioning", "wall_thickness_mm", "packaging_cost_inr", "p_damage", "expected_total_cost"]
    return opts.sort_values("expected_total_cost")[cols].head(top_n).reset_index(drop=True)


EXAMPLE = dict(product_category="glassware", product_weight_kg=2.5, fragility_score=9, void_fill_pct=85,
               box_volume_l=8, distance_km=1800, carrier="B", n_handoffs=5, transit_days=5,
               avg_temp_c=32, humidity_pct=80, stacked=1)

if __name__ == "__main__":
    print(recommend(EXAMPLE).round(3).to_string())
