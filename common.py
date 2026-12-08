"""Shared constants and the packaging cost model used by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "shipments.csv"
MODEL_PATH = ROOT / "models" / "damage_model.joblib"
REPORTS = ROOT / "reports"

MATERIALS = ["single_wall", "double_wall", "corrugated_plus", "plastic_crate"]
CUSHIONING = ["none", "paper", "air_pillow", "bubble_wrap", "foam"]
CATEGORIES = ["electronics", "glassware", "ceramics", "food_jars", "cosmetics", "books", "apparel"]
CARRIERS = ["A", "B", "C"]

# Fragility 1-10 (how easily the product breaks), with some spread per category
FRAGILITY = {"electronics": 7, "glassware": 9, "ceramics": 8, "food_jars": 6,
             "cosmetics": 5, "books": 2, "apparel": 1}

NUMERIC = ["product_weight_kg", "fragility_score", "wall_thickness_mm", "void_fill_pct",
           "box_volume_l", "distance_km", "n_handoffs", "transit_days",
           "avg_temp_c", "humidity_pct", "stacked"]
CATEGORICAL = ["product_category", "box_material", "cushioning", "carrier"]
TARGET = "damaged"

# ---- Packaging cost model (INR per shipment) ----
MATERIAL_COST = {"single_wall": 20, "double_wall": 35, "corrugated_plus": 50, "plastic_crate": 80}
CUSHION_COST = {"none": 0, "paper": 8, "air_pillow": 14, "bubble_wrap": 18, "foam": 30}


def packaging_cost(material: str, cushioning: str, volume_l: float, thickness_mm: float) -> float:
    base = MATERIAL_COST[material] * (1 + volume_l / 50)
    return round(base + CUSHION_COST[cushioning] + 3 * thickness_mm, 2)
