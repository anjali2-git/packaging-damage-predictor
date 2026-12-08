"""
Generate a synthetic-but-realistic packaging dataset (data/shipments.csv).

WHY SYNTHETIC? Real shipment-damage data is proprietary. Here the damage
probability comes from a hand-written "physics-like" rule set (fragile items,
more handoffs, weak boxes, high humidity weaken corrugated board, etc.) plus noise.
The ML model then has to *rediscover* these relationships from the data, which
lets us check that it learned something sensible. Swap in your own CSV with the
same columns to use real data.
"""
import numpy as np
import pandas as pd
from common import *

RNG = np.random.default_rng(42)
N = 8000
TARGET_RATE = 0.12  # ~12% of shipments get damaged

MAT_PROT = {"single_wall": 0.0, "double_wall": -0.8, "corrugated_plus": -1.3, "plastic_crate": -1.6}
CUSH_PROT = {"none": 0.0, "paper": -0.4, "air_pillow": -0.7, "bubble_wrap": -0.9, "foam": -1.4}
CARRIER_EFFECT = {"A": 0.0, "B": 0.3, "C": -0.2}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def build() -> pd.DataFrame:
    cat = RNG.choice(CATEGORIES, N, p=[.18, .12, .10, .12, .14, .18, .16])
    fragility = np.clip([FRAGILITY[c] + RNG.integers(-1, 2) for c in cat], 1, 10)
    weight = np.round(np.clip(RNG.lognormal(0.2, 0.7, N), 0.1, 25), 2)
    material = RNG.choice(MATERIALS, N, p=[.35, .35, .2, .1])
    cushion = RNG.choice(CUSHIONING, N, p=[.12, .25, .2, .28, .15])
    thickness = np.round(np.where(material == "plastic_crate", RNG.uniform(4, 7, N),
                                  RNG.choice([2, 3, 4, 5, 6], N)), 1)
    void_fill = np.round(np.clip(RNG.normal(80, 15, N), 30, 100), 0)
    volume = np.round(np.clip(weight * RNG.uniform(1.5, 6, N), 0.5, 80), 1)
    distance = np.round(np.clip(RNG.gamma(2.2, 450, N), 20, 3500), 0)
    carrier = RNG.choice(CARRIERS, N, p=[.4, .3, .3])
    handoffs = np.clip(np.round(distance / 600 + RNG.poisson(1.5, N)), 1, 12).astype(int)
    transit = np.clip(np.round(distance / 500 + RNG.poisson(1.5, N)), 1, 14).astype(int)
    temp = np.round(RNG.normal(28, 7, N), 1)
    humidity = np.round(np.clip(RNG.normal(65, 18, N), 15, 100), 0)
    stacked = RNG.binomial(1, 0.35, N)

    logit = (0.30 * fragility + 0.05 * weight + 0.22 * handoffs + 0.25 * distance / 1000
             + 0.4 * stacked
             + np.array([MAT_PROT[m] for m in material])
             + np.array([CUSH_PROT[c] for c in cushion])
             + np.array([CARRIER_EFFECT[c] for c in carrier])
             - 0.15 * (thickness - 3)
             + 0.03 * np.clip(80 - void_fill, 0, None)                     # too much empty space
             + 0.025 * np.clip(humidity - 75, 0, None) * (material != "plastic_crate")  # wet board weakens
             + 0.03 * np.clip(temp - 38, 0, None) * np.isin(cat, ["cosmetics", "food_jars"])
             + RNG.normal(0, 0.6, N))
    # Calibrate intercept so the overall damage rate is ~TARGET_RATE
    lo, hi = -20, 20
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if sigmoid(logit + mid).mean() > TARGET_RATE else (mid, hi)
    damaged = RNG.binomial(1, sigmoid(logit + (lo + hi) / 2))

    df = pd.DataFrame({
        "shipment_id": [f"SH{100000 + i}" for i in range(N)],
        "product_category": cat, "product_weight_kg": weight, "fragility_score": fragility,
        "box_material": material, "cushioning": cushion, "wall_thickness_mm": thickness,
        "void_fill_pct": void_fill, "box_volume_l": volume, "distance_km": distance,
        "carrier": carrier, "n_handoffs": handoffs, "transit_days": transit,
        "avg_temp_c": temp, "humidity_pct": humidity, "stacked": stacked,
    })
    df["packaging_cost_inr"] = [packaging_cost(m, c, v, t) for m, c, v, t in
                                zip(df.box_material, df.cushioning, df.box_volume_l, df.wall_thickness_mm)]
    df[TARGET] = damaged

    # Make it messy like real life: missing sensor readings
    for col, frac in [("humidity_pct", 0.04), ("avg_temp_c", 0.03), ("void_fill_pct", 0.02)]:
        df.loc[RNG.random(N) < frac, col] = np.nan
    return df


if __name__ == "__main__":
    df = build()
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows -> {DATA_PATH}")
    print(f"Damage rate: {df[TARGET].mean():.1%}")
