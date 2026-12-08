# 📦 Packaging Damage Predictor

Predict the probability that a shipment arrives **damaged**, and recommend the **cheapest packaging**
that keeps that risk acceptable.

## Business problem
Damaged parcels cost far more than good packaging (refund + reshipping + support ≈ ₹1,500 vs ₹30–140 for packaging).
But over-packaging every parcel wastes money. This project answers:
1. Which shipments are high risk **before** they ship?
2. What packaging minimises **expected total cost** = packaging cost + P(damage) × claim cost?

## Folder structure
```
packaging-damage-predictor/
├── data/shipments.csv        8,000 shipments, 16 features + target `damaged`
├── src/
│   ├── common.py             constants, column lists, packaging cost model
│   ├── generate_data.py      creates the dataset (synthetic, see note below)
│   ├── train.py              compares 3 models, picks best, tunes cost-based threshold
│   ├── predict.py            score one shipment or a whole CSV
│   └── optimize.py           packaging recommender (expected-cost minimiser)
├── models/damage_model.joblib   trained pipeline + threshold
├── reports/                  metrics.json, roc_calibration.png, feature_importance.png
├── app.py                    Streamlit app
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
cd src
python generate_data.py     # build data/shipments.csv
python train.py             # train + evaluate + save model and charts
python optimize.py          # demo recommendation for a fragile glassware shipment
cd .. && streamlit run app.py
```

## Method
- **Features:** product category, weight, fragility, box material, cushioning, wall thickness, void fill %,
  volume, distance, carrier, handoffs, transit days, temperature, humidity, stacking.
- **Preprocessing:** median imputation for missing sensor values, scaling (linear model), one-hot encoding.
- **Models compared:** Logistic Regression, Random Forest, Gradient Boosting (5-fold stratified CV, ROC-AUC).
- **Imbalance:** only ~12% of parcels are damaged, so I report PR-AUC and recall, not accuracy.
- **Decision threshold:** chosen by minimising business cost, not by defaulting to 0.5.
- **Calibration:** checked so a "30% risk" really means ~30%, which the recommender depends on.

## Results (hold-out test set, 1,600 shipments)
| Model | CV AUC | Test AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.769 | 0.795 | 0.373 |
| Random Forest | 0.754 | 0.754 | 0.300 |
| Gradient Boosting | 0.744 | 0.761 | 0.292 |

At the cost-optimal threshold (0.13) the model catches **74% of damaged parcels** and cuts total
damage-related cost by **~47%** versus doing nothing.

Logistic regression won because the data's underlying signal is mostly additive. I'd rather report that
honestly than force a fancier model to win.

## Important note on the data
The dataset is **synthetic**. Real damage data is proprietary. `generate_data.py` simulates damage
using plausible rules (fragile items, more handoffs, weak boxes, humidity weakening corrugated board, etc.)
plus noise and missing values. So the model validating those rules is a sanity check, **not** evidence about
real-world packaging. To use real data, supply a CSV with the same columns to `data/shipments.csv`.

## Ideas to extend
- Replace synthetic data with real logistics or returns data (e.g. e-commerce returns with "damaged" reason).
- Add SHAP explanations per shipment.
- Add a drop-test regression model predicting damage severity.
- Containerise the app with Docker and deploy on Streamlit Community Cloud.
