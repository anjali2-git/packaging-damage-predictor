"""Train, compare and evaluate models; save the best one plus report charts."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from common import *

# Business assumption: a damaged shipment costs far more than the extra packaging to prevent it
CLAIM_COST = 1500   # INR: refund + reshipping + support for one damaged parcel
REVIEW_COST = 150   # INR: cost of upgrading packaging for a flagged parcel


def make_preprocessor(scale: bool):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def candidates():
    return {
        "logistic_regression": Pipeline([("pre", make_preprocessor(True)),
                                         ("clf", LogisticRegression(max_iter=2000))]),
        "random_forest": Pipeline([("pre", make_preprocessor(False)),
                                   ("clf", RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=0))]),
        "gradient_boosting": Pipeline([("pre", make_preprocessor(False)),
                                       ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                                              max_depth=4, random_state=0))]),
    }


def best_threshold(y, p):
    """Pick the probability cut-off that minimises total business cost."""
    grid = np.linspace(0.02, 0.9, 89)
    costs = []
    for t in grid:
        flag = p >= t
        fn = ((~flag) & (y == 1)).sum()
        fp_or_tp = flag.sum()
        costs.append(fn * CLAIM_COST + fp_or_tp * REVIEW_COST)
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    results, fitted = {}, {}
    for name, pipe in candidates().items():
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        results[name] = {"cv_auc": round(float(cv_auc), 4), "test_auc": round(roc_auc_score(y_te, p), 4),
                         "test_pr_auc": round(average_precision_score(y_te, p), 4),
                         "brier": round(brier_score_loss(y_te, p), 4)}
        fitted[name] = pipe
        print(f"{name:22s} {results[name]}")

    best_name = max(results, key=lambda n: results[n]["cv_auc"])
    best = fitted[best_name]
    p = best.predict_proba(X_te)[:, 1]
    thr, cost = best_threshold(y_te.values, p)
    flag = p >= thr
    tn, fp, fn, tp = confusion_matrix(y_te, flag).ravel()
    baseline_cost = int(y_te.sum()) * CLAIM_COST  # do nothing: pay every claim
    summary = {
        "best_model": best_name, "all_models": results, "threshold": round(thr, 3),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "recall_damaged": round(tp / (tp + fn), 3), "precision_damaged": round(tp / max(tp + fp, 1), 3),
        "cost_with_model_inr": int(cost), "cost_do_nothing_inr": baseline_cost,
        "saving_pct": round(100 * (1 - cost / baseline_cost), 1),
    }
    print(json.dumps(summary, indent=2))

    joblib.dump({"model": best, "threshold": thr, "name": best_name}, MODEL_PATH)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))

    # --- Charts ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_te, y_te, ax=ax[0], name=name)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_title("ROC curves")
    CalibrationDisplay.from_estimator(best, X_te, y_te, n_bins=10, ax=ax[1], name=best_name)
    ax[1].set_title("Calibration (do probabilities mean what they say?)")
    plt.tight_layout(); plt.savefig(REPORTS / "roc_calibration.png", dpi=130); plt.close()

    imp = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=8, random_state=0, n_jobs=-1)
    order = np.argsort(imp.importances_mean)
    plt.figure(figsize=(7, 5))
    plt.barh(np.array(X_te.columns)[order], imp.importances_mean[order])
    plt.xlabel("Drop in ROC-AUC when feature is shuffled"); plt.title("What drives packaging damage?")
    plt.tight_layout(); plt.savefig(REPORTS / "feature_importance.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
