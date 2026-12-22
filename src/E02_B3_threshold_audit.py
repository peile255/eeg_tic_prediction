from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

from autogluon.tabular import TabularPredictor

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "legacy" / "fold_p1"
OUTPUT = ROOT / "results" / "E02_B3_threshold_audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

predictor = TabularPredictor.load(str(MODEL))

X, y = predictor.load_data_internal(data="train")

model = predictor.model_best

proba = predictor.predict_proba_oof(
    model=model,
    transformed=False
)

if isinstance(proba, pd.DataFrame):
    proba = proba[1]

if not proba.index.is_unique or not y.index.is_unique:
    raise ValueError("Non-unique index")

if (
    len(proba) != len(y)
    or not proba.index.difference(y.index).empty
    or not y.index.difference(proba.index).empty
):
    raise ValueError("OOF-label index mismatch")

proba = proba.reindex(y.index)

p = proba.to_numpy(dtype=float)
target = y.to_numpy()

assert np.isfinite(p).all()
assert ((p >= 0) & (p <= 1)).all()

saved_threshold = float(predictor.decision_threshold)

thresholds = sorted(set(
    np.round(np.arange(0.01, 1.0, 0.01), 2).tolist()
    + [saved_threshold, 0.5]
))

records = []

for threshold in thresholds:

    pred = (p > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        target, pred, labels=[0, 1]
    ).ravel()

    records.append({
        "threshold": threshold,
        "accuracy": accuracy_score(target, pred),
        "f1": f1_score(target, pred, zero_division=0),
        "precision": precision_score(
            target, pred, zero_division=0
        ),
        "recall": recall_score(
            target, pred, zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": balanced_accuracy_score(
            target, pred
        ),
        "mcc": matthews_corrcoef(target, pred),
        "false_positive_rate": fp / (fp + tn),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    })

results = pd.DataFrame(records)

results.to_csv(
    OUTPUT / "threshold_sweep.csv",
    index=False
)

print("========== THRESHOLD AUDIT ==========")
print("Model:", model)
print("Samples:", len(target))
print("Saved threshold:", saved_threshold)

selected = results[
    np.isclose(results["threshold"], 0.5)
    | np.isclose(results["threshold"], saved_threshold)
]

print("\n========== HISTORICAL THRESHOLDS ==========")
print(selected.to_string(index=False))

best_f1 = results.loc[results["f1"].idxmax()]
best_mcc = results.loc[results["mcc"].idxmax()]
best_balanced = results.loc[
    results["balanced_accuracy"].idxmax()
]

summary = pd.DataFrame([
    {"criterion": "Maximum OOF F1", **best_f1.to_dict()},
    {"criterion": "Maximum OOF MCC", **best_mcc.to_dict()},
    {
        "criterion": "Maximum OOF Balanced Accuracy",
        **best_balanced.to_dict()
    }
])

summary.to_csv(
    OUTPUT / "threshold_optima.csv",
    index=False
)

selected.to_csv(
    OUTPUT / "historical_threshold_comparison.csv",
    index=False
)

print("\n========== OOF THRESHOLD OPTIMA ==========")
print(summary.to_string(index=False))

print("\nE02-B3 THRESHOLD AUDIT COMPLETED")
