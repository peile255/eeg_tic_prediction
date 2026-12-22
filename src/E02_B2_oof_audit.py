from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

from autogluon.tabular import TabularPredictor

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "legacy" / "fold_p1"
CACHE = MODEL / "utils" / "data"
OUTPUT = ROOT / "results" / "E02_B2_oof_audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("E02-B2 INDEX, OOF AND ENSEMBLE AUDIT")
print("=" * 70)

predictor = TabularPredictor.load(str(MODEL))

X, y = predictor.load_data_internal(data="train")

X = pd.DataFrame(X)
y = pd.Series(y)

# 1. Training index audit

print("\n========== TRAINING INDEX ==========")

index = X.index

print("Index type:", type(index).__name__)
print("Index dtype:", index.dtype)
print("Index unique:", index.is_unique)
print("Index monotonic:", index.is_monotonic_increasing)
print("Index minimum:", index.min())
print("Index maximum:", index.max())
print("Feature-label index aligned:", index.equals(y.index))

if pd.api.types.is_integer_dtype(index.dtype):
    sorted_index = np.sort(index.to_numpy())
    gaps = np.diff(sorted_index)

    print("Index gaps greater than one:", int((gaps > 1).sum()))

    if len(gaps):
        print("Largest index gap:", int(gaps.max()))

# 2. Historical validation cache audit

print("\n========== VALIDATION CACHE AUDIT ==========")

X_val = pd.read_pickle(CACHE / "X_val.pkl")
y_val = pd.read_pickle(CACHE / "y_val.pkl")

print("Validation shape:", X_val.shape)
print("Validation label counts:", y_val.value_counts().to_dict())
print("Validation index unique:", X_val.index.is_unique)
print("Validation index aligned:", X_val.index.equals(y_val.index))

shared_index = X.index.intersection(X_val.index)

print("Shared index values:", len(shared_index))
print("Same feature columns:", X.columns.equals(X_val.columns))

if X.columns.equals(X_val.columns):
    train_hash = pd.util.hash_pandas_object(
        X, index=False
    )

    val_hash = pd.util.hash_pandas_object(
        X_val, index=False
    )

    matches = val_hash.isin(train_hash)

    print("Matching feature hashes:", int(matches.sum()))
    print("Matching feature hash ratio:", float(matches.mean()))

    # Verify hash matches using actual feature values.
    candidates = X_val.loc[matches].drop_duplicates()

    if len(candidates):
        exact_matches = candidates.merge(
            X.drop_duplicates(),
            how="inner"
        )

        print(
            "Distinct exact matching feature rows:",
            len(exact_matches)
        )
    else:
        print("Distinct exact matching feature rows: 0")

# 3. Recover OOF predictions

print("\n========== OOF PERFORMANCE ==========")

records = []

for name in predictor.model_names():

    print("\nModel:", name)

    try:
        proba = predictor.predict_proba_oof(
            model=name,
            transformed=False
        )

        if isinstance(proba, pd.DataFrame):
            proba = proba[1]

        proba = pd.Series(proba)

        if not proba.index.is_unique:
            raise ValueError("OOF index is not unique")

        if not y.index.is_unique:
            raise ValueError("Label index is not unique")

        if (
            len(proba) != len(y)
            or not proba.index.difference(y.index).empty
            or not y.index.difference(proba.index).empty
        ):
            raise ValueError("OOF-label index mismatch")

        proba = proba.reindex(y.index)

        p = proba.to_numpy(dtype=float)
        target = y.to_numpy()

        if not np.isfinite(p).all():
            raise ValueError("Non-finite probabilities")

        if ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid probabilities")

        threshold = 0.5
        pred = (p > threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            target, pred, labels=[0, 1]
        ).ravel()

        row = {
            "model": name,
            "samples": len(target),
            "threshold": threshold,
            "accuracy": accuracy_score(target, pred),
            "f1": f1_score(target, pred),
            "precision": precision_score(
                target, pred, zero_division=0
            ),
            "recall": recall_score(target, pred),
            "specificity": tn / (tn + fp),
            "roc_auc": roc_auc_score(target, p),
            "average_precision": average_precision_score(
                target, p
            ),
            "balanced_accuracy": balanced_accuracy_score(
                target, pred
            ),
            "mcc": matthews_corrcoef(target, pred),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "status": "PASS"
        }

        records.append(row)

        print(json.dumps(row, indent=2))

    except Exception as e:
        records.append({
            "model": name,
            "status": "FAIL",
            "error": str(e)
        })

        traceback.print_exc()

pd.DataFrame(records).to_csv(
    OUTPUT / "oof_performance.csv",
    index=False
)

# 4. Ensemble structure

print("\n========== ENSEMBLE STRUCTURE ==========")

info = predictor.info()
model_info = info.get("model_info", {})

for name in predictor.model_names():

    details = model_info.get(name, {})

    print("\nModel:", name)

    for key in [
        "stacker_info",
        "bagged_info",
        "model_weights"
    ]:
        if key in details:
            print(
                key,
                json.dumps(
                    details[key],
                    default=str,
                    indent=2
                )
            )

print("\nDecision threshold:",
      getattr(predictor, "decision_threshold", None))

passed = sum(r["status"] == "PASS" for r in records)

print("\n========== AUDIT SUMMARY ==========")
print("Registered models:", len(records))
print("OOF recovery passed:", passed)
print("OOF recovery failed:", len(records) - passed)
print("E02-B2 OOF AUDIT COMPLETED")
