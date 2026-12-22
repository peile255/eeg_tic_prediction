from pathlib import Path
import json
import pickle
import hashlib

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "legacy" / "fold_p1"
CACHE = MODEL / "utils" / "data"
OUTPUT = ROOT / "results" / "E02_B_training_audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("E02-B TRAINING DATA INSPECTION")
print("=" * 70)

predictor = TabularPredictor.load(str(MODEL))

X, y = predictor.load_data_internal(data="train")

X = pd.DataFrame(X)
y = pd.Series(y)

print("\n========== TRAINING DATA ==========")
print("Samples:", len(X))
print("Features:", X.shape[1])
print("Label counts:", y.value_counts().to_dict())
print("Feature dtypes:", X.dtypes.value_counts().to_dict())
print("Index type:", type(X.index).__name__)
print("Unique index:", X.index.is_unique)
print("Label index aligned:", X.index.equals(y.index))

# Feature statistics

numeric = X.select_dtypes(include=[np.number])

values = numeric.to_numpy(dtype=np.float64)

feature_stats = pd.DataFrame({
    "feature_position": np.arange(numeric.shape[1]),
    "mean": numeric.mean().to_numpy(),
    "std": numeric.std(ddof=0).to_numpy(),
    "min": numeric.min().to_numpy(),
    "max": numeric.max().to_numpy(),
    "missing": numeric.isna().sum().to_numpy(),
    "unique_values": numeric.nunique().to_numpy()
})

feature_stats.to_csv(
    OUTPUT / "feature_statistics.csv",
    index=False
)

print("\n========== FEATURE STATISTICS ==========")
print("Numeric features:", numeric.shape[1])
print("NaN values:", int(np.isnan(values).sum()))
print("Infinite values:", int(np.isinf(values).sum()))
print("Global mean:", float(np.mean(values)))
print("Global std:", float(np.std(values)))
print("Minimum:", float(np.min(values)))
print("Maximum:", float(np.max(values)))

print(
    "Near-zero feature means:",
    int((feature_stats["mean"].abs() < 1e-3).sum())
)

print(
    "Near-unit feature stds:",
    int(((feature_stats["std"] - 1).abs() < 1e-3).sum())
)

print(
    "Constant features:",
    int((feature_stats["unique_values"] <= 1).sum())
)

# Duplicate sample audit

print("\n========== DUPLICATE SAMPLE AUDIT ==========")

duplicate_count = int(X.duplicated().sum())

print("Duplicate feature rows:", duplicate_count)

if X.index.equals(y.index):
    aligned = X.reset_index(drop=True).copy()
    aligned["__audit_label__"] = y.to_numpy()

    duplicate_with_label = int(
        aligned.duplicated().sum()
    )

    print(
        "Duplicate feature-label rows:",
        duplicate_with_label
    )

    print(
        "Duplicate feature ratio:",
        round(duplicate_count / len(X), 8)
    )

# Historical cache inspection

print("\n========== HISTORICAL CACHE ==========")

cache_records = []

for filename in ["X.pkl", "y.pkl", "X_val.pkl", "y_val.pkl"]:

    path = CACHE / filename

    if not path.exists():
        print(filename, "NOT FOUND")
        continue

    try:
        with path.open("rb") as f:
            obj = pickle.load(f)

        shape = getattr(obj, "shape", None)

        record = {
            "filename": filename,
            "size_bytes": path.stat().st_size,
            "object_type": type(obj).__name__,
            "shape": str(shape),
            "length": len(obj),
            "status": "PASS"
        }

        if filename.startswith("y"):
            record["label_counts"] = json.dumps({
                str(k): int(v)
                for k, v in pd.Series(obj).value_counts().items()
            })

        cache_records.append(record)

        print(record)

        del obj

    except Exception as e:
        cache_records.append({
            "filename": filename,
            "status": "FAIL",
            "error": str(e)
        })

        print(filename, "ERROR:", str(e))

pd.DataFrame(cache_records).to_csv(
    OUTPUT / "cache_inventory.csv",
    index=False
)

# Registered model information

print("\n========== REGISTERED MODELS ==========")

info = predictor.info()

model_info = info.get("model_info", {})

records = []

for name in predictor.model_names():

    details = model_info.get(name, {})
    bagged = details.get("bagged_info", {}) or {}

    record = {
        "model": name,
        "model_type": str(details.get("model_type")),
        "val_score": details.get("val_score"),
        "num_children": bagged.get("num_child_models"),
        "num_features": details.get("num_features"),
        "fit_time": details.get("fit_time"),
        "predict_time": details.get("predict_time")
    }

    records.append(record)
    print(record)

pd.DataFrame(records).to_csv(
    OUTPUT / "registered_model_details.csv",
    index=False
)

# Dataset count reconciliation

print("\n========== DATASET RECONCILIATION ==========")

expected_total = 142385
expected_positive = 14516
expected_negative = 127869

counts = y.value_counts()

actual_positive = int(counts.get(1, 0))
actual_negative = int(counts.get(0, 0))

print("Combined dataset:", expected_total)
print("Recovered training:", len(X))
print("Excluded windows:", expected_total - len(X))
print("Excluded positives:", expected_positive - actual_positive)
print("Excluded negatives:", expected_negative - actual_negative)

summary = {
    "training_samples": len(X),
    "features": X.shape[1],
    "positive_samples": actual_positive,
    "negative_samples": actual_negative,
    "duplicate_feature_rows": duplicate_count,
    "excluded_windows": expected_total - len(X),
    "excluded_positives": expected_positive - actual_positive,
    "excluded_negatives": expected_negative - actual_negative,
    "registered_models": len(predictor.model_names())
}

with (OUTPUT / "training_audit_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\nE02-B TRAINING DATA INSPECTION COMPLETED")
