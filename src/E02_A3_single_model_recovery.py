from pathlib import Path
import os
import json
import time
import traceback
import gc

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "legacy" / "fold_p1"
OUTPUT = ROOT / "results" / "E02_fold_p1_recovery"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("E02-A3 SINGLE MODEL RECOVERY")
print("=" * 70)
print("Model path:", MODEL)

# 1. Load predictor

start = time.time()

predictor = TabularPredictor.load(
    str(MODEL),
    require_version_match=True,
    require_py_version_match=True
)

print("PREDICTOR LOAD PASSED")
print("Load time:", round(time.time() - start, 3))

print("Label:", predictor.label)
print("Problem type:", predictor.problem_type)
print("Evaluation metric:", predictor.eval_metric)
print("Class labels:", predictor.class_labels)
print("Best model:", predictor.model_best)

# 2. Recover historical leaderboard

leaderboard = predictor.leaderboard(
    silent=True
)

leaderboard.to_csv(
    OUTPUT / "historical_leaderboard.csv",
    index=False
)

print("\n========== HISTORICAL LEADERBOARD ==========")
print(leaderboard.to_string(index=False))

model_names = predictor.model_names()

print("\nRegistered models:", len(model_names))

# 3. Inspect internal training data

print("\n========== INTERNAL DATA SUMMARY ==========")

data_summary = []
datasets = {}

for split in ["train", "val"]:

    try:
        X, y = predictor.load_data_internal(
            data=split
        )

        if X is None or y is None:
            print(split, "not available")
            continue

        datasets[split] = (X, y)

        counts = pd.Series(y).value_counts()

        row = {
            "split": split,
            "samples": len(X),
            "features": X.shape[1],
            "labels": len(y),
            "missing_values": int(
                X.isna().sum().sum()
            ),
            "class_distribution": json.dumps({
                str(k): int(v)
                for k, v in counts.items()
            })
        }

        data_summary.append(row)

        print(row)

    except Exception as e:
        print("DATA LOAD ERROR:", split, str(e))

pd.DataFrame(data_summary).to_csv(
    OUTPUT / "internal_data_summary.csv",
    index=False
)

# 4. Select a small compatibility-test batch

if "val" in datasets:
    sample_source = "val"
elif "train" in datasets:
    sample_source = "train"
else:
    raise RuntimeError("No internal data available")

X_source, _ = datasets[sample_source]

X_sample = X_source.sample(
    n=min(32, len(X_source)),
    random_state=42
)

print("\n========== INFERENCE TEST ==========")
print("Sample source:", sample_source)
print("Sample shape:", X_sample.shape)

# 5. Test every registered model

results = []

for name in model_names:

    print("\nTesting:", name, flush=True)

    start = time.time()

    try:
        probabilities = predictor.predict_proba(
            X_sample,
            model=name,
            transform_features=False
        )

        values = np.asarray(probabilities)

        valid = (
            len(values) == len(X_sample)
            and np.isfinite(values).all()
            and (values >= 0).all()
            and (values <= 1).all()
        )

        if values.ndim == 2:
            valid = valid and np.allclose(
                values.sum(axis=1),
                1.0,
                atol=1e-5
            )

        status = "PASS" if valid else "FAIL"

        results.append({
            "model": name,
            "status": status,
            "samples": len(values),
            "inference_seconds": round(
                time.time() - start, 6
            ),
            "error": ""
        })

        print(status, name, flush=True)

    except Exception as e:

        results.append({
            "model": name,
            "status": "FAIL",
            "samples": 0,
            "inference_seconds": round(
                time.time() - start, 6
            ),
            "error": str(e)
        })

        print("FAIL:", name)
        traceback.print_exc()

    gc.collect()

    pd.DataFrame(results).to_csv(
        OUTPUT / "model_inference_status.csv",
        index=False
    )

# 6. Final recovery summary

passed = sum(
    r["status"] == "PASS" for r in results
)

failed = len(results) - passed

summary = {
    "fold": "fold_p1",
    "predictor_loaded": True,
    "registered_models": len(model_names),
    "passed_models": passed,
    "failed_models": failed,
    "best_model": predictor.model_best,
    "sample_source": sample_source,
    "sample_size": len(X_sample)
}

with (OUTPUT / "recovery_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n========== RECOVERY SUMMARY ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

if failed == 0:
    print("ALL MODEL INFERENCE TESTS PASSED")
else:
    print("PARTIAL MODEL RECOVERY")

print("E02-A3 RECOVERY AUDIT COMPLETED")
