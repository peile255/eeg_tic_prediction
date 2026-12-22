from pathlib import Path
import json
import time
import inspect
import hashlib
import gc

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

ROOT = Path.home() / "eeg_tic_prediction"
MODELS = ROOT / "models/legacy"
OUT = ROOT / "results/E03_A1_inner_fold_metadata"

OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("=" * 75)
print("E03-A1 HISTORICAL INNER-FOLD METADATA RECOVERY")
print("=" * 75)


def summarize(value, depth=0):

    if value is None or isinstance(
        value, (str, int, float, bool)
    ):
        return value

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype)
        }

    if isinstance(value, (pd.Series, pd.DataFrame)):
        return {
            "type": type(value).__name__,
            "shape": list(value.shape)
        }

    if depth >= 3:
        return {
            "type": type(value).__name__
        }

    if isinstance(value, dict):
        return {
            str(k): summarize(v, depth + 1)
            for k, v in list(value.items())[:100]
        }

    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "length": len(value),
            "items": [
                summarize(v, depth + 1)
                for v in value[:30]
            ]
        }

    result = {
        "class": type(value).__name__,
        "module": type(value).__module__
    }

    if hasattr(value, "__dict__"):
        result["attributes"] = {
            k: summarize(v, depth + 1)
            for k, v in vars(value).items()
            if not callable(v)
        }

    return result


folds = sorted(
    MODELS.glob("fold_p*"),
    key=lambda p: int(p.name.split("p")[-1])
)

assert len(folds) == 14

records = []
child_records = []
splitter_records = []
source_records = {}
details = {}

for path in folds:

    print("\n" + "=" * 70)
    print(f"FOLD: {path.name}")
    print("=" * 70)

    predictor = TabularPredictor.load(
        str(path),
        require_version_match=True,
        require_py_version_match=True
    )

    trainer = predictor._trainer

    X, y = predictor.load_data_internal(
        data="train"
    )

    assert X.index.equals(y.index)
    assert X.index.is_unique

    names = predictor.model_names()

    details[path.name] = {
        "training_samples": len(X),
        "training_features": X.shape[1],
        "training_index_min": int(X.index.min()),
        "training_index_max": int(X.index.max()),
        "registered_models": names,
        "models": {}
    }

    for name in names:

        model = trainer.load_model(name)

        attributes = vars(model)

        selected_attributes = {
            k: summarize(v)
            for k, v in attributes.items()
            if any(
                term in k.lower()
                for term in [
                    "fold", "repeat", "seed",
                    "split", "group", "bag",
                    "oof", "random", "stratif"
                ]
            )
        }

        splitters = getattr(
            model, "_cv_splitters", None
        )

        children = getattr(model, "models", [])

        if children is None:
            children = []

        if splitters is None:
            splitter_list = []
        elif isinstance(splitters, (list, tuple)):
            splitter_list = list(splitters)
        else:
            splitter_list = [splitters]

        oof_counts = getattr(
            model, "_oof_pred_model_repeats", None
        )

        oof_coverage = None

        if oof_counts is not None:

            counts = np.asarray(oof_counts)

            oof_coverage = {
                "shape": list(counts.shape),
                "minimum": int(counts.min()),
                "maximum": int(counts.max()),
                "zero_count": int(
                    np.sum(counts == 0)
                )
            }

        record = {
            "fold": path.name,
            "model": name,
            "model_class": type(model).__name__,
            "child_count": len(children),
            "splitter_count": len(splitter_list),
            "random_state": getattr(
                model, "_random_state", None
            ),
            "k_fold": getattr(
                model, "_k", None
            ),
            "n_repeats": getattr(
                model, "_n_repeats", None
            ),
            "n_repeats_finished": getattr(
                model, "_n_repeats_finished", None
            ),
            "training_samples": len(X),
            "attribute_count": len(attributes)
        }

        records.append(record)

        model_detail = {
            "record": record,
            "attribute_names": sorted(attributes),
            "selected_attributes": selected_attributes,
            "oof_coverage": oof_coverage,
            "splitters": []
        }

        print(
            f"{name} | "
            f"class={type(model).__name__} | "
            f"children={len(children)} | "
            f"splitters={len(splitter_list)} | "
            f"seed={record['random_state']}"
        )

        for i, splitter in enumerate(splitter_list):

            metadata = summarize(splitter)

            model_detail["splitters"].append(
                metadata
            )

            splitter_records.append({
                "fold": path.name,
                "model": name,
                "splitter_index": i,
                "splitter_class": type(
                    splitter
                ).__name__,
                "splitter_module": type(
                    splitter
                ).__module__,
                "metadata_json": json.dumps(
                    metadata, default=str
                )
            })

            print(
                f"  Splitter {i}: "
                f"{type(splitter).__name__}"
            )

            try:
                source = inspect.getsource(
                    type(splitter)
                )

                digest = hashlib.sha256(
                    source.encode("utf-8")
                ).hexdigest()

                source_records[digest] = {
                    "class": type(splitter).__name__,
                    "module": type(splitter).__module__,
                    "source": source
                }

            except (OSError, TypeError):
                pass

        for i, child in enumerate(children):

            child_name = (
                child if isinstance(child, str)
                else getattr(
                    child, "name", str(type(child))
                )
            )

            child_records.append({
                "fold": path.name,
                "parent_model": name,
                "child_index": i,
                "child_name": child_name
            })

        details[path.name]["models"][name] = (
            model_detail
        )

        del model

    del predictor, trainer, X, y
    gc.collect()

inventory = pd.DataFrame(records)
children = pd.DataFrame(child_records)

splitters = pd.DataFrame(
    splitter_records,
    columns=[
        "fold",
        "model",
        "splitter_index",
        "splitter_class",
        "splitter_module",
        "metadata_json"
    ]
)

assert len(inventory) == 55

inventory.to_csv(
    OUT / "inner_fold_model_inventory.csv",
    index=False
)

children.to_csv(
    OUT / "child_model_inventory.csv",
    index=False
)

splitters.to_csv(
    OUT / "cv_splitter_inventory.csv",
    index=False
)

(OUT / "inner_fold_metadata.json").write_text(
    json.dumps(
        details,
        indent=2,
        default=str
    )
)

(OUT / "splitter_source_code.json").write_text(
    json.dumps(
        source_records,
        indent=2
    )
)

print("\n========== MODEL INVENTORY ==========")

print(
    inventory.to_string(index=False)
)

print("\n========== SPLITTER INVENTORY ==========")

if splitters.empty:
    print("No persisted CV splitters discovered.")
else:
    print(
        splitters.drop(
            columns="metadata_json"
        ).to_string(index=False)
    )

result = {
    "historical_folds": len(folds),
    "registered_models": len(inventory),
    "child_model_records": len(children),
    "cv_splitter_records": len(splitters),
    "models_with_persisted_splitters": int(
        (inventory["splitter_count"] > 0).sum()
    ),
    "unique_splitter_source_classes": len(
        source_records
    ),
    "exact_fold_membership_verified": False,
    "temporal_leakage_verified": False,
    "model_retraining": False,
    "model_inference_repeated": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "inner_fold_metadata_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(result, indent=2))

print("E03-A1 METADATA RECOVERY COMPLETED")
