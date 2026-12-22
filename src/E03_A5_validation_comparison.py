from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix
)

ROOT = Path.home() / "eeg_tic_prediction"

OUT = ROOT / "results/E03_A5_validation_comparison"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260810
N_FOLDS = 5
N_THREADS = 4

start = time.perf_counter()

previous = json.loads(
    (
        ROOT
        / "results/E03_A4_near_duplicate_audit"
        / "near_duplicate_audit_summary.json"
    ).read_text()
)

assert previous["status"] == "PASS"

print("=" * 75)
print("E03-A5 VALIDATION PROTOCOL COMPARISON")
print("=" * 75)

# --------------------------------------------------
# Load unnormalized historical PSD features
# --------------------------------------------------

with np.load(
    ROOT / "data/features/combined_PSD.npz",
    allow_pickle=False
) as data:

    X = data["features"].astype(np.float64)

    y = data["class_label"].reshape(-1).astype(int)

    groups = np.char.lower(
        data["group"].astype(str)
    )

assert X.shape == (142385, 130)
assert len(y) == len(groups) == len(X)
assert int(y.sum()) == 14516
assert np.isfinite(X).all()
assert set(np.unique(y)) == {0, 1}

patients = np.unique(groups)

assert len(patients) == 14

all_indices = np.arange(len(X))

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

positions = np.zeros(len(X), dtype=np.int64)

for p, idx in patient_indices.items():

    positions[idx] = np.arange(len(idx))

# --------------------------------------------------
# Fixed model configuration
# --------------------------------------------------

MODEL_PARAMS = {
    "objective": "binary",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "random_state": SEED,
    "n_jobs": N_THREADS,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1
}

(OUT / "model_configuration.json").write_text(
    json.dumps(MODEL_PARAMS, indent=2)
)

# --------------------------------------------------
# Validation protocols
# --------------------------------------------------

splits = []

random_cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)

for fold, (train, test) in enumerate(
    random_cv.split(X, y), start=1
):

    splits.append((
        "V0_Random_Stratified",
        str(fold),
        train,
        test,
        0
    ))

blocks = {
    p: np.array_split(idx, N_FOLDS)
    for p, idx in patient_indices.items()
}

protocols = [
    ("V1_Temporal_Block", 0),
    ("V2_Purged_20", 20),
    ("V3_Purged_60", 60),
    ("V4_Purged_120", 120),
    ("V5_Purged_300", 300)
]

for protocol, gap in protocols:

    for fold in range(N_FOLDS):

        test = np.sort(
            np.concatenate([
                blocks[p][fold]
                for p in patients
            ])
        )

        train_parts = []

        for p in patients:

            idx = patient_indices[p]

            test_pos = positions[
                blocks[p][fold]
            ]

            left = int(test_pos.min())
            right = int(test_pos.max())

            pos = positions[idx]

            keep = (
                (pos < left - gap)
                | (pos > right + gap)
            )

            train_parts.append(idx[keep])

        train = np.sort(
            np.concatenate(train_parts)
        )

        splits.append((
            protocol,
            str(fold + 1),
            train,
            test,
            gap
        ))

for p in patients:

    train = all_indices[groups != p]

    test = all_indices[groups == p]

    splits.append((
        "V6_Leave_One_Patient_Out",
        str(p),
        train,
        test,
        None
    ))

assert len(splits) == 44

# --------------------------------------------------
# Split verification
# --------------------------------------------------

def audit_split(protocol, train, test, gap):

    assert len(np.intersect1d(train, test)) == 0

    assert len(np.unique(train)) == len(train)
    assert len(np.unique(test)) == len(test)

    assert len(np.unique(y[train])) == 2

    shared = np.intersect1d(
        groups[train],
        groups[test]
    )

    nearest = []

    for p in shared:

        a = np.sort(
            positions[train[groups[train] == p]]
        )

        b = positions[
            test[groups[test] == p]
        ]

        loc = np.searchsorted(a, b)

        left = a[np.maximum(loc - 1, 0)]

        right = a[
            np.minimum(loc, len(a) - 1)
        ]

        nearest.append(
            np.minimum(
                np.abs(b - left),
                np.abs(b - right)
            )
        )

    if nearest:

        nearest = np.concatenate(nearest)

        minimum = int(nearest.min())

        exposure_19 = float(
            (nearest <= 19).mean()
        )

    else:

        minimum = None
        exposure_19 = 0.0

    if protocol.startswith("V6"):

        assert len(shared) == 0

    elif gap is not None and gap > 0:

        assert minimum > gap

    return {
        "train_windows": len(train),
        "test_windows": len(test),
        "excluded_windows": (
            len(X) - len(train) - len(test)
        ),
        "train_positive": int(y[train].sum()),
        "test_positive": int(y[test].sum()),
        "train_patients": len(
            np.unique(groups[train])
        ),
        "test_patients": len(
            np.unique(groups[test])
        ),
        "shared_patients": len(shared),
        "minimum_position_distance": minimum,
        "exposure_within_19_positions": exposure_19
    }

audit_records = []

for protocol, fold, train, test, gap in splits:

    audit_records.append({
        "protocol": protocol,
        "fold": fold,
        "purge_gap": gap,
        **audit_split(
            protocol, train, test, gap
        )
    })

audit = pd.DataFrame(audit_records)

audit.to_csv(
    OUT / "split_audit.csv",
    index=False
)

print("\nSPLIT AUDIT")

print(audit.to_string(index=False))

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(true, prob):

    pred = (prob > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        true,
        pred,
        labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(true)) == 2

    return {
        "windows": len(true),
        "positive_windows": int(true.sum()),
        "prevalence": float(true.mean()),
        "roc_auc": (
            roc_auc_score(true, prob)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(true, prob)
            if both_classes else np.nan
        ),
        "accuracy": accuracy_score(true, pred),
        "balanced_accuracy": (
            balanced_accuracy_score(true, pred)
            if both_classes else np.nan
        ),
        "precision": precision_score(
            true, pred, zero_division=0
        ),
        "recall": recall_score(
            true, pred, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp)
            if tn + fp else np.nan
        ),
        "f1": f1_score(
            true, pred, zero_division=0
        ),
        "mcc": matthews_corrcoef(true, pred),
        "brier_score": brier_score_loss(
            true, prob
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

# --------------------------------------------------
# Model training
# --------------------------------------------------

metric_records = []
prediction_records = []

for number, (
    protocol, fold, train, test, gap
) in enumerate(splits, start=1):

    task_start = time.perf_counter()

    print(
        f"\n[{number}/44] {protocol} "
        f"fold={fold} "
        f"train={len(train)} "
        f"test={len(test)}",
        flush=True
    )

    model = LGBMClassifier(**MODEL_PARAMS)

    model.fit(X[train], y[train])

    prob = model.predict_proba(
        X[test]
    )[:, 1]

    assert len(prob) == len(test)
    assert np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()

    metrics = evaluate(y[test], prob)

    elapsed = time.perf_counter() - task_start

    metric_records.append({
        "protocol": protocol,
        "fold": fold,
        "purge_gap": gap,
        "train_windows": len(train),
        "elapsed_seconds": elapsed,
        **metrics
    })

    prediction_records.append(
        pd.DataFrame({
            "protocol": protocol,
            "fold": fold,
            "patient": groups[test],
            "sample_index": test,
            "label": y[test],
            "probability": prob,
            "prediction": (
                prob > 0.5
            ).astype(int)
        })
    )

    pd.DataFrame(metric_records).to_csv(
        OUT / "fold_metrics_checkpoint.csv",
        index=False
    )

    print(
        f"AUC={metrics['roc_auc']:.6f} "
        f"AP={metrics['average_precision']:.6f} "
        f"F1={metrics['f1']:.6f} "
        f"time={elapsed:.2f}s",
        flush=True
    )

    del model

# --------------------------------------------------
# Verify complete prediction coverage
# --------------------------------------------------

fold_metrics = pd.DataFrame(metric_records)

predictions = pd.concat(
    prediction_records,
    ignore_index=True
)

assert len(fold_metrics) == 44

assert len(predictions) == 142385 * 7

assert not predictions.duplicated([
    "protocol",
    "sample_index"
]).any()

for protocol, frame in predictions.groupby(
    "protocol"
):

    assert len(frame) == len(X)

    assert int(frame["label"].sum()) == 14516

    assert np.array_equal(
        np.sort(frame["sample_index"]),
        all_indices
    )

# --------------------------------------------------
# Patient-level and pooled evaluation
# --------------------------------------------------

patient_records = []

for (protocol, patient), frame in (
    predictions.groupby(["protocol", "patient"])
):

    patient_records.append({
        "protocol": protocol,
        "patient": patient,
        **evaluate(
            frame["label"].to_numpy(),
            frame["probability"].to_numpy()
        )
    })

patient_metrics = pd.DataFrame(patient_records)

assert len(patient_metrics) == 98

METRICS = [
    "roc_auc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "mcc",
    "brier_score"
]

patient_macro = (
    patient_metrics
    .groupby("protocol")[METRICS]
    .mean()
    .reset_index()
)

patient_sd = (
    patient_metrics
    .groupby("protocol")[METRICS]
    .std()
    .reset_index()
)

fold_macro = (
    fold_metrics
    .groupby("protocol")[METRICS]
    .mean()
    .reset_index()
)

pooled_records = []

for protocol, frame in predictions.groupby(
    "protocol"
):

    pooled_records.append({
        "protocol": protocol,
        **evaluate(
            frame["label"].to_numpy(),
            frame["probability"].to_numpy()
        )
    })

pooled = pd.DataFrame(pooled_records)

# --------------------------------------------------
# Paired patient-level protocol differences
# --------------------------------------------------

wide = patient_metrics.pivot(
    index="patient",
    columns="protocol",
    values=METRICS
)

difference_records = []

for metric in METRICS:

    for protocol in patient_macro["protocol"]:

        if protocol == "V0_Random_Stratified":

            continue

        difference = (
            wide[(metric, protocol)]
            - wide[(metric, "V0_Random_Stratified")]
        )

        for patient, value in difference.items():

            difference_records.append({
                "patient": patient,
                "metric": metric,
                "reference": "V0_Random_Stratified",
                "comparison": protocol,
                "difference": value
            })

differences = pd.DataFrame(difference_records)

# --------------------------------------------------
# Save results
# --------------------------------------------------

fold_metrics.to_csv(
    OUT / "fold_metrics.csv",
    index=False
)

patient_metrics.to_csv(
    OUT / "patient_metrics.csv",
    index=False
)

patient_macro.to_csv(
    OUT / "patient_macro_metrics.csv",
    index=False
)

patient_sd.to_csv(
    OUT / "patient_metric_sd.csv",
    index=False
)

fold_macro.to_csv(
    OUT / "fold_macro_metrics.csv",
    index=False
)

pooled.to_csv(
    OUT / "pooled_metrics.csv",
    index=False
)

differences.to_csv(
    OUT / "paired_patient_differences.csv",
    index=False
)

predictions.to_csv(
    OUT / "all_predictions.csv.gz",
    index=False,
    compression="gzip"
)

summary = {
    "patients": 14,
    "unique_windows": len(X),
    "feature_dimensions": X.shape[1],
    "validation_protocols": 7,
    "models_trained": len(fold_metrics),
    "prediction_records": len(predictions),
    "patient_metric_records": len(patient_metrics),
    "random_seed": SEED,
    "classification_threshold": 0.5,
    "input_features": "Raw PSD",
    "normalization_applied": False,
    "hyperparameter_tuning": False,
    "test_threshold_optimization": False,
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "validation_comparison_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== PATIENT MACRO METRICS ==========")

print(patient_macro.to_string(index=False))

print("\n========== POOLED METRICS ==========")

print(pooled.to_string(index=False))

print("\n========== EXPERIMENT SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("E03-A5 VALIDATION COMPARISON COMPLETED")
