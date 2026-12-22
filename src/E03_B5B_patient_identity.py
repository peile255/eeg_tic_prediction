from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    top_k_accuracy_score
)

ROOT = Path.home() / "eeg_tic_prediction"
OUT = ROOT / "results/E03_B5B_patient_identity"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 20260810
N_SPLITS = 5
PURGE = 60

print("=" * 75)
print("E03-B5B PATIENT IDENTITY CLASSIFICATION")
print("=" * 75)

# Dataset loading

with np.load(
    ROOT / "data/features/combined_PSD.npz",
    allow_pickle=False
) as data:

    X = data["features"].astype(np.float64)
    groups = np.char.lower(
        data["group"].astype(str).reshape(-1)
    )

assert X.shape == (142385, 130)
assert np.isfinite(X).all()

encoder = LabelEncoder()
y = encoder.fit_transform(groups)

patients = encoder.classes_
n_classes = len(patients)

assert n_classes == 14

all_idx = np.arange(len(X))

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

patient_blocks = {
    p: np.array_split(idx, N_SPLITS)
    for p, idx in patient_indices.items()
}

positions = np.zeros(len(X), dtype=np.int64)

for p, idx in patient_indices.items():
    positions[idx] = np.arange(len(idx))

print("Dataset shape:", X.shape)
print("Patients:", n_classes)
print("Uniform chance baseline:", 1 / n_classes)

# Fixed model configuration

config = {
    "objective": "multiclass",
    "num_class": n_classes,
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
    "n_jobs": 4,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1
}

(OUT / "model_configuration.json").write_text(
    json.dumps(config, indent=2)
)

pd.DataFrame({
    "class_id": np.arange(n_classes),
    "patient": patients
}).to_csv(
    OUT / "patient_class_mapping.csv",
    index=False
)

# Validation protocols

splits = []

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

for fold, (tr, te) in enumerate(
    skf.split(X, y), start=1
):

    splits.append((
        "I0_Random_Stratified",
        fold,
        tr,
        te
    ))

for fold in range(N_SPLITS):

    te = np.sort(np.concatenate([
        patient_blocks[p][fold]
        for p in patients
    ]))

    tr = np.setdiff1d(
        all_idx, te,
        assume_unique=True
    )

    splits.append((
        "I1_Temporal_Block",
        fold + 1,
        tr,
        te
    ))

for fold in range(N_SPLITS):

    te_parts = []
    tr_parts = []

    for p in patients:

        idx = patient_indices[p]
        te_p = patient_blocks[p][fold]

        start = positions[te_p[0]]
        end = positions[te_p[-1]]

        local_pos = np.arange(len(idx))

        keep = (
            (local_pos < start - PURGE)
            | (local_pos > end + PURGE)
        )

        te_parts.append(te_p)
        tr_parts.append(idx[keep])

    tr = np.sort(np.concatenate(tr_parts))
    te = np.sort(np.concatenate(te_parts))

    splits.append((
        "I2_Purged_60",
        fold + 1,
        tr,
        te
    ))

assert len(splits) == 15

# Split integrity and temporal proximity

def nearest_training_distance(tr, te):

    distances = np.full(
        len(te),
        np.inf
    )

    for p in patients:

        tr_p = np.sort(
            positions[tr[groups[tr] == p]]
        )

        mask = groups[te] == p
        te_p = positions[te[mask]]

        assert len(tr_p) > 0

        insertion = np.searchsorted(
            tr_p, te_p
        )

        left = np.clip(
            insertion - 1,
            0,
            len(tr_p) - 1
        )

        right = np.clip(
            insertion,
            0,
            len(tr_p) - 1
        )

        distances[mask] = np.minimum(
            np.abs(te_p - tr_p[left]),
            np.abs(te_p - tr_p[right])
        )

    return distances


split_records = []

for protocol, fold, tr, te in splits:

    overlap = np.intersect1d(tr, te)

    assert len(overlap) == 0
    assert len(np.unique(y[tr])) == n_classes
    assert len(np.unique(y[te])) == n_classes

    distance = nearest_training_distance(
        tr, te
    )

    if protocol == "I2_Purged_60":
        assert distance.min() >= 61

    split_records.append({
        "protocol": protocol,
        "fold": fold,
        "train_windows": len(tr),
        "test_windows": len(te),
        "excluded_windows": (
            len(X) - len(tr) - len(te)
        ),
        "train_patients": len(np.unique(y[tr])),
        "test_patients": len(np.unique(y[te])),
        "sample_overlap": len(overlap),
        "minimum_position_distance": float(
            distance.min()
        ),
        "median_position_distance": float(
            np.median(distance)
        ),
        "fraction_within_19_positions": float(
            np.mean(distance <= 19)
        ),
        "fraction_within_60_positions": float(
            np.mean(distance <= 60)
        )
    })

split_audit = pd.DataFrame(split_records)

split_audit.to_csv(
    OUT / "split_audit.csv",
    index=False
)

print("\nSPLIT VERIFICATION: 15/15 PASS")
print(split_audit.to_string(index=False))

# Verify complete test coverage

protocols = sorted({
    item[0] for item in splits
})

for protocol in protocols:

    covered = np.concatenate([
        te for name, fold, tr, te in splits
        if name == protocol
    ])

    assert len(covered) == len(X)
    assert np.array_equal(
        np.sort(covered), all_idx
    )

# Model evaluation

def evaluate(actual, predicted, probability):

    return {
        "accuracy": accuracy_score(
            actual, predicted
        ),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predicted
        ),
        "macro_f1": f1_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            actual, predicted,
            average="weighted",
            zero_division=0
        ),
        "top3_accuracy": top_k_accuracy_score(
            actual,
            probability,
            k=3,
            labels=np.arange(n_classes)
        ),
        "mcc": matthews_corrcoef(
            actual, predicted
        )
    }


fold_records = []
prediction_parts = []
importance_records = []

for task, (protocol, fold, tr, te) in enumerate(
    splits, start=1
):

    task_start = time.perf_counter()

    print(
        f"\n[{task}/15] "
        f"{protocol} fold={fold}",
        flush=True
    )

    model = LGBMClassifier(**config)

    model.fit(
        X[tr],
        y[tr]
    )

    probability = model.predict_proba(X[te])

    assert np.array_equal(
        model.classes_,
        np.arange(n_classes)
    )

    assert probability.shape == (
        len(te), n_classes
    )

    assert np.isfinite(probability).all()

    assert np.allclose(
        probability.sum(axis=1), 1
    )

    predicted = probability.argmax(axis=1)

    metrics = evaluate(
        y[te],
        predicted,
        probability
    )

    majority_class = np.bincount(
        y[tr], minlength=n_classes
    ).argmax()

    fold_records.append({
        "protocol": protocol,
        "fold": fold,
        "train_windows": len(tr),
        "test_windows": len(te),
        "majority_baseline_accuracy": float(
            np.mean(y[te] == majority_class)
        ),
        **metrics,
        "elapsed_seconds": (
            time.perf_counter() - task_start
        )
    })

    pred_df = pd.DataFrame({
        "protocol": protocol,
        "fold": fold,
        "sample_index": te,
        "patient_position": positions[te],
        "actual_patient": groups[te],
        "predicted_patient": patients[predicted],
        "actual_class": y[te],
        "predicted_class": predicted,
        "correct": (
            y[te] == predicted
        ).astype(int),
        "maximum_probability": probability.max(
            axis=1
        )
    })

    for c in range(n_classes):

        pred_df[f"probability_{patients[c]}"] = (
            probability[:, c]
        )

    prediction_parts.append(pred_df)

    gain = model.booster_.feature_importance(
        importance_type="gain"
    )

    split_count = model.booster_.feature_importance(
        importance_type="split"
    )

    gain_total = gain.sum()

    for j in range(X.shape[1]):

        importance_records.append({
            "protocol": protocol,
            "fold": fold,
            "feature_index": j,
            "gain": float(gain[j]),
            "normalized_gain": float(
                gain[j] / gain_total
                if gain_total > 0 else 0
            ),
            "split_count": int(split_count[j])
        })

    pd.DataFrame(fold_records).to_csv(
        OUT / "fold_metrics_checkpoint.csv",
        index=False
    )

    print(
        f"Accuracy={metrics['accuracy']:.6f} "
        f"BA={metrics['balanced_accuracy']:.6f} "
        f"MacroF1={metrics['macro_f1']:.6f} "
        f"Top3={metrics['top3_accuracy']:.6f}",
        flush=True
    )

    del model, probability, pred_df

# Save complete out-of-fold predictions

fold_metrics = pd.DataFrame(fold_records)

assert len(fold_metrics) == 15

fold_metrics.to_csv(
    OUT / "fold_metrics.csv",
    index=False
)

predictions = pd.concat(
    prediction_parts,
    ignore_index=True
)

assert len(predictions) == len(X) * 3

assert not predictions.duplicated(
    ["protocol", "sample_index"]
).any()

predictions.to_csv(
    OUT / "all_predictions.csv.gz",
    index=False,
    compression="gzip"
)

# Pooled and patient-level metrics

pooled_records = []
patient_records = []

probability_columns = [
    f"probability_{p}"
    for p in patients
]

for protocol in protocols:

    part = predictions[
        predictions["protocol"] == protocol
    ].sort_values("sample_index")

    assert np.array_equal(
        part["sample_index"].to_numpy(),
        all_idx
    )

    actual = part["actual_class"].to_numpy()
    predicted = part["predicted_class"].to_numpy()

    probability = part[
        probability_columns
    ].to_numpy()

    pooled_records.append({
        "protocol": protocol,
        "windows": len(part),
        "uniform_chance_accuracy": (
            1 / n_classes
        ),
        **evaluate(
            actual,
            predicted,
            probability
        )
    })

    cm = confusion_matrix(
        actual,
        predicted,
        labels=np.arange(n_classes)
    )

    cm_df = pd.DataFrame(
        cm,
        index=patients,
        columns=patients
    )

    cm_df.index.name = "actual_patient"

    cm_df.to_csv(
        OUT / f"{protocol}_confusion_matrix.csv"
    )

    normalized_cm = cm / cm.sum(
        axis=1, keepdims=True
    )

    pd.DataFrame(
        normalized_cm,
        index=patients,
        columns=patients
    ).to_csv(
        OUT
        / f"{protocol}_normalized_confusion_matrix.csv"
    )

    report = classification_report(
        actual,
        predicted,
        labels=np.arange(n_classes),
        target_names=patients,
        output_dict=True,
        zero_division=0
    )

    for p in patients:

        patient_records.append({
            "protocol": protocol,
            "patient": p,
            "precision": report[p]["precision"],
            "recall": report[p]["recall"],
            "f1": report[p]["f1-score"],
            "support": int(report[p]["support"])
        })

pooled = pd.DataFrame(pooled_records)

pooled.to_csv(
    OUT / "pooled_metrics.csv",
    index=False
)

patient_metrics = pd.DataFrame(patient_records)

patient_metrics.to_csv(
    OUT / "patient_identity_metrics.csv",
    index=False
)

# Paired patient-level differences

wide = patient_metrics.pivot(
    index="patient",
    columns="protocol",
    values="recall"
)

paired = pd.DataFrame({
    "patient": wide.index,
    "random_recall": wide[
        "I0_Random_Stratified"
    ].to_numpy(),
    "temporal_recall": wide[
        "I1_Temporal_Block"
    ].to_numpy(),
    "purged_recall": wide[
        "I2_Purged_60"
    ].to_numpy()
})

paired["random_minus_purged"] = (
    paired["random_recall"]
    - paired["purged_recall"]
)

paired["temporal_minus_purged"] = (
    paired["temporal_recall"]
    - paired["purged_recall"]
)

paired.to_csv(
    OUT / "paired_patient_recall.csv",
    index=False
)

# Feature importance

importance = pd.DataFrame(
    importance_records
)

importance.to_csv(
    OUT / "feature_importance_by_fold.csv",
    index=False
)

importance_summary = (
    importance.groupby(
        ["protocol", "feature_index"],
        as_index=False
    )
    .agg(
        mean_normalized_gain=(
            "normalized_gain", "mean"
        ),
        sd_normalized_gain=(
            "normalized_gain", "std"
        ),
        mean_split_count=(
            "split_count", "mean"
        )
    )
    .sort_values(
        ["protocol", "mean_normalized_gain"],
        ascending=[True, False]
    )
)

importance_summary.to_csv(
    OUT / "feature_importance_summary.csv",
    index=False
)

# Fold-level descriptive statistics

metric_columns = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "top3_accuracy",
    "mcc"
]

fold_metrics.groupby(
    "protocol"
)[metric_columns].mean().to_csv(
    OUT / "fold_macro_metrics.csv"
)

fold_metrics.groupby(
    "protocol"
)[metric_columns].std().to_csv(
    OUT / "fold_metric_sd.csv"
)

# Final summary

summary = {
    "patients": n_classes,
    "unique_windows": len(X),
    "features": X.shape[1],
    "validation_protocols": len(protocols),
    "models_trained": len(fold_metrics),
    "prediction_records": len(predictions),
    "patient_metric_records": len(patient_metrics),
    "verified_splits": len(split_audit),
    "purge_positions": PURGE,
    "uniform_chance_accuracy": 1 / n_classes,
    "tic_labels_used_as_features": False,
    "normalization_applied": False,
    "hyperparameter_tuning": False,
    "unseen_patient_evaluation": False,
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
    "status": "PASS"
}

(OUT / "patient_identity_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== POOLED METRICS ==========")
print(pooled.to_string(index=False))

print("\n========== PATIENT IDENTITY METRICS ==========")
print(patient_metrics.to_string(index=False))

print("\n========== PAIRED PATIENT RECALL ==========")
print(paired.to_string(index=False))

print("\n========== TOP IDENTITY FEATURES ==========")

print(
    importance_summary.groupby(
        "protocol"
    ).head(10).to_string(index=False)
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("E03-B5B PATIENT IDENTITY CLASSIFICATION COMPLETED")
