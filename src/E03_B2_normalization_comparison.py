from pathlib import Path
import json
import time
import hashlib

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler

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
A5 = ROOT / "results/E03_A5_validation_comparison"
B1 = ROOT / "results/E03_B1_normalization_verification"
OUT = ROOT / "results/E03_B2_normalization_comparison"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260810
THRESHOLD = 0.5
start = time.perf_counter()

print("=" * 75)
print("E03-B2 CONTROLLED NORMALIZATION COMPARISON")
print("=" * 75)

# --------------------------------------------------
# Verify prerequisite experiments
# --------------------------------------------------

for path in [
    A5 / "validation_comparison_summary.json",
    B1 / "normalization_verification_summary.json"
]:
    assert json.loads(path.read_text())["status"] == "PASS"

MODEL_PARAMS = json.loads(
    (A5 / "model_configuration.json").read_text()
)

(OUT / "model_configuration.json").write_text(
    json.dumps(MODEL_PARAMS, indent=2)
)

print("Model configuration:")
print(json.dumps(MODEL_PARAMS, indent=2))

# --------------------------------------------------
# Load datasets
# --------------------------------------------------

with np.load(
    ROOT / "data/features/combined_PSD.npz",
    allow_pickle=False
) as data:

    X = data["features"].astype(np.float64)
    y = data["class_label"].reshape(-1).astype(int)

    groups = np.char.lower(
        data["group"].astype(str).reshape(-1)
    )

with np.load(
    ROOT / "data/features/combined_scale_patient_PSD.npz",
    allow_pickle=False
) as data:

    X_patient = data["features"].astype(np.float64)

    assert np.array_equal(
        y, data["class_label"].reshape(-1)
    )

    assert np.array_equal(
        groups,
        np.char.lower(
            data["group"].astype(str).reshape(-1)
        )
    )

assert X.shape == (142385, 130)
assert X_patient.shape == X.shape
assert int(y.sum()) == 14516
assert np.isfinite(X).all()
assert np.isfinite(X_patient).all()

patients = np.unique(groups)
indices = np.arange(len(X))

assert len(patients) == 14

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

# --------------------------------------------------
# Reconstruct validation splits
# --------------------------------------------------

splits = []

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

for fold, (train, test) in enumerate(
    cv.split(X, y), start=1
):

    splits.append((
        "V0_Random_Stratified",
        str(fold),
        train,
        test
    ))

blocks = {
    p: np.array_split(idx, 5)
    for p, idx in patient_indices.items()
}

for fold in range(5):

    test = np.sort(
        np.concatenate([
            blocks[p][fold]
            for p in patients
        ])
    )

    train_parts = []

    for p, idx in patient_indices.items():

        pos = np.arange(len(idx))

        test_pos = np.searchsorted(
            idx, blocks[p][fold]
        )

        keep = (
            (pos < test_pos.min() - 60)
            | (pos > test_pos.max() + 60)
        )

        train_parts.append(idx[keep])

    train = np.sort(
        np.concatenate(train_parts)
    )

    splits.append((
        "V3_Purged_60",
        str(fold + 1),
        train,
        test
    ))

for p in patients:

    splits.append((
        "V6_Leave_One_Patient_Out",
        str(p),
        indices[groups != p],
        indices[groups == p]
    ))

assert len(splits) == 24

# --------------------------------------------------
# Verify split membership against E03-A5
# --------------------------------------------------

reference = pd.read_csv(
    A5 / "all_predictions.csv.gz",
    dtype={"fold": str}
)

reference_audit = pd.read_csv(
    A5 / "split_audit.csv",
    dtype={"fold": str}
)

reference = reference[
    reference["protocol"].isin([
        "V0_Random_Stratified",
        "V3_Purged_60",
        "V6_Leave_One_Patient_Out"
    ])
].copy()

reference_map = {}

split_records = []

def index_hash(idx):

    return hashlib.sha256(
        np.sort(idx).astype("<i8").tobytes()
    ).hexdigest()

for protocol, fold, train, test in splits:

    old = reference.loc[
        (reference["protocol"] == protocol)
        & (reference["fold"] == fold)
    ].sort_values("sample_index")

    old_audit = reference_audit.loc[
        (reference_audit["protocol"] == protocol)
        & (reference_audit["fold"] == fold)
    ]

    assert len(old_audit) == 1

    assert np.array_equal(
        np.sort(test),
        old["sample_index"].to_numpy()
    )

    assert np.array_equal(
        y[np.sort(test)],
        old["label"].to_numpy()
    )

    assert len(train) == int(
        old_audit.iloc[0]["train_windows"]
    )

    assert int(y[train].sum()) == int(
        old_audit.iloc[0]["train_positive"]
    )

    assert np.intersect1d(train, test).size == 0

    reference_map[(protocol, fold)] = (
        old.set_index("sample_index")["probability"]
        .reindex(test)
        .to_numpy()
    )

    split_records.append({
        "validation_protocol": protocol,
        "fold": fold,
        "train_windows": len(train),
        "test_windows": len(test),
        "train_index_sha256": index_hash(train),
        "test_index_sha256": index_hash(test),
        "test_membership_match": True
    })

pd.DataFrame(split_records).to_csv(
    OUT / "split_verification.csv",
    index=False
)

del reference

print("SPLIT VERIFICATION: 24/24 PASS")

# --------------------------------------------------
# Normalization protocols
# --------------------------------------------------

NORMALIZATIONS = [
    "N0_Raw",
    "N1_Full_Dataset",
    "N2_Full_Patient",
    "N3_Training_Only",
    "N4_Robust_Training_Only"
]

# Intentional non-inductive comparison protocol.
global_mean = X.mean(axis=0)
global_std = X.std(axis=0, ddof=0)
global_std = np.where(global_std == 0, 1, global_std)

X_global = (X - global_mean) / global_std

def get_representation(name, train, test):

    if name == "N0_Raw":
        return X[train], X[test]

    if name == "N1_Full_Dataset":
        return X_global[train], X_global[test]

    if name == "N2_Full_Patient":
        return X_patient[train], X_patient[test]

    if name == "N3_Training_Only":

        scaler = StandardScaler()
        scaler.fit(X[train])

        return (
            scaler.transform(X[train]),
            scaler.transform(X[test])
        )

    if name == "N4_Robust_Training_Only":

        scaler = RobustScaler(
            quantile_range=(25.0, 75.0)
        )

        scaler.fit(X[train])

        return (
            scaler.transform(X[train]),
            scaler.transform(X[test])
        )

    raise ValueError(name)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(true, prob):

    pred = (prob > THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        true, pred, labels=[0, 1]
    ).ravel()

    both = len(np.unique(true)) == 2

    return {
        "windows": len(true),
        "positive_windows": int(true.sum()),
        "prevalence": float(true.mean()),
        "roc_auc": (
            roc_auc_score(true, prob)
            if both else np.nan
        ),
        "average_precision": (
            average_precision_score(true, prob)
            if both else np.nan
        ),
        "accuracy": accuracy_score(true, pred),
        "balanced_accuracy": (
            balanced_accuracy_score(true, pred)
            if both else np.nan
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
        "mean_probability": float(prob.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

# --------------------------------------------------
# Train and evaluate all 120 models
# --------------------------------------------------

fold_records = []
prediction_records = []
replay_records = []
probability_records = []

task = 0

for protocol, fold, train, test in splits:

    raw_probability = None

    for normalization in NORMALIZATIONS:

        task += 1
        task_start = time.perf_counter()

        print(
            f"\n[{task}/120] "
            f"{protocol} fold={fold} "
            f"{normalization}",
            flush=True
        )

        X_train, X_test = get_representation(
            normalization, train, test
        )

        assert np.isfinite(X_train).all()
        assert np.isfinite(X_test).all()

        columns = [
            f"feature_{j:03d}"
            for j in range(X.shape[1])
        ]

        X_train = pd.DataFrame(
            X_train, columns=columns
        )

        X_test = pd.DataFrame(
            X_test, columns=columns
        )

        model = LGBMClassifier(**MODEL_PARAMS)

        model.fit(X_train, y[train])

        probability = model.predict_proba(
            X_test
        )[:, 1]

        assert len(probability) == len(test)
        assert np.isfinite(probability).all()
        assert (
            (probability >= 0)
            & (probability <= 1)
        ).all()

        metrics = evaluate(
            y[test], probability
        )

        if normalization == "N0_Raw":

            raw_probability = probability.copy()

            old_probability = reference_map[
                (protocol, fold)
            ]

            delta = probability - old_probability

            replay_records.append({
                "validation_protocol": protocol,
                "fold": fold,
                "windows": len(test),
                "probability_mae": float(
                    np.abs(delta).mean()
                ),
                "probability_rmse": float(
                    np.sqrt(np.mean(delta ** 2))
                ),
                "maximum_absolute_difference": float(
                    np.abs(delta).max()
                ),
                "allclose": bool(
                    np.allclose(
                        probability,
                        old_probability,
                        atol=1e-10,
                        rtol=1e-8
                    )
                ),
                "classification_agreement": float(
                    (
                        (probability > THRESHOLD)
                        == (old_probability > THRESHOLD)
                    ).mean()
                )
            })

        assert raw_probability is not None

        delta = probability - raw_probability

        probability_records.append({
            "validation_protocol": protocol,
            "fold": fold,
            "normalization_protocol": normalization,
            "probability_mae_vs_raw": float(
                np.abs(delta).mean()
            ),
            "probability_rmse_vs_raw": float(
                np.sqrt(np.mean(delta ** 2))
            ),
            "maximum_difference_vs_raw": float(
                np.abs(delta).max()
            ),
            "classification_agreement_vs_raw": float(
                (
                    (probability > THRESHOLD)
                    == (raw_probability > THRESHOLD)
                ).mean()
            )
        })

        elapsed = time.perf_counter() - task_start

        fold_records.append({
            "validation_protocol": protocol,
            "fold": fold,
            "normalization_protocol": normalization,
            "train_windows": len(train),
            "elapsed_seconds": elapsed,
            **metrics
        })

        prediction_records.append(
            pd.DataFrame({
                "validation_protocol": protocol,
                "normalization_protocol": normalization,
                "fold": fold,
                "patient": groups[test],
                "sample_index": test,
                "label": y[test],
                "probability": probability,
                "prediction": (
                    probability > THRESHOLD
                ).astype(int)
            })
        )

        pd.DataFrame(fold_records).to_csv(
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

        del model, X_train, X_test

assert task == 120

# --------------------------------------------------
# Verify prediction coverage
# --------------------------------------------------

fold_metrics = pd.DataFrame(fold_records)

predictions = pd.concat(
    prediction_records,
    ignore_index=True
)

KEYS = [
    "validation_protocol",
    "normalization_protocol"
]

assert len(fold_metrics) == 120
assert len(predictions) == len(X) * 15

assert not predictions.duplicated(
    KEYS + ["sample_index"]
).any()

for key, frame in predictions.groupby(KEYS):

    assert len(frame) == len(X)

    assert np.array_equal(
        np.sort(frame["sample_index"]),
        indices
    )

    assert int(frame["label"].sum()) == 14516

# --------------------------------------------------
# Patient-level evaluation
# --------------------------------------------------

patient_records = []

for key, frame in predictions.groupby(
    KEYS + ["patient"]
):

    validation, normalization, patient = key

    patient_records.append({
        "validation_protocol": validation,
        "normalization_protocol": normalization,
        "patient": patient,
        **evaluate(
            frame["label"].to_numpy(),
            frame["probability"].to_numpy()
        )
    })

patient_metrics = pd.DataFrame(
    patient_records
)

assert len(patient_metrics) == 210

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
    "brier_score",
    "mean_probability"
]

patient_macro = (
    patient_metrics
    .groupby(KEYS)[METRICS]
    .mean()
    .reset_index()
)

patient_sd = (
    patient_metrics
    .groupby(KEYS)[METRICS]
    .std()
    .reset_index()
)

fold_macro = (
    fold_metrics
    .groupby(KEYS)[METRICS]
    .mean()
    .reset_index()
)

pooled_records = []

for key, frame in predictions.groupby(KEYS):

    validation, normalization = key

    pooled_records.append({
        "validation_protocol": validation,
        "normalization_protocol": normalization,
        **evaluate(
            frame["label"].to_numpy(),
            frame["probability"].to_numpy()
        )
    })

pooled = pd.DataFrame(pooled_records)

# --------------------------------------------------
# Paired patient-level comparisons
# --------------------------------------------------

difference_records = []

for validation, frame in patient_metrics.groupby(
    "validation_protocol"
):

    wide = frame.pivot(
        index="patient",
        columns="normalization_protocol",
        values=METRICS
    )

    for metric in METRICS:

        for normalization in NORMALIZATIONS[1:]:

            delta = (
                wide[(metric, normalization)]
                - wide[(metric, "N0_Raw")]
            )

            for patient, value in delta.items():

                difference_records.append({
                    "validation_protocol": validation,
                    "patient": patient,
                    "metric": metric,
                    "reference": "N0_Raw",
                    "comparison": normalization,
                    "difference": value
                })

differences = pd.DataFrame(difference_records)

assert len(differences) == 1848

difference_summary = (
    differences
    .groupby([
        "validation_protocol",
        "metric",
        "comparison"
    ])["difference"]
    .agg(["count", "mean", "std", "median"])
    .reset_index()
)

# --------------------------------------------------
# Probability invariance audit
# --------------------------------------------------

replay = pd.DataFrame(replay_records)

probability_audit = pd.DataFrame(
    probability_records
)

assert len(replay) == 24
assert len(probability_audit) == 120

probability_summary = (
    probability_audit
    .groupby(KEYS)[[
        "probability_mae_vs_raw",
        "probability_rmse_vs_raw",
        "maximum_difference_vs_raw",
        "classification_agreement_vs_raw"
    ]]
    .mean()
    .reset_index()
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

outputs = {
    "fold_metrics.csv": fold_metrics,
    "patient_metrics.csv": patient_metrics,
    "patient_macro_metrics.csv": patient_macro,
    "patient_metric_sd.csv": patient_sd,
    "fold_macro_metrics.csv": fold_macro,
    "pooled_metrics.csv": pooled,
    "paired_patient_differences.csv": differences,
    "paired_difference_summary.csv": difference_summary,
    "raw_baseline_replay.csv": replay,
    "probability_invariance_audit.csv": probability_audit,
    "probability_invariance_summary.csv": probability_summary
}

for filename, frame in outputs.items():

    frame.to_csv(
        OUT / filename,
        index=False
    )

predictions.to_csv(
    OUT / "all_predictions.csv.gz",
    index=False,
    compression="gzip"
)

replay_pass = bool(replay["allclose"].all())

summary = {
    "patients": len(patients),
    "unique_windows": len(X),
    "feature_dimensions": X.shape[1],
    "validation_protocols": 3,
    "normalization_protocols": 5,
    "verified_splits": len(splits),
    "models_trained": len(fold_metrics),
    "prediction_records": len(predictions),
    "patient_metric_records": len(patient_metrics),
    "paired_difference_records": len(differences),
    "raw_baseline_replays": len(replay),
    "raw_baseline_replay_pass": int(
        replay["allclose"].sum()
    ),
    "raw_baseline_maximum_difference": float(
        replay["maximum_absolute_difference"].max()
    ),
    "classification_threshold": THRESHOLD,
    "random_seed": SEED,
    "hyperparameter_tuning": False,
    "test_threshold_optimization": False,
    "intentional_test_statistics_controls": [
        "N1_Full_Dataset",
        "N2_Full_Patient"
    ],
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS" if replay_pass else "REVIEW"
}

(OUT / "normalization_comparison_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nRAW BASELINE REPLAY")
print(replay.to_string(index=False))

print("\nPATIENT MACRO METRICS")
print(patient_macro.to_string(index=False))

print("\nPOOLED METRICS")
print(pooled.to_string(index=False))

print("\nPROBABILITY INVARIANCE SUMMARY")
print(probability_summary.to_string(index=False))

print("\nEXPERIMENT SUMMARY")
print(json.dumps(summary, indent=2))

print("E03-B2 NORMALIZATION COMPARISON COMPLETED")

if not replay_pass:
    raise RuntimeError(
        "Raw baseline replay requires investigation."
    )
