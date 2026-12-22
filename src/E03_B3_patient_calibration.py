from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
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
B2 = ROOT / "results/E03_B2_normalization_comparison"
OUT = ROOT / "results/E03_B3_patient_calibration"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 20260810
THRESHOLD = 0.5
SUFFIX_START = 660
PREFIXES = [60, 120, 300, 600]

assert json.loads(
    (B2 / "normalization_comparison_summary.json").read_text()
)["status"] == "PASS"

PARAMS = json.loads(
    (B2 / "model_configuration.json").read_text()
)

(OUT / "model_configuration.json").write_text(
    json.dumps(PARAMS, indent=2)
)

with np.load(
    ROOT / "data/features/combined_PSD.npz",
    allow_pickle=False
) as data:
    X = data["features"].astype(np.float64)
    y = data["class_label"].reshape(-1).astype(int)
    groups = np.char.lower(
        data["group"].astype(str).reshape(-1)
    )

assert X.shape == (142385, 130)
assert y.sum() == 14516
assert np.isfinite(X).all()

patients = np.unique(groups)

assert len(patients) == 14

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

suffix_indices = {
    p: idx[SUFFIX_START:]
    for p, idx in patient_indices.items()
}

evaluation_indices = np.sort(
    np.concatenate(list(suffix_indices.values()))
)

assert len(evaluation_indices) == 133145
assert y[evaluation_indices].sum() == 12996

PROTOCOLS = [
    "C0_Raw",
    "C1_Training_Standard",
    "C2_Training_Robust",
    "C3_Prefix_60",
    "C4_Prefix_120",
    "C5_Prefix_300",
    "C6_Prefix_600",
    "C7_Full_Patient"
]

prefix_map = dict(zip(PROTOCOLS[3:7], PREFIXES))

print("=" * 75)
print("E03-B3 PATIENT CALIBRATION SENSITIVITY")
print("=" * 75)

print("Patients:", len(patients))
print("Evaluation windows:", len(evaluation_indices))
print("Positive windows:", y[evaluation_indices].sum())

# --------------------------------------------------
# Prepare patient-specific representations
# --------------------------------------------------

representations = {}
calibration_records = []

for protocol in PROTOCOLS[3:]:

    transformed = np.empty_like(X)

    for patient, idx in patient_indices.items():

        if protocol == "C7_Full_Patient":
            calibration = idx
        else:
            calibration = idx[:prefix_map[protocol]]

            assert np.intersect1d(
                calibration,
                suffix_indices[patient]
            ).size == 0

        scaler = StandardScaler()
        scaler.fit(X[calibration])

        transformed[idx] = scaler.transform(X[idx])

        suffix = transformed[suffix_indices[patient]]

        calibration_records.append({
            "protocol": protocol,
            "patient": patient,
            "calibration_windows": len(calibration),
            "evaluation_windows": len(suffix),
            "zero_variance_features": int(
                (scaler.var_ == 0).sum()
            ),
            "abs_gt_5_fraction": float(
                (np.abs(suffix) > 5).mean()
            ),
            "abs_gt_10_fraction": float(
                (np.abs(suffix) > 10).mean()
            ),
            "maximum_absolute_value": float(
                np.abs(suffix).max()
            ),
            "uses_full_record": (
                protocol == "C7_Full_Patient"
            )
        })

    assert np.isfinite(transformed).all()
    representations[protocol] = transformed

calibration_audit = pd.DataFrame(calibration_records)

calibration_audit.to_csv(
    OUT / "calibration_audit.csv",
    index=False
)

# --------------------------------------------------
# Evaluation function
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
        "brier_score": brier_score_loss(true, prob),
        "mean_probability": float(prob.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

# --------------------------------------------------
# Controlled LOSO retraining
# --------------------------------------------------

records = []
predictions = []
split_records = []
task = 0

columns = [
    f"feature_{j:03d}"
    for j in range(X.shape[1])
]

for patient in patients:

    test = suffix_indices[patient]

    train = evaluation_indices[
        groups[evaluation_indices] != patient
    ]

    assert np.intersect1d(train, test).size == 0
    assert patient not in groups[train]
    assert len(np.unique(groups[train])) == 13

    split_records.append({
        "heldout_patient": patient,
        "training_patients": 13,
        "train_windows": len(train),
        "test_windows": len(test),
        "train_positive": int(y[train].sum()),
        "test_positive": int(y[test].sum()),
        "sample_overlap": 0,
        "patient_overlap": 0
    })

    for protocol in PROTOCOLS:

        task += 1
        task_start = time.perf_counter()

        print(
            f"[{task}/112] "
            f"patient={patient} protocol={protocol}",
            flush=True
        )

        if protocol == "C0_Raw":

            X_train = X[train]
            X_test = X[test]

        elif protocol in [
            "C1_Training_Standard",
            "C2_Training_Robust"
        ]:

            scaler = (
                StandardScaler()
                if protocol == "C1_Training_Standard"
                else RobustScaler()
            )

            scaler.fit(X[train])

            X_train = scaler.transform(X[train])
            X_test = scaler.transform(X[test])

        else:

            transformed = representations[protocol]

            X_train = transformed[train]
            X_test = transformed[test]

        assert np.isfinite(X_train).all()
        assert np.isfinite(X_test).all()

        model = LGBMClassifier(**PARAMS)

        model.fit(
            pd.DataFrame(X_train, columns=columns),
            y[train]
        )

        probability = model.predict_proba(
            pd.DataFrame(X_test, columns=columns)
        )[:, 1]

        assert np.isfinite(probability).all()
        assert ((probability >= 0) &
                (probability <= 1)).all()

        metrics = evaluate(y[test], probability)

        elapsed = time.perf_counter() - task_start

        records.append({
            "patient": patient,
            "protocol": protocol,
            "train_windows": len(train),
            "elapsed_seconds": elapsed,
            **metrics
        })

        predictions.append(pd.DataFrame({
            "patient": patient,
            "protocol": protocol,
            "sample_index": test,
            "label": y[test],
            "probability": probability,
            "prediction": (
                probability > THRESHOLD
            ).astype(int)
        }))

        pd.DataFrame(records).to_csv(
            OUT / "patient_metrics_checkpoint.csv",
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

assert task == 112

# --------------------------------------------------
# Verify coverage
# --------------------------------------------------

patient_metrics = pd.DataFrame(records)
predictions = pd.concat(predictions, ignore_index=True)

assert len(patient_metrics) == 112
assert len(predictions) == 133145 * 8

assert not predictions.duplicated(
    ["protocol", "sample_index"]
).any()

for protocol, frame in predictions.groupby("protocol"):

    assert np.array_equal(
        np.sort(frame["sample_index"]),
        evaluation_indices
    )

    assert frame["label"].sum() == 12996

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

macro = (
    patient_metrics
    .groupby("protocol")[METRICS]
    .mean()
    .reset_index()
)

sd = (
    patient_metrics
    .groupby("protocol")[METRICS]
    .std()
    .reset_index()
)

pooled = pd.DataFrame([
    {
        "protocol": protocol,
        **evaluate(
            frame["label"].to_numpy(),
            frame["probability"].to_numpy()
        )
    }
    for protocol, frame
    in predictions.groupby("protocol")
])

# --------------------------------------------------
# Patient-level paired differences
# --------------------------------------------------

wide = patient_metrics.pivot(
    index="patient",
    columns="protocol",
    values=METRICS
)

differences = []

for metric in METRICS:

    for protocol in PROTOCOLS[1:]:

        delta = (
            wide[(metric, protocol)]
            - wide[(metric, "C0_Raw")]
        )

        for patient, value in delta.items():

            differences.append({
                "patient": patient,
                "metric": metric,
                "reference": "C0_Raw",
                "comparison": protocol,
                "difference": value
            })

differences = pd.DataFrame(differences)

assert len(differences) == 1078

difference_summary = (
    differences
    .groupby(["metric", "comparison"])["difference"]
    .agg(["count", "mean", "std", "median"])
    .reset_index()
)

calibration_summary = (
    calibration_audit
    .groupby("protocol")[[
        "abs_gt_5_fraction",
        "abs_gt_10_fraction",
        "zero_variance_features"
    ]]
    .mean()
    .reset_index()
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

outputs = {
    "split_audit.csv": pd.DataFrame(split_records),
    "patient_metrics.csv": patient_metrics,
    "patient_macro_metrics.csv": macro,
    "patient_metric_sd.csv": sd,
    "pooled_metrics.csv": pooled,
    "paired_patient_differences.csv": differences,
    "paired_difference_summary.csv": difference_summary,
    "calibration_summary.csv": calibration_summary
}

for filename, frame in outputs.items():

    frame.to_csv(OUT / filename, index=False)

predictions.to_csv(
    OUT / "all_predictions.csv.gz",
    index=False,
    compression="gzip"
)

summary = {
    "patients": 14,
    "protocols": 8,
    "models_trained": task,
    "common_suffix_start_position": SUFFIX_START,
    "minimum_prefix_purge_positions": 60,
    "evaluation_windows": len(evaluation_indices),
    "evaluation_positive_windows": int(
        y[evaluation_indices].sum()
    ),
    "excluded_windows": len(X) - len(evaluation_indices),
    "prediction_records": len(predictions),
    "patient_metric_records": len(patient_metrics),
    "paired_difference_records": len(differences),
    "calibration_audit_records": len(calibration_audit),
    "random_seed": SEED,
    "classification_threshold": THRESHOLD,
    "test_labels_used_for_calibration": False,
    "hyperparameter_tuning": False,
    "test_threshold_optimization": False,
    "noncausal_control": "C7_Full_Patient",
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
    "status": "PASS"
}

(OUT / "patient_calibration_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nPATIENT MACRO METRICS")
print(macro.to_string(index=False))

print("\nPOOLED METRICS")
print(pooled.to_string(index=False))

print("\nCALIBRATION SUMMARY")
print(calibration_summary.to_string(index=False))

print("\nEXPERIMENT SUMMARY")
print(json.dumps(summary, indent=2))

print("E03-B3 PATIENT CALIBRATION COMPLETED")
