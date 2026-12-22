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
OUT = ROOT / "results/E03_B4_rolling_normalization"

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
    "R0_Rolling_60",
    "R1_Rolling_120",
    "R2_Rolling_300",
    "R3_Rolling_600",
    "R4_Expanding_History",
    "R5_Rolling_600_Clipped",
    "R6_Rolling_600_Purge_60"
]

B3 = ROOT / "results/E03_B3_patient_calibration"

assert json.loads(
    (B3 / "patient_calibration_summary.json").read_text()
)["status"] == "PASS"

CONFIGS = {
    "R0_Rolling_60": (60, 0, False),
    "R1_Rolling_120": (120, 0, False),
    "R2_Rolling_300": (300, 0, False),
    "R3_Rolling_600": (600, 0, False),
    "R4_Expanding_History": (None, 0, False),
    "R5_Rolling_600_Clipped": (600, 0, True),
    "R6_Rolling_600_Purge_60": (600, 60, False)
}

print("=" * 75)
print("E03-B4 ROLLING NORMALIZATION")
print("=" * 75)

representations = {}
calibration_records = []

for protocol in PROTOCOLS:

    length, purge, clip = CONFIGS[protocol]

    transformed = np.zeros_like(X)

    for patient, idx in patient_indices.items():

        values = X[idx]

        frame = pd.DataFrame(values)

        history = frame.shift(purge + 1)

        if length is None:

            rolling = history.expanding(
                min_periods=60
            )

        else:

            rolling = history.rolling(
                window=length,
                min_periods=length
            )

        mean = rolling.mean().to_numpy()

        std = rolling.std(ddof=0).to_numpy()

        mean_suffix = mean[SUFFIX_START:]
        std_suffix = std[SUFFIX_START:]

        assert np.isfinite(mean_suffix).all()
        assert np.isfinite(std_suffix).all()

        denominator = np.where(
            std_suffix < 1e-12,
            1.0,
            std_suffix
        )

        suffix = (
            values[SUFFIX_START:] - mean_suffix
        ) / denominator

        assert np.isfinite(suffix).all()

        before_clip = suffix.copy()

        if clip:
            suffix = np.clip(suffix, -10, 10)

        transformed[idx[SUFFIX_START:]] = suffix

        calibration_records.append({
            "protocol": protocol,
            "patient": patient,
            "history_windows": (
                length if length is not None else -1
            ),
            "purge_positions": purge,
            "evaluation_windows": len(suffix),
            "zero_variance_features": float(
                (std_suffix < 1e-12).sum(axis=1).mean()
            ),
            "abs_gt_5_fraction": float(
                (np.abs(suffix) > 5).mean()
            ),
            "abs_gt_10_fraction": float(
                (np.abs(suffix) > 10).mean()
            ),
            "preclip_abs_gt_10_fraction": float(
                (np.abs(before_clip) > 10).mean()
            ),
            "maximum_absolute_value": float(
                np.abs(suffix).max()
            ),
            "current_window_in_statistics": False,
            "future_windows_in_statistics": False
        })

    representations[protocol] = transformed

    print(
        "Representation completed:", protocol,
        flush=True
    )

calibration_audit = pd.DataFrame(calibration_records)

calibration_audit.to_csv(
    OUT / "calibration_audit.csv",
    index=False
)

(OUT / "normalization_configuration.json").write_text(
    json.dumps(CONFIGS, indent=2)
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
            f"[{task}/98] "
            f"patient={patient} protocol={protocol}",
            flush=True
        )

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

assert task == 98

# --------------------------------------------------
# Verify coverage
# --------------------------------------------------

patient_metrics = pd.DataFrame(records)
predictions = pd.concat(predictions, ignore_index=True)

assert len(patient_metrics) == 98
assert len(predictions) == 133145 * 7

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


baseline = pd.read_csv(
    B3 / "patient_metrics.csv"
)

assert len(baseline) == 112

combined_metrics = pd.concat(
    [baseline, patient_metrics],
    ignore_index=True
)

assert len(combined_metrics) == 210

wide = combined_metrics.pivot(
    index="patient",
    columns="protocol",
    values=METRICS
)

REFERENCES = [
    "C0_Raw",
    "C2_Training_Robust",
    "C6_Prefix_600"
]

differences = []

for metric in METRICS:

    for reference in REFERENCES:

        for protocol in PROTOCOLS:

            delta = (
                wide[(metric, protocol)]
                - wide[(metric, reference)]
            )

            for patient, value in delta.items():

                differences.append({
                    "patient": patient,
                    "metric": metric,
                    "reference": reference,
                    "comparison": protocol,
                    "difference": value
                })

differences = pd.DataFrame(differences)

assert len(differences) == 3234

combined_metrics.to_csv(
    OUT / "combined_patient_metrics.csv",
    index=False
)

combined_macro = (
    combined_metrics
    .groupby("protocol")[METRICS]
    .mean()
    .reset_index()
)

combined_macro.to_csv(
    OUT / "combined_macro_metrics.csv",
    index=False
)

difference_summary = (
    differences
    .groupby(["metric", "reference", "comparison"])["difference"]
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
    "protocols": 7,
    "reused_baseline_protocols": 8,
    "models_trained": task,
    "common_suffix_start_position": SUFFIX_START,
    "purged_rolling_control_positions": 60,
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
    "current_window_in_statistics": False,
    "future_windows_in_statistics": False,
    "clipping_bounds": [-10, 10],
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
    "status": "PASS"
}

(OUT / "rolling_normalization_summary.json").write_text(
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

print("E03-B4 ROLLING NORMALIZATION COMPLETED")
