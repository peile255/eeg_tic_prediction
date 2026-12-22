from pathlib import Path
import gc
import json
import time
import traceback

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

ROOT = Path.home() / "eeg_tic_prediction"
MODEL_ROOT = ROOT / "models" / "legacy"
DATA_ROOT = ROOT / "data" / "features"
OUTPUT = ROOT / "results" / "E02_D1_heldout_prediction"

OUTPUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

EXPECTED_PATIENTS = 14
EXPECTED_WINDOWS = 142385
EXPECTED_POSITIVE = 14516
EXPECTED_FEATURES = 130
EXPECTED_MODELS = 55

print("=" * 70)
print("E02-D1 HELD-OUT PATIENT PREDICTION")
print("=" * 70)

# Verify previous experiment status.

recovery = json.loads(
    (
        ROOT / "results"
        / "E02_C6_oof_recovery"
        / "oof_recovery_summary.json"
    ).read_text()
)

assert recovery["status"] == "PASS"

# Load historical datasets.

with np.load(
    DATA_ROOT / "combined_PSD.npz",
    allow_pickle=False
) as data:

    X_raw = data["features"]
    y_raw = data["class_label"].reshape(-1)
    groups_raw = data["group"].astype(str).reshape(-1)

with np.load(
    DATA_ROOT / "combined_scale_patient_PSD.npz",
    allow_pickle=False
) as data:

    X_scaled = data["features"]
    y = data["class_label"].reshape(-1)
    groups = data["group"].astype(str).reshape(-1)

assert X_raw.shape == (
    EXPECTED_WINDOWS,
    EXPECTED_FEATURES
)

assert X_scaled.shape == X_raw.shape
assert np.array_equal(y_raw, y)
assert np.array_equal(groups_raw, groups)
assert set(np.unique(y)) == {0, 1}
assert int(y.sum()) == EXPECTED_POSITIVE
assert np.isfinite(X_raw).all()
assert np.isfinite(X_scaled).all()

groups = np.char.lower(groups)

patients = sorted(
    np.unique(groups),
    key=lambda p: int(p.removeprefix("p"))
)

assert len(patients) == EXPECTED_PATIENTS

print("Dataset shape:", X_scaled.shape)
print("Patients:", patients)
print("Positive windows:", int(y.sum()))
print("Negative windows:", int((y == 0).sum()))

# Verify historical normalization.

normalization_records = []

for patient in patients:

    mask = groups == patient

    values = X_raw[mask]

    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)

    std[std == 0] = 1

    reconstructed = (values - mean) / std

    expected = X_scaled[mask]

    exact = np.array_equal(
        reconstructed,
        expected
    )

    close = np.allclose(
        reconstructed,
        expected,
        rtol=1e-10,
        atol=1e-10
    )

    normalization_records.append({
        "patient": patient,
        "windows": int(mask.sum()),
        "exact_match": bool(exact),
        "numerical_match": bool(close),
        "max_absolute_difference": float(
            np.max(
                np.abs(reconstructed - expected)
            )
        )
    })

    assert close, patient

pd.DataFrame(normalization_records).to_csv(
    OUTPUT / "dataset_normalization_verification.csv",
    index=False
)

print("Historical normalization verified.")

# Metric calculation.

def evaluate(labels, probability, threshold):

    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)

    threshold = np.broadcast_to(
        np.asarray(threshold, dtype=float),
        probability.shape
    )

    predicted = (
        probability > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted,
        labels=[0, 1]
    ).ravel()

    two_classes = len(np.unique(labels)) == 2

    return {
        "n_samples": len(labels),
        "n_positive": int(labels.sum()),
        "n_negative": int((labels == 0).sum()),
        "positive_rate": float(labels.mean()),
        "roc_auc": (
            roc_auc_score(labels, probability)
            if two_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(
                labels, probability
            )
            if labels.sum() > 0 else np.nan
        ),
        "accuracy": accuracy_score(
            labels, predicted
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                labels, predicted
            )
            if two_classes else np.nan
        ),
        "precision": precision_score(
            labels,
            predicted,
            zero_division=0
        ),
        "recall": (
            recall_score(
                labels,
                predicted,
                zero_division=0
            )
            if tp + fn > 0 else np.nan
        ),
        "specificity": (
            tn / (tn + fp)
            if tn + fp > 0 else np.nan
        ),
        "f1": f1_score(
            labels,
            predicted,
            zero_division=0
        ),
        "mcc": matthews_corrcoef(
            labels, predicted
        ),
        "brier_score": brier_score_loss(
            labels, probability
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


metric_records = []
audit_records = []
fold_records = []
best_predictions = []
all_predictions = []


def save_results():

    pd.DataFrame(metric_records).to_csv(
        OUTPUT / "patient_level_metrics.csv",
        index=False
    )

    pd.DataFrame(audit_records).to_csv(
        OUTPUT / "inference_audit.csv",
        index=False
    )

    pd.DataFrame(fold_records).to_csv(
        OUTPUT / "fold_summary.csv",
        index=False
    )


# Perform frozen-model inference.

for patient in patients:

    fold = f"fold_{patient}"
    fold_path = MODEL_ROOT / fold

    print("\n" + "=" * 70)
    print("Held-out patient:", patient)
    print("=" * 70)

    fold_start = time.perf_counter()

    predictor = None
    X_train = None
    y_train = None
    X_test = None

    fold_record = {
        "fold": fold,
        "patient": patient,
        "status": "FAIL"
    }

    try:

        predictor = TabularPredictor.load(
            str(fold_path),
            require_version_match=True,
            require_py_version_match=True
        )

        registered = predictor.model_names()
        best_model = predictor.model_best

        saved_threshold = float(
            predictor.decision_threshold
        )

        assert best_model in registered
        assert 0 <= saved_threshold <= 1

        X_train, y_train = (
            predictor.load_data_internal(
                data="train"
            )
        )

        assert X_train.index.equals(y_train.index)
        assert X_train.index.is_unique

        train_indices = X_train.index.to_numpy()

        assert np.issubdtype(
            train_indices.dtype,
            np.integer
        )

        test_indices = np.flatnonzero(
            groups == patient
        )

        expected_train = np.flatnonzero(
            groups != patient
        )

        assert np.array_equal(
            np.sort(train_indices),
            expected_train
        )

        assert np.intersect1d(
            train_indices,
            test_indices
        ).size == 0

        assert np.array_equal(
            y_train.to_numpy(),
            y[train_indices]
        )

        assert np.array_equal(
            X_train.to_numpy(),
            X_scaled[train_indices]
        )

        feature_columns = X_train.columns

        assert len(feature_columns) == 130

        X_test = pd.DataFrame(
            X_scaled[test_indices],
            columns=feature_columns,
            index=test_indices
        )

        labels = y[test_indices].astype(int)

        fold_record.update({
            "training_windows": len(X_train),
            "test_windows": len(X_test),
            "test_positive": int(labels.sum()),
            "registered_models": len(registered),
            "best_model": best_model,
            "saved_threshold": saved_threshold,
            "train_test_overlap": 0
        })

        passed = 0

        for model in registered:

            model_start = time.perf_counter()

            audit = {
                "fold": fold,
                "patient": patient,
                "model": model,
                "status": "FAIL"
            }

            try:

                proba = predictor.predict_proba(
                    X_test,
                    model=model
                )

                assert isinstance(
                    proba, pd.DataFrame
                )

                assert proba.index.equals(
                    X_test.index
                )

                assert 1 in proba.columns

                values = proba.to_numpy(
                    dtype=float
                )

                assert values.shape == (
                    len(X_test), 2
                )

                assert np.isfinite(values).all()

                assert (
                    (values >= 0)
                    & (values <= 1)
                ).all()

                assert np.allclose(
                    values.sum(axis=1),
                    1.0,
                    atol=1e-6
                )

                probability = proba[1].to_numpy(
                    dtype=float
                )

                is_best = model == best_model

                prediction_df = pd.DataFrame({
                    "fold": fold,
                    "patient": patient,
                    "model": model,
                    "sample_index": test_indices,
                    "label": labels,
                    "probability": probability,
                    "saved_threshold": saved_threshold,
                    "prediction_default": (
                        probability > 0.5
                    ).astype(int),
                    "prediction_saved": (
                        probability > saved_threshold
                    ).astype(int),
                    "is_best_model": is_best
                })

                all_predictions.append(
                    prediction_df
                )

                if is_best:

                    best_predictions.append(
                        prediction_df.copy()
                    )

                for protocol, threshold in [
                    ("Default_0.5", 0.5),
                    (
                        "Saved_Predictor_Threshold",
                        saved_threshold
                    )
                ]:

                    metrics = evaluate(
                        labels,
                        probability,
                        threshold
                    )

                    metric_records.append({
                        "fold": fold,
                        "patient": patient,
                        "model": model,
                        "is_best_model": is_best,
                        "threshold_protocol": protocol,
                        "threshold": threshold,
                        **metrics
                    })

                    print(
                        f"{model} | {protocol} | "
                        f"AUC={metrics['roc_auc']:.6f} | "
                        f"AP={metrics['average_precision']:.6f} | "
                        f"F1={metrics['f1']:.6f}",
                        flush=True
                    )

                audit["status"] = "PASS"
                audit["test_windows"] = len(X_test)

                passed += 1

            except Exception as exc:

                audit["error"] = str(exc)
                traceback.print_exc()

            audit["elapsed_seconds"] = round(
                time.perf_counter() - model_start,
                3
            )

            audit_records.append(audit)

        fold_record["inference_passed"] = passed

        fold_record["status"] = (
            "PASS"
            if passed == len(registered)
            else "REVIEW"
        )

    except Exception as exc:

        fold_record["error"] = str(exc)
        traceback.print_exc()

    finally:

        fold_record["elapsed_seconds"] = round(
            time.perf_counter() - fold_start,
            3
        )

        fold_records.append(fold_record)

        print(
            json.dumps(
                fold_record,
                indent=2,
                default=str
            )
        )

        save_results()

        del predictor, X_train, y_train, X_test

        gc.collect()


# Verify inference completeness.

fold_df = pd.DataFrame(fold_records)
audit_df = pd.DataFrame(audit_records)

passed_folds = int(
    (fold_df["status"] == "PASS").sum()
)

passed_models = int(
    (audit_df["status"] == "PASS").sum()
) if not audit_df.empty else 0

if (
    passed_folds != EXPECTED_PATIENTS
    or passed_models != EXPECTED_MODELS
    or len(metric_records) != 110
):

    summary = {
        "passed_folds": passed_folds,
        "passed_models": passed_models,
        "metric_records": len(metric_records),
        "status": "REVIEW"
    }

    (OUTPUT / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(json.dumps(summary, indent=2))

    raise SystemExit(1)


# Save prediction-level research assets.

all_df = pd.concat(
    all_predictions,
    ignore_index=True
)

best_df = pd.concat(
    best_predictions,
    ignore_index=True
).sort_values("sample_index")

assert len(best_df) == EXPECTED_WINDOWS

assert best_df["sample_index"].is_unique

assert np.array_equal(
    best_df["sample_index"].to_numpy(),
    np.arange(EXPECTED_WINDOWS)
)

assert np.array_equal(
    best_df["label"].to_numpy(),
    y
)

all_df.to_csv(
    OUTPUT / "all_model_predictions.csv.gz",
    index=False,
    compression="gzip"
)

best_df.to_csv(
    OUTPUT / "best_model_predictions.csv.gz",
    index=False,
    compression="gzip"
)


# Patient-level macro evaluation.

metrics_df = pd.DataFrame(metric_records)

best_metrics = metrics_df.loc[
    metrics_df["is_best_model"]
].copy()

assert len(best_metrics) == 28

best_metrics.to_csv(
    OUTPUT / "best_model_patient_metrics.csv",
    index=False
)

metric_columns = [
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

macro = (
    best_metrics.groupby("threshold_protocol")[
        metric_columns
    ]
    .agg(["mean", "std", "median", "min", "max"])
)

macro.to_csv(
    OUTPUT / "patient_macro_summary.csv"
)


# Pooled evaluation with fold-specific thresholds.

pooled_records = []

for protocol, threshold in [
    ("Default_0.5", 0.5),
    (
        "Saved_Predictor_Threshold",
        best_df["saved_threshold"].to_numpy()
    )
]:

    metrics = evaluate(
        best_df["label"].to_numpy(),
        best_df["probability"].to_numpy(),
        threshold
    )

    pooled_records.append({
        "threshold_protocol": protocol,
        **metrics
    })

pooled = pd.DataFrame(pooled_records)

pooled.to_csv(
    OUTPUT / "pooled_performance.csv",
    index=False
)


# Compare internal OOF and held-out performance.

oof = pd.read_csv(
    ROOT / "results"
    / "E02_C6_oof_recovery"
    / "best_model_oof_metrics.csv"
)

comparison = oof.merge(
    best_metrics,
    on=[
        "fold",
        "model",
        "threshold_protocol"
    ],
    suffixes=("_oof", "_loso"),
    validate="one_to_one"
)

assert len(comparison) == 28

for metric in metric_columns:

    comparison[f"{metric}_gap"] = (
        comparison[f"{metric}_oof"]
        - comparison[f"{metric}_loso"]
    )

comparison.to_csv(
    OUTPUT / "oof_loso_comparison.csv",
    index=False
)

comparison_summary = (
    comparison.groupby("threshold_protocol")[
        [
            f"{metric}_{suffix}"
            for metric in metric_columns
            for suffix in ["oof", "loso", "gap"]
        ]
    ].mean()
)

comparison_summary.to_csv(
    OUTPUT / "oof_loso_comparison_summary.csv"
)


# Final experiment summary.

summary = {
    "expected_patients": EXPECTED_PATIENTS,
    "passed_folds": passed_folds,
    "expected_models": EXPECTED_MODELS,
    "passed_models": passed_models,
    "failed_models": len(audit_df) - passed_models,
    "metric_records": len(metric_records),
    "best_model_records": len(best_metrics),
    "unique_test_windows": len(best_df),
    "positive_windows": int(best_df["label"].sum()),
    "negative_windows": int(
        (best_df["label"] == 0).sum()
    ),
    "all_model_prediction_records": len(all_df),
    "normalization_protocol": (
        "Historical_Full_Patient_Standardization"
    ),
    "model_retraining": False,
    "test_threshold_optimization": False,
    "elapsed_seconds": round(
        time.perf_counter() - start,
        3
    ),
    "status": "PASS"
}

(OUTPUT / "experiment_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== PATIENT-LEVEL RESULTS ==========")

print(
    best_metrics[
        [
            "patient",
            "threshold_protocol",
            "n_samples",
            "n_positive",
            "roc_auc",
            "average_precision",
            "f1",
            "precision",
            "recall",
            "specificity"
        ]
    ].round(6).to_string(index=False)
)

print("\n========== PATIENT MACRO RESULTS ==========")

print(
    best_metrics.groupby("threshold_protocol")[
        metric_columns
    ].mean().round(6).to_string()
)

print("\n========== POOLED RESULTS ==========")

print(
    pooled.round(6).to_string(index=False)
)

print("\n========== OOF VS LOSO ==========")

print(
    comparison_summary[
        [
            "roc_auc_oof",
            "roc_auc_loso",
            "roc_auc_gap",
            "average_precision_oof",
            "average_precision_loso",
            "average_precision_gap",
            "f1_oof",
            "f1_loso",
            "f1_gap"
        ]
    ].round(6).to_string()
)

print("\n========== EXPERIMENT SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("E02-D1 HELD-OUT PATIENT PREDICTION COMPLETED")
