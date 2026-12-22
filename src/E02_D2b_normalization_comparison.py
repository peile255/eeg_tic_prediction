from pathlib import Path
import gc
import json
import time

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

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
DATA = ROOT / "data/features"
MODELS = ROOT / "models/legacy"
OUTPUT = ROOT / "results/E02_D2_normalization_sensitivity"
PREVIOUS = ROOT / "results/E02_D1_heldout_prediction"

OUTPUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()
COMMON_PREFIX = 600

summary = json.loads(
    (PREVIOUS / "experiment_summary.json").read_text()
)
assert summary["status"] == "PASS"

with np.load(DATA / "combined_PSD.npz", allow_pickle=False) as data:
    X = data["features"]
    y = data["class_label"].reshape(-1)
    groups = data["group"].astype(str).reshape(-1)

with np.load(
    DATA / "combined_scale_patient_PSD.npz",
    allow_pickle=False
) as data:
    historical = data["features"]
    assert np.array_equal(y, data["class_label"].reshape(-1))
    assert np.array_equal(
        groups, data["group"].astype(str).reshape(-1)
    )

assert X.shape == (142385, 130)
assert historical.shape == X.shape
assert len(y) == len(groups) == len(X)
assert y.sum() == 14516
assert set(np.unique(y)) == {0, 1}
assert np.isfinite(X).all()
assert np.isfinite(historical).all()

groups = np.char.lower(groups)

reference = pd.read_csv(
    PREVIOUS / "best_model_predictions.csv.gz"
).set_index("sample_index")

assert reference.index.is_unique
assert len(reference) == len(X)

patients = sorted(
    np.unique(groups),
    key=lambda p: int(p.removeprefix("p"))
)

assert len(patients) == 14


def standardize(values, calibration):
    mean = calibration.mean(axis=0)
    std = calibration.std(axis=0, ddof=0)
    std = np.where(std == 0, 1.0, std)
    result = (values - mean) / std
    assert np.isfinite(result).all()
    return result


def evaluate(labels, prob, threshold):
    pred = (prob > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, pred, labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(labels)) == 2

    return {
        "n_samples": len(labels),
        "n_positive": int(labels.sum()),
        "positive_rate": float(labels.mean()),
        "mean_probability": float(prob.mean()),
        "median_probability": float(np.median(prob)),
        "roc_auc": (
            roc_auc_score(labels, prob)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(labels, prob)
            if labels.sum() > 0 else np.nan
        ),
        "accuracy": accuracy_score(labels, pred),
        "balanced_accuracy": (
            balanced_accuracy_score(labels, pred)
            if both_classes else np.nan
        ),
        "precision": precision_score(
            labels, pred, zero_division=0
        ),
        "recall": (
            recall_score(labels, pred)
            if labels.sum() > 0 else np.nan
        ),
        "specificity": (
            tn / (tn + fp)
            if tn + fp > 0 else np.nan
        ),
        "f1": (
            f1_score(labels, pred, zero_division=0)
            if labels.sum() > 0 else np.nan
        ),
        "mcc": (
            matthews_corrcoef(labels, pred)
            if both_classes else np.nan
        ),
        "brier_score": brier_score_loss(labels, prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


records = []
prediction_records = []
replay_records = []

print("=" * 75)
print("E02-D2b NORMALIZATION PROTOCOL COMPARISON")
print("=" * 75)

for patient in patients:

    fold = f"fold_{patient}"

    train_idx = np.flatnonzero(groups != patient)
    test_idx = np.flatnonzero(groups == patient)

    assert len(test_idx) > COMMON_PREFIX

    eval_idx = test_idx[COMMON_PREFIX:]

    assert np.intersect1d(
        train_idx, eval_idx
    ).size == 0

    train_raw = X[train_idx]
    test_raw = X[test_idx]
    labels = y[eval_idx]

    predictor = TabularPredictor.load(
        str(MODELS / fold),
        require_version_match=True,
        require_py_version_match=True
    )

    model = predictor.model_best
    saved_threshold = float(predictor.decision_threshold)

    X_cache, y_cache = predictor.load_data_internal(
        data="train"
    )

    cache_idx = X_cache.index.to_numpy()

    assert np.array_equal(
        np.sort(cache_idx), train_idx
    )
    assert X_cache.index.equals(y_cache.index)
    assert np.array_equal(
        y_cache.to_numpy().reshape(-1), y[cache_idx]
    )
    assert np.array_equal(
        X_cache.to_numpy(), historical[cache_idx]
    )

    columns = X_cache.columns
    assert len(columns) == 130

    del X_cache, y_cache

    reconstructed = standardize(test_raw, test_raw)

    assert np.allclose(
        reconstructed,
        historical[test_idx],
        rtol=1e-10,
        atol=1e-10
    )

    eval_raw = test_raw[COMMON_PREFIX:]

    protocols = {
        "N0_Raw": eval_raw,
        "N1_Full_Patient": historical[eval_idx],
        "N2_Training_Only": standardize(
            eval_raw, train_raw
        ),
        "N3_Prefix_60": standardize(
            eval_raw, test_raw[:60]
        ),
        "N4_Prefix_300": standardize(
            eval_raw, test_raw[:300]
        ),
        "N5_Prefix_600": standardize(
            eval_raw, test_raw[:600]
        )
    }

    print("\n" + "=" * 75)
    print(
        f"Patient: {patient} | "
        f"Model: {model} | "
        f"Windows: {len(labels)} | "
        f"Positive: {labels.sum()}"
    )
    print("=" * 75)

    for protocol, values in protocols.items():

        frame = pd.DataFrame(
            values,
            columns=columns,
            index=eval_idx
        )

        prob_frame = predictor.predict_proba(
            frame, model=model
        )

        assert prob_frame.index.equals(frame.index)
        assert 1 in prob_frame.columns

        prob = prob_frame[1].to_numpy(dtype=float)

        assert len(prob) == len(labels)
        assert np.isfinite(prob).all()
        assert ((prob >= 0) & (prob <= 1)).all()

        if protocol == "N1_Full_Patient":

            ref = reference.loc[eval_idx]

            assert np.array_equal(
                ref["label"].to_numpy(), labels
            )
            assert (ref["patient"] == patient).all()
            assert (ref["model"] == model).all()

            diff = np.abs(
                prob - ref["probability"].to_numpy()
            )

            replay_pass = np.allclose(
                prob,
                ref["probability"].to_numpy(),
                atol=1e-7,
                rtol=1e-6
            )

            replay_records.append({
                "patient": patient,
                "windows": len(prob),
                "mean_absolute_difference": float(diff.mean()),
                "max_absolute_difference": float(diff.max()),
                "status": "PASS" if replay_pass else "REVIEW"
            })

            print(
                f"Historical replay: "
                f"{replay_records[-1]['status']} | "
                f"Max difference={diff.max():.10f}"
            )

        for threshold_name, threshold in [
            ("Default_0.5", 0.5),
            ("Saved_Predictor_Threshold", saved_threshold)
        ]:

            metrics = evaluate(labels, prob, threshold)

            records.append({
                "fold": fold,
                "patient": patient,
                "model": model,
                "normalization_protocol": protocol,
                "threshold_protocol": threshold_name,
                "threshold": threshold,
                **metrics
            })

        prediction_records.append(
            pd.DataFrame({
                "patient": patient,
                "sample_index": eval_idx,
                "label": labels,
                "normalization_protocol": protocol,
                "probability": prob,
                "saved_threshold": saved_threshold
            })
        )

        result = records[-1]

        print(
            f"{protocol:22s} | "
            f"AUC={result['roc_auc']:.6f} | "
            f"AP={result['average_precision']:.6f} | "
            f"F1={result['f1']:.6f} | "
            f"MeanP={result['mean_probability']:.6f}",
            flush=True
        )

    del predictor, protocols
    del train_raw, test_raw, reconstructed

    gc.collect()

    pd.DataFrame(records).to_csv(
        OUTPUT / "normalization_patient_metrics.csv",
        index=False
    )

metrics = pd.DataFrame(records)
predictions = pd.concat(
    prediction_records, ignore_index=True
)
replay = pd.DataFrame(replay_records)

assert len(metrics) == 168
assert len(predictions) == 803910
assert len(replay) == 14

assert not predictions.duplicated(
    ["normalization_protocol", "sample_index"]
).any()

metrics.to_csv(
    OUTPUT / "normalization_patient_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT / "normalization_predictions.csv.gz",
    index=False,
    compression="gzip"
)

replay.to_csv(
    OUTPUT / "historical_replay_verification.csv",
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
    "brier_score",
    "mean_probability"
]

group_columns = [
    "normalization_protocol",
    "threshold_protocol"
]

macro = metrics.groupby(
    group_columns
)[metric_columns].mean()

macro.to_csv(
    OUTPUT / "normalization_macro_metrics.csv"
)

coverage = metrics.groupby(
    group_columns
)[metric_columns].count()

coverage.to_csv(
    OUTPUT / "normalization_metric_coverage.csv"
)

pooled_records = []

for protocol, sub in predictions.groupby(
    "normalization_protocol"
):

    labels = sub["label"].to_numpy()
    prob = sub["probability"].to_numpy()

    for threshold_name, threshold in [
        ("Default_0.5", 0.5),
        (
            "Saved_Predictor_Threshold",
            sub["saved_threshold"].to_numpy()
        )
    ]:

        pooled_records.append({
            "normalization_protocol": protocol,
            "threshold_protocol": threshold_name,
            **evaluate(labels, prob, threshold)
        })

pooled = pd.DataFrame(pooled_records)

pooled.to_csv(
    OUTPUT / "normalization_pooled_metrics.csv",
    index=False
)

print("\n========== HISTORICAL REPLAY ==========")
print(replay.to_string(index=False))

print("\n========== PATIENT MACRO RESULTS ==========")
print(macro.round(6).to_string())

print("\n========== POOLED RESULTS ==========")
print(pooled.round(6).to_string(index=False))

summary = {
    "patients": len(patients),
    "normalization_protocols": 6,
    "inference_tasks": len(prediction_records),
    "metric_records": len(metrics),
    "prediction_records": len(predictions),
    "common_evaluation_windows": 133985,
    "excluded_prefix_windows": 8400,
    "common_evaluation_positive_windows": int(
        predictions.loc[
            predictions["normalization_protocol"]
            == "N1_Full_Patient",
            "label"
        ].sum()
    ),
    "historical_replay_passed": int(
        (replay["status"] == "PASS").sum()
    ),
    "model_retraining": False,
    "test_threshold_optimization": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": (
        "PASS"
        if (replay["status"] == "PASS").all()
        else "REVIEW"
    )
}

(OUTPUT / "normalization_comparison_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("E02-D2b NORMALIZATION COMPARISON COMPLETED")
