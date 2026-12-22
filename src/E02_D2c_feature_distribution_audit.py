from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

ROOT = Path.home() / "eeg_tic_prediction"
DATA = ROOT / "data/features"
OUT = ROOT / "results/E02_D2_normalization_sensitivity"
D1 = ROOT / "results/E02_D1_heldout_prediction"

start = time.perf_counter()

summary = json.loads(
    (OUT / "normalization_comparison_summary.json").read_text()
)

assert summary["status"] == "PASS"

with np.load(
    DATA / "combined_PSD.npz",
    allow_pickle=False
) as data:
    X = data["features"]
    y = data["class_label"].reshape(-1)
    groups = np.char.lower(
        data["group"].astype(str).reshape(-1)
    )

with np.load(
    DATA / "combined_scale_patient_PSD.npz",
    allow_pickle=False
) as data:
    scaled = data["features"]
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
assert scaled.shape == X.shape
assert np.isfinite(X).all()
assert np.isfinite(scaled).all()
assert y.sum() == 14516

predictions = pd.read_csv(
    OUT / "normalization_predictions.csv.gz"
)

assert len(predictions) == 803910

patients = sorted(
    np.unique(groups),
    key=lambda p: int(p.removeprefix("p"))
)

assert len(patients) == 14

records = []
feature_records = []
calibration_records = []

def standardize(values, calibration):
    mean = calibration.mean(axis=0)
    std = calibration.std(axis=0, ddof=0)
    return (values - mean) / np.where(
        std == 0, 1.0, std
    )

print("=" * 75)
print("E02-D2c FEATURE DISTRIBUTION AUDIT")
print("=" * 75)

for patient in patients:

    train_idx = np.flatnonzero(groups != patient)
    test_idx = np.flatnonzero(groups == patient)
    eval_idx = test_idx[600:]

    train = scaled[train_idx]
    train_raw = X[train_idx]
    test_raw = X[test_idx]
    eval_raw = X[eval_idx]

    train_min = train.min(axis=0)
    train_max = train.max(axis=0)

    q01, q99 = np.quantile(
        train, [0.01, 0.99], axis=0
    )

    train_raw_std = train_raw.std(
        axis=0, ddof=0
    )

    for prefix in [60, 300, 600]:

        calibration_std = test_raw[:prefix].std(
            axis=0, ddof=0
        )

        ratio = np.divide(
            calibration_std,
            train_raw_std,
            out=np.full(130, np.nan),
            where=train_raw_std > 0
        )

        for feature in range(130):

            calibration_records.append({
                "patient": patient,
                "prefix_windows": prefix,
                "feature_index": feature,
                "calibration_std": float(
                    calibration_std[feature]
                ),
                "training_raw_std": float(
                    train_raw_std[feature]
                ),
                "std_ratio": float(ratio[feature]),
                "zero_variance": bool(
                    calibration_std[feature] == 0
                )
            })

    protocols = {
        "N0_Raw": eval_raw,
        "N1_Full_Patient": scaled[eval_idx],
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

    for protocol, values in protocols.items():

        assert np.isfinite(values).all()

        outside = (
            (values < train_min)
            | (values > train_max)
        )

        outside_central = (
            (values < q01)
            | (values > q99)
        )

        abs_values = np.abs(values)

        sub = predictions.loc[
            (predictions["patient"] == patient)
            & (
                predictions["normalization_protocol"]
                == protocol
            )
        ].sort_values("sample_index")

        assert np.array_equal(
            sub["sample_index"].to_numpy(),
            eval_idx
        )

        assert np.array_equal(
            sub["label"].to_numpy(),
            y[eval_idx]
        )

        prob = sub["probability"].to_numpy()

        records.append({
            "patient": patient,
            "normalization_protocol": protocol,
            "windows": len(values),
            "features": values.shape[1],
            "outside_training_range_rate": float(
                outside.mean()
            ),
            "outside_training_central_98_rate": float(
                outside_central.mean()
            ),
            "windows_with_outside_features_rate": float(
                outside.any(axis=1).mean()
            ),
            "abs_value_gt_5_rate": float(
                (abs_values > 5).mean()
            ),
            "abs_value_gt_10_rate": float(
                (abs_values > 10).mean()
            ),
            "abs_value_gt_20_rate": float(
                (abs_values > 20).mean()
            ),
            "absolute_maximum": float(
                abs_values.max()
            ),
            "mean_probability": float(prob.mean()),
            "probability_below_1e_6_rate": float(
                (prob < 1e-6).mean()
            ),
            "probability_below_1e_4_rate": float(
                (prob < 1e-4).mean()
            ),
            "probability_below_0_01_rate": float(
                (prob < 0.01).mean()
            ),
            "unique_probabilities": int(
                len(np.unique(prob))
            )
        })

        for feature in range(130):

            feature_records.append({
                "patient": patient,
                "normalization_protocol": protocol,
                "feature_index": feature,
                "training_min": float(
                    train_min[feature]
                ),
                "training_max": float(
                    train_max[feature]
                ),
                "test_min": float(
                    values[:, feature].min()
                ),
                "test_max": float(
                    values[:, feature].max()
                ),
                "outside_training_range_rate": float(
                    outside[:, feature].mean()
                ),
                "outside_central_98_rate": float(
                    outside_central[:, feature].mean()
                )
            })

        print(
            f"{patient:4s} | "
            f"{protocol:22s} | "
            f"Outside range={outside.mean():.6f} | "
            f"Abs>10={(abs_values > 10).mean():.6f} | "
            f"MeanP={prob.mean():.8f}",
            flush=True
        )

audit = pd.DataFrame(records)
features = pd.DataFrame(feature_records)
calibration = pd.DataFrame(calibration_records)

assert len(audit) == 84
assert len(features) == 10920
assert len(calibration) == 5460

audit.to_csv(
    OUT / "feature_distribution_audit.csv",
    index=False
)

features.to_csv(
    OUT / "feature_level_distribution_audit.csv",
    index=False
)

calibration.to_csv(
    OUT / "calibration_variance_audit.csv",
    index=False
)

columns = [
    "outside_training_range_rate",
    "outside_training_central_98_rate",
    "windows_with_outside_features_rate",
    "abs_value_gt_5_rate",
    "abs_value_gt_10_rate",
    "abs_value_gt_20_rate",
    "mean_probability",
    "probability_below_1e_6_rate",
    "probability_below_1e_4_rate",
    "probability_below_0_01_rate"
]

macro = audit.groupby(
    "normalization_protocol"
)[columns].mean()

macro.to_csv(
    OUT / "feature_distribution_macro_summary.csv"
)

print("\n========== FEATURE DISTRIBUTION SUMMARY ==========")
print(macro.round(8).to_string())

calibration_summary = calibration.groupby(
    "prefix_windows"
).agg(
    features=("feature_index", "count"),
    zero_variance=("zero_variance", "sum"),
    median_std_ratio=("std_ratio", "median"),
    minimum_std_ratio=("std_ratio", "min")
)

calibration_summary.to_csv(
    OUT / "calibration_variance_summary.csv"
)

print("\n========== CALIBRATION VARIANCE ==========")
print(calibration_summary.to_string())

# Audit prediction concentration by recording row order.

d1 = pd.read_csv(
    D1 / "best_model_predictions.csv.gz"
).sort_values(["patient", "sample_index"])

assert len(d1) == 142385
assert d1["sample_index"].is_unique

d1["window_position"] = (
    d1.groupby("patient").cumcount()
)

d1["recording_segment"] = np.where(
    d1["window_position"] < 600,
    "First_600_Windows",
    "Remaining_Windows"
)

d1["predicted_positive"] = (
    d1["probability"] > d1["saved_threshold"]
)

d1["true_positive"] = (
    d1["predicted_positive"]
    & (d1["label"] == 1)
)

d1["false_positive"] = (
    d1["predicted_positive"]
    & (d1["label"] == 0)
)

temporal = d1.groupby(
    ["patient", "recording_segment"]
).agg(
    windows=("label", "count"),
    positive_windows=("label", "sum"),
    predicted_positive=("predicted_positive", "sum"),
    true_positive=("true_positive", "sum"),
    false_positive=("false_positive", "sum"),
    mean_probability=("probability", "mean")
).reset_index()

temporal.to_csv(
    OUT / "temporal_prediction_concentration.csv",
    index=False
)

temporal_summary = temporal.groupby(
    "recording_segment"
)[[
    "windows",
    "positive_windows",
    "predicted_positive",
    "true_positive",
    "false_positive"
]].sum()

temporal_summary.to_csv(
    OUT / "temporal_prediction_summary.csv"
)

print("\n========== TEMPORAL PREDICTION CONCENTRATION ==========")
print(temporal_summary.to_string())

result = {
    "patients": len(patients),
    "normalization_protocols": 6,
    "distribution_records": len(audit),
    "feature_level_records": len(features),
    "calibration_records": len(calibration),
    "temporal_records": len(temporal),
    "model_retraining": False,
    "model_inference_repeated": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "feature_distribution_audit_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== AUDIT SUMMARY ==========")
print(json.dumps(result, indent=2))

print("E02-D2c FEATURE DISTRIBUTION AUDIT COMPLETED")
