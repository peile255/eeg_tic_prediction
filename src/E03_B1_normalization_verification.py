from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler

ROOT = Path.home() / "eeg_tic_prediction"
OUT = ROOT / "results/E03_B1_normalization_verification"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260810
EPS = 1e-12
start = time.perf_counter()

print("=" * 75)
print("E03-B1 NORMALIZATION PROTOCOL VERIFICATION")
print("=" * 75)

previous = json.loads(
    (
        ROOT / "results/E03_A5_validation_comparison"
        / "validation_comparison_summary.json"
    ).read_text()
)

assert previous["status"] == "PASS"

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
    historical = data["features"].astype(np.float64)
    historical_y = data["class_label"].reshape(-1)
    historical_groups = np.char.lower(
        data["group"].astype(str).reshape(-1)
    )

assert X.shape == (142385, 130)
assert historical.shape == X.shape
assert np.array_equal(y, historical_y)
assert np.array_equal(groups, historical_groups)
assert np.isfinite(X).all()
assert np.isfinite(historical).all()
assert int(y.sum()) == 14516

patients = np.unique(groups)
assert len(patients) == 14

indices = np.arange(len(X))

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

print("Dataset shape:", X.shape)
print("Patients:", len(patients))
print("Positive windows:", int(y.sum()))

# --------------------------------------------------
# Normalization utilities
# --------------------------------------------------

def fit_zscore(data):
    mean = data.mean(axis=0)
    std = data.std(axis=0, ddof=0)

    zero_variance = std == 0

    safe_std = np.where(
        zero_variance, 1.0, std
    )

    return mean, safe_std, zero_variance


def transform_zscore(data, mean, std):
    result = (data - mean) / std

    assert np.isfinite(result).all()

    return result


def difference_metrics(a, b):
    diff = a - b

    return {
        "exact_match": bool(np.array_equal(a, b)),
        "allclose": bool(
            np.allclose(a, b, atol=1e-10, rtol=1e-8)
        ),
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs_difference": float(
            np.abs(diff).max()
        )
    }


def distribution_metrics(data):
    return {
        "windows": int(len(data)),
        "features": int(data.shape[1]),
        "mean": float(data.mean()),
        "std": float(data.std()),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
        "abs_gt_5_fraction": float(
            (np.abs(data) > 5).mean()
        ),
        "abs_gt_10_fraction": float(
            (np.abs(data) > 10).mean()
        ),
        "nonfinite_values": int(
            (~np.isfinite(data)).sum()
        )
    }

# --------------------------------------------------
# N1: Full-dataset normalization
# --------------------------------------------------

global_mean, global_std, global_zero = fit_zscore(X)

global_scaled = transform_zscore(
    X, global_mean, global_std
)

assert np.allclose(
    global_scaled.mean(axis=0), 0,
    atol=1e-8
)

print("\nN1 FULL-DATASET Z-SCORE: PASS")

# --------------------------------------------------
# N2: Historical full-patient normalization
# --------------------------------------------------

patient_scaled = np.empty_like(X)

historical_records = []

for patient, idx in patient_indices.items():

    mean, std, zero = fit_zscore(X[idx])

    scaled = transform_zscore(
        X[idx], mean, std
    )

    patient_scaled[idx] = scaled

    comparison = difference_metrics(
        scaled, historical[idx]
    )

    historical_records.append({
        "patient": patient,
        "windows": len(idx),
        "zero_variance_features": int(zero.sum()),
        **comparison
    })

historical_audit = pd.DataFrame(
    historical_records
)

historical_audit.to_csv(
    OUT / "historical_normalization_replay.csv",
    index=False
)

assert historical_audit["allclose"].all()

print("\nN2 HISTORICAL NORMALIZATION REPLAY")

print(historical_audit.to_string(index=False))

# --------------------------------------------------
# Reconstruct E03-A5 validation protocols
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
        str(fold), train, test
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

    for patient, idx in patient_indices.items():

        test_positions = np.searchsorted(
            idx, blocks[patient][fold]
        )

        positions = np.arange(len(idx))

        left = test_positions.min()
        right = test_positions.max()

        keep = (
            (positions < left - 60)
            | (positions > right + 60)
        )

        train_parts.append(idx[keep])

    train = np.sort(
        np.concatenate(train_parts)
    )

    splits.append((
        "V3_Purged_60",
        str(fold + 1),
        train, test
    ))

for patient in patients:

    train = indices[groups != patient]
    test = indices[groups == patient]

    splits.append((
        "V6_Leave_One_Patient_Out",
        str(patient),
        train, test
    ))

assert len(splits) == 24

# --------------------------------------------------
# Verify reconstructed split membership
# --------------------------------------------------

old_predictions = pd.read_csv(
    ROOT / "results/E03_A5_validation_comparison"
    / "all_predictions.csv.gz",
    dtype={"fold": str}
)

old_audit = pd.read_csv(
    ROOT / "results/E03_A5_validation_comparison"
    / "split_audit.csv",
    dtype={"fold": str}
)

split_records = []

for protocol, fold, train, test in splits:

    old = old_predictions.loc[
        (old_predictions["protocol"] == protocol)
        & (old_predictions["fold"] == fold)
    ]

    old_test = np.sort(
        old["sample_index"].to_numpy()
    )

    test_match = np.array_equal(
        np.sort(test), old_test
    )

    reference = old_audit.loc[
        (old_audit["protocol"] == protocol)
        & (old_audit["fold"] == fold)
    ]

    assert len(reference) == 1

    assert len(train) == int(
        reference.iloc[0]["train_windows"]
    )

    assert len(test) == int(
        reference.iloc[0]["test_windows"]
    )

    assert int(y[train].sum()) == int(
        reference.iloc[0]["train_positive"]
    )

    assert np.intersect1d(train, test).size == 0
    assert test_match

    split_records.append({
        "protocol": protocol,
        "fold": fold,
        "train_windows": len(train),
        "test_windows": len(test),
        "test_membership_exact_match": test_match,
        "train_test_index_overlap": 0
    })

split_audit = pd.DataFrame(split_records)

split_audit.to_csv(
    OUT / "split_reconstruction_audit.csv",
    index=False
)

del old_predictions

print("\nSPLIT RECONSTRUCTION: 24/24 PASS")

# --------------------------------------------------
# N3 and N4: Training-only normalization
# --------------------------------------------------

normalization_records = []
isolation_records = []

for number, (
    protocol, fold, train, test
) in enumerate(splits, start=1):

    print(
        f"[{number}/24] {protocol} fold={fold}",
        flush=True
    )

    X_train = X[train]
    X_test = X[test]

    standard = StandardScaler()
    standard.fit(X_train)

    standard_train = standard.transform(X_train)
    standard_test = standard.transform(X_test)

    robust = RobustScaler(
        quantile_range=(25.0, 75.0)
    )
    robust.fit(X_train)

    robust_train = robust.transform(X_train)
    robust_test = robust.transform(X_test)

    # Verify manual training-only z-score.

    mean, std, zero = fit_zscore(X_train)

    manual_train = transform_zscore(
        X_train, mean, std
    )

    manual_test = transform_zscore(
        X_test, mean, std
    )

    train_match = np.allclose(
        standard_train, manual_train,
        atol=1e-10, rtol=1e-8
    )

    test_match = np.allclose(
        standard_test, manual_test,
        atol=1e-10, rtol=1e-8
    )

    assert train_match and test_match

    # Counterfactual test-data perturbation.
    # Training-only statistics must remain unchanged.

    perturbed = X.copy()

    perturbed[test] = (
        perturbed[test] * 10.0 + 100.0
    )

    standard_check = StandardScaler().fit(
        perturbed[train]
    )

    robust_check = RobustScaler(
        quantile_range=(25.0, 75.0)
    ).fit(perturbed[train])

    standard_isolated = (
        np.array_equal(
            standard.mean_, standard_check.mean_
        )
        and np.array_equal(
            standard.scale_, standard_check.scale_
        )
    )

    robust_isolated = (
        np.array_equal(
            robust.center_, robust_check.center_
        )
        and np.array_equal(
            robust.scale_, robust_check.scale_
        )
    )

    assert standard_isolated
    assert robust_isolated

    perturbed_mean = perturbed.mean(axis=0)

    full_dataset_change = float(
        np.abs(
            perturbed_mean - global_mean
        ).mean()
    )

    assert full_dataset_change > 0

    isolation_records.append({
        "protocol": protocol,
        "fold": fold,
        "standard_scaler_manual_match": bool(
            train_match and test_match
        ),
        "standard_scaler_test_isolated": bool(
            standard_isolated
        ),
        "robust_scaler_test_isolated": bool(
            robust_isolated
        ),
        "full_dataset_mean_change": (
            full_dataset_change
        ),
        "zero_variance_features": int(zero.sum())
    })

    representations = [
        ("N0_Raw", X_train, X_test),
        (
            "N1_Full_Dataset",
            global_scaled[train],
            global_scaled[test]
        ),
        (
            "N2_Full_Patient",
            patient_scaled[train],
            patient_scaled[test]
        ),
        (
            "N3_Training_Only",
            standard_train,
            standard_test
        ),
        (
            "N4_Robust_Training_Only",
            robust_train,
            robust_test
        )
    ]

    for name, train_data, test_data in representations:

        for role, values in [
            ("train", train_data),
            ("test", test_data)
        ]:

            normalization_records.append({
                "validation_protocol": protocol,
                "fold": fold,
                "normalization_protocol": name,
                "role": role,
                **distribution_metrics(values)
            })

    del representations
    del perturbed

normalization_audit = pd.DataFrame(
    normalization_records
)

isolation_audit = pd.DataFrame(
    isolation_records
)

assert len(normalization_audit) == 240
assert len(isolation_audit) == 24
assert normalization_audit[
    "nonfinite_values"
].sum() == 0

normalization_audit.to_csv(
    OUT / "normalization_distribution_audit.csv",
    index=False
)

isolation_audit.to_csv(
    OUT / "training_statistics_isolation.csv",
    index=False
)

# --------------------------------------------------
# N5 and N6: Prefix calibration feasibility
# --------------------------------------------------

calibration_records = []

for patient, idx in patient_indices.items():

    for prefix in [300, 600]:

        # Common evaluation suffix for both protocols.
        # Additional 60-position separation.

        evaluation_start = 660

        calibration = idx[:prefix]
        evaluation = idx[evaluation_start:]

        assert len(evaluation) > 0

        assert np.intersect1d(
            calibration, evaluation
        ).size == 0

        mean, std, zero = fit_zscore(
            X[calibration]
        )

        scaled = transform_zscore(
            X[evaluation], mean, std
        )

        calibration_records.append({
            "patient": patient,
            "prefix_windows": prefix,
            "evaluation_start_position": (
                evaluation_start
            ),
            "calibration_windows": len(calibration),
            "calibration_positive": int(
                y[calibration].sum()
            ),
            "evaluation_windows": len(evaluation),
            "evaluation_positive": int(
                y[evaluation].sum()
            ),
            "minimum_position_distance": (
                evaluation_start - prefix + 1
            ),
            "zero_variance_features": int(zero.sum()),
            "near_zero_variance_features": int(
                (
                    X[calibration].std(axis=0)
                    < EPS
                ).sum()
            ),
            **distribution_metrics(scaled)
        })

calibration_audit = pd.DataFrame(
    calibration_records
)

assert len(calibration_audit) == 28

calibration_audit.to_csv(
    OUT / "prefix_calibration_feasibility.csv",
    index=False
)

# --------------------------------------------------
# Descriptive summary
# --------------------------------------------------

distribution_summary = (
    normalization_audit
    .groupby([
        "validation_protocol",
        "normalization_protocol",
        "role"
    ])[[
        "mean",
        "std",
        "abs_gt_5_fraction",
        "abs_gt_10_fraction"
    ]]
    .mean()
    .reset_index()
)

distribution_summary.to_csv(
    OUT / "normalization_distribution_summary.csv",
    index=False
)

calibration_summary = (
    calibration_audit
    .groupby("prefix_windows")
    .agg(
        patients=("patient", "count"),
        evaluation_windows=(
            "evaluation_windows", "sum"
        ),
        evaluation_positive=(
            "evaluation_positive", "sum"
        ),
        mean_abs_gt_5=(
            "abs_gt_5_fraction", "mean"
        ),
        mean_abs_gt_10=(
            "abs_gt_10_fraction", "mean"
        ),
        zero_variance_features=(
            "zero_variance_features", "sum"
        )
    )
    .reset_index()
)

calibration_summary.to_csv(
    OUT / "prefix_calibration_summary.csv",
    index=False
)

summary = {
    "patients": len(patients),
    "unique_windows": len(X),
    "features": X.shape[1],
    "historical_patient_replays": int(
        historical_audit["allclose"].sum()
    ),
    "historical_exact_replays": int(
        historical_audit["exact_match"].sum()
    ),
    "reconstructed_validation_splits": len(splits),
    "verified_test_memberships": int(
        split_audit[
            "test_membership_exact_match"
        ].sum()
    ),
    "normalization_distribution_records": len(
        normalization_audit
    ),
    "standard_scaler_isolation_pass": int(
        isolation_audit[
            "standard_scaler_test_isolated"
        ].sum()
    ),
    "robust_scaler_isolation_pass": int(
        isolation_audit[
            "robust_scaler_test_isolated"
        ].sum()
    ),
    "prefix_calibration_records": len(
        calibration_audit
    ),
    "common_suffix_start_position": 660,
    "minimum_prefix_purge_positions": 60,
    "nonfinite_values": 0,
    "model_training": False,
    "model_inference": False,
    "rolling_normalization_verified": False,
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "normalization_verification_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nNORMALIZATION DISTRIBUTION SUMMARY")

print(distribution_summary.to_string(index=False))

print("\nPREFIX CALIBRATION SUMMARY")

print(calibration_summary.to_string(index=False))

print("\nEXPERIMENT SUMMARY")

print(json.dumps(summary, indent=2))

print("E03-B1 NORMALIZATION VERIFICATION COMPLETED")
