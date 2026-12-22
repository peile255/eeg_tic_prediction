from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)

ROOT = Path.home() / "eeg_tic_prediction"

DATA = ROOT / "data/features"

A2 = ROOT / "results/E03_A2_fold_membership"

A3 = ROOT / "results/E03_A3_temporal_overlap"

OUT = ROOT / "results/E03_A4_near_duplicate_audit"

OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

SEED = 20260810

rng = np.random.default_rng(SEED)

print("=" * 75)
print("E03-A4 NEAR-DUPLICATE SAMPLE AUDIT")
print("=" * 75)

previous = json.loads(
    (A3 / "temporal_overlap_summary.json").read_text()
)

assert previous["status"] == "PASS"
assert previous["l1_membership_replay_verified"]

# --------------------------------------------------
# Load historical dataset
# --------------------------------------------------

with np.load(
    DATA / "combined_scale_patient_PSD.npz",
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

patients = np.unique(groups)

assert len(patients) == 14

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

position = np.zeros(len(X), dtype=np.int64)

for p, idx in patient_indices.items():

    position[idx] = np.arange(len(idx))

# --------------------------------------------------
# Load verified L1 membership
# --------------------------------------------------

membership = pd.read_csv(
    A2 / "reconstructed_fold_membership.csv.gz"
)

membership = membership.loc[
    membership["model"] == "LightGBM_BAG_L1"
].copy()

assert len(membership) == 1851005

assert not membership.duplicated([
    "outer_fold",
    "sample_index"
]).any()

idx = membership["sample_index"].to_numpy()

assert np.array_equal(
    membership["label"].to_numpy(),
    y[idx]
)

assert np.array_equal(
    membership["patient"].to_numpy(),
    groups[idx]
)

assert membership["validation_fold"].between(
    1, 8
).all()

# --------------------------------------------------
# Exact duplicate feature identifiers
# --------------------------------------------------

_, duplicate_ids, duplicate_counts = np.unique(
    X,
    axis=0,
    return_inverse=True,
    return_counts=True
)

duplicate_ids = duplicate_ids.reshape(-1)

duplicate_summary = {
    "total_windows": len(X),
    "unique_feature_vectors": len(duplicate_counts),
    "duplicate_feature_groups": int(
        (duplicate_counts > 1).sum()
    ),
    "windows_in_duplicate_groups": int(
        duplicate_counts[duplicate_counts > 1].sum()
    ),
    "redundant_feature_vectors": int(
        len(X) - len(duplicate_counts)
    )
}

(OUT / "exact_duplicate_summary.json").write_text(
    json.dumps(duplicate_summary, indent=2)
)

print("\nEXACT DUPLICATE SUMMARY")

print(json.dumps(duplicate_summary, indent=2))

# --------------------------------------------------
# Pairwise feature similarity
# --------------------------------------------------

def pair_metrics(a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff ** 2, axis=1)
    )

    mae = np.mean(
        np.abs(diff),
        axis=1
    )

    denominator = (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
    )

    cosine = np.divide(
        np.sum(a * b, axis=1),
        denominator,
        out=np.full(len(a), np.nan),
        where=denominator > 0
    )

    ac = a - a.mean(axis=1, keepdims=True)

    bc = b - b.mean(axis=1, keepdims=True)

    denominator = (
        np.linalg.norm(ac, axis=1)
        * np.linalg.norm(bc, axis=1)
    )

    pearson = np.divide(
        np.sum(ac * bc, axis=1),
        denominator,
        out=np.full(len(a), np.nan),
        where=denominator > 0
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "cosine_similarity": np.clip(
            cosine, -1, 1
        ),
        "pearson_correlation": np.clip(
            pearson, -1, 1
        ),
        "exact_match": np.all(a == b, axis=1)
    }


def nearest_reference(query, reference):

    reference = np.sort(reference)

    assert len(reference) > 0

    loc = np.searchsorted(reference, query)

    left = reference[
        np.maximum(loc - 1, 0)
    ]

    right = reference[
        np.minimum(loc, len(reference) - 1)
    ]

    choose_left = (
        np.abs(query - left)
        <= np.abs(query - right)
    )

    return np.where(
        choose_left,
        left,
        right
    )


def summarize(frame):

    result = {
        "pairs": len(frame),
        "positive_queries": int(
            frame["label"].sum()
        ),
        "label_agreement": float(
            frame["label_agreement"].mean()
        ),
        "exact_match_rate": float(
            frame["exact_match"].mean()
        )
    }

    for metric in [
        "rmse",
        "mae",
        "cosine_similarity",
        "pearson_correlation"
    ]:

        values = frame[metric]

        result[f"{metric}_mean"] = float(
            values.mean()
        )

        result[f"{metric}_median"] = float(
            values.median()
        )

        result[f"{metric}_q05"] = float(
            values.quantile(0.05)
        )

        result[f"{metric}_q95"] = float(
            values.quantile(0.95)
        )

    return result


# --------------------------------------------------
# Historical split audit
# --------------------------------------------------

pair_records = []
duplicate_records = []
baseline_records = []

for outer_fold, outer in membership.groupby(
    "outer_fold",
    sort=True
):

    heldout = outer_fold.replace("fold_", "")

    expected = np.flatnonzero(
        groups != heldout
    )

    assert np.array_equal(
        np.sort(outer["sample_index"].to_numpy()),
        expected
    )

    outer_baseline = []

    for fold in range(1, 9):

        train = outer.loc[
            outer["validation_fold"] != fold,
            "sample_index"
        ].to_numpy()

        validation = outer.loc[
            outer["validation_fold"] == fold,
            "sample_index"
        ].to_numpy()

        assert len(
            np.intersect1d(train, validation)
        ) == 0

        duplicate_exposure = np.isin(
            duplicate_ids[validation],
            duplicate_ids[train]
        )

        duplicate_records.append({
            "outer_fold": outer_fold,
            "inner_fold": fold,
            "validation_windows": len(validation),
            "exact_duplicate_exposed": int(
                duplicate_exposure.sum()
            ),
            "exact_duplicate_exposure_rate": float(
                duplicate_exposure.mean()
            )
        })

        for patient in np.unique(groups[validation]):

            query = validation[
                groups[validation] == patient
            ]

            reference = train[
                groups[train] == patient
            ]

            cross_reference = train[
                groups[train] != patient
            ]

            assert len(reference) > 0
            assert len(cross_reference) > 0

            local_positions = position[reference]

            nearest_pos = nearest_reference(
                position[query],
                local_positions
            )

            local_reference = (
                patient_indices[patient][nearest_pos]
            )

            assert np.isin(
                local_reference, reference
            ).all()

            # Same-patient distant reference.
            # Require at least 60 window positions.
            distant_reference = rng.choice(
                reference,
                size=len(query),
                replace=True
            )

            invalid = (
                np.abs(
                    position[query]
                    - position[distant_reference]
                ) < 60
            )

            while invalid.any():

                distant_reference[invalid] = (
                    rng.choice(
                        reference,
                        size=int(invalid.sum()),
                        replace=True
                    )
                )

                invalid = (
                    np.abs(
                        position[query]
                        - position[distant_reference]
                    ) < 60
                )

            cross_sample = rng.choice(
                cross_reference,
                size=len(query),
                replace=True
            )

            comparisons = {
                "Local_Nearest": local_reference,
                "Same_Patient_Distant": distant_reference,
                "Cross_Patient_Random": cross_sample
            }

            for protocol, ref in comparisons.items():

                metrics = pair_metrics(
                    X[query],
                    X[ref]
                )

                result = pd.DataFrame({
                    "outer_fold": outer_fold,
                    "inner_fold": fold,
                    "patient": patient,
                    "protocol": protocol,
                    "sample_index": query,
                    "reference_index": ref,
                    "label": y[query],
                    "reference_label": y[ref],
                    "label_agreement": (
                        y[query] == y[ref]
                    ),
                    **metrics
                })

                pair_records.append(result)

            # Position-nearest label transfer baseline.
            outer_baseline.append(
                pd.DataFrame({
                    "sample_index": query,
                    "label": y[query],
                    "prediction": y[local_reference]
                })
            )

    baseline = pd.concat(
        outer_baseline,
        ignore_index=True
    )

    assert len(baseline) == len(outer)

    assert baseline["sample_index"].is_unique

    true = baseline["label"].to_numpy()

    pred = baseline["prediction"].to_numpy()

    baseline_records.append({
        "outer_fold": outer_fold,
        "windows": len(baseline),
        "roc_auc": roc_auc_score(true, pred),
        "average_precision": average_precision_score(
            true, pred
        ),
        "accuracy": accuracy_score(true, pred),
        "balanced_accuracy": balanced_accuracy_score(
            true, pred
        ),
        "precision": precision_score(
            true, pred, zero_division=0
        ),
        "recall": recall_score(
            true, pred, zero_division=0
        ),
        "f1": f1_score(
            true, pred, zero_division=0
        ),
        "mcc": matthews_corrcoef(true, pred)
    })

    print(
        f"{outer_fold}: "
        f"Position-nearest baseline "
        f"F1={baseline_records[-1]['f1']:.6f}",
        flush=True
    )

# --------------------------------------------------
# Similarity summaries
# --------------------------------------------------

pairs = pd.concat(
    pair_records,
    ignore_index=True
)

del pair_records

assert len(pairs) == 1851005 * 3

assert not pairs.duplicated([
    "outer_fold",
    "protocol",
    "sample_index"
]).any()

protocol_records = []

for protocol, frame in pairs.groupby("protocol"):

    protocol_records.append({
        "protocol": protocol,
        **summarize(frame)
    })

protocol_summary = pd.DataFrame(
    protocol_records
)

class_records = []

for (protocol, label), frame in pairs.groupby([
    "protocol", "label"
]):

    class_records.append({
        "protocol": protocol,
        "label": int(label),
        **summarize(frame)
    })

class_summary = pd.DataFrame(class_records)

patient_records = []

for (protocol, patient), frame in pairs.groupby([
    "protocol", "patient"
]):

    patient_records.append({
        "protocol": protocol,
        "patient": patient,
        **summarize(frame)
    })

patient_summary = pd.DataFrame(patient_records)

assert len(patient_summary) == 42

outer_records = []

for (outer_fold, protocol), frame in pairs.groupby([
    "outer_fold", "protocol"
]):

    outer_records.append({
        "outer_fold": outer_fold,
        "protocol": protocol,
        **summarize(frame)
    })

outer_summary = pd.DataFrame(outer_records)

assert len(outer_summary) == 42

# --------------------------------------------------
# Feature similarity decay by row-position lag
# --------------------------------------------------

decay_records = []

LAGS = [1, 2, 5, 10, 19, 20, 30, 60, 120, 300]

for patient, idx in patient_indices.items():

    for lag in LAGS:

        query = idx[:-lag]

        ref = idx[lag:]

        metrics = pair_metrics(
            X[query],
            X[ref]
        )

        frame = pd.DataFrame({
            "label": y[query],
            "label_agreement": (
                y[query] == y[ref]
            ),
            **metrics
        })

        decay_records.append({
            "patient": patient,
            "window_position_lag": lag,
            **summarize(frame)
        })

decay = pd.DataFrame(decay_records)

assert len(decay) == 140

decay_macro = (
    decay.groupby("window_position_lag")
    .mean(numeric_only=True)
    .reset_index()
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

duplicates = pd.DataFrame(duplicate_records)

baseline = pd.DataFrame(baseline_records)

assert len(duplicates) == 112
assert len(baseline) == 14

baseline_macro = (
    baseline.drop(columns=["outer_fold", "windows"])
    .agg(["mean", "std", "min", "max"])
    .T.reset_index()
    .rename(columns={"index": "metric"})
)

protocol_summary.to_csv(
    OUT / "feature_similarity_summary.csv",
    index=False
)

class_summary.to_csv(
    OUT / "class_similarity_summary.csv",
    index=False
)

patient_summary.to_csv(
    OUT / "patient_similarity_summary.csv",
    index=False
)

outer_summary.to_csv(
    OUT / "outer_fold_similarity_summary.csv",
    index=False
)

duplicates.to_csv(
    OUT / "cross_split_duplicate_exposure.csv",
    index=False
)

baseline.to_csv(
    OUT / "position_nearest_baseline.csv",
    index=False
)

baseline_macro.to_csv(
    OUT / "position_nearest_baseline_macro.csv",
    index=False
)

decay.to_csv(
    OUT / "feature_similarity_decay.csv",
    index=False
)

decay_macro.to_csv(
    OUT / "feature_similarity_decay_macro.csv",
    index=False
)

pairs.to_csv(
    OUT / "feature_similarity_pairs.csv.gz",
    index=False,
    compression="gzip"
)

summary = {
    "patients": 14,
    "unique_dataset_windows": len(X),
    "verified_outer_folds": 14,
    "verified_inner_folds": 112,
    "validation_membership_records": len(membership),
    "feature_comparison_protocols": 3,
    "feature_comparison_pairs": len(pairs),
    "similarity_decay_records": len(decay),
    "random_seed": SEED,
    "minimum_distant_position_gap": 60,
    "exact_duplicate_exposed_records": int(
        duplicates["exact_duplicate_exposed"].sum()
    ),
    "position_nearest_macro_f1": float(
        baseline["f1"].mean()
    ),
    "position_nearest_macro_roc_auc": float(
        baseline["roc_auc"].mean()
    ),
    "original_timestamp_mapping_verified": False,
    "global_feature_nearest_neighbor_search": False,
    "model_retraining": False,
    "model_inference_repeated": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "near_duplicate_audit_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== FEATURE SIMILARITY ==========")

print(protocol_summary.to_string(index=False))

print("\n========== CLASS SIMILARITY ==========")

print(class_summary.to_string(index=False))

print("\n========== POSITION-NEAREST BASELINE ==========")

print(baseline.to_string(index=False))

print("\n========== BASELINE MACRO SUMMARY ==========")

print(baseline_macro.to_string(index=False))

print("\n========== SIMILARITY DECAY ==========")

print(
    decay_macro[[
        "window_position_lag",
        "rmse_mean",
        "cosine_similarity_mean",
        "pearson_correlation_mean",
        "label_agreement"
    ]].to_string(index=False)
)

print("\n========== EXPERIMENT SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("E03-A4 NEAR-DUPLICATE SAMPLE AUDIT COMPLETED")
