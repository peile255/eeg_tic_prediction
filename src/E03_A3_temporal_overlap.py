from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

ROOT = Path.home() / "eeg_tic_prediction"

DATA = ROOT / "data/features"

A2 = ROOT / "results/E03_A2_fold_membership"

OUT = ROOT / "results/E03_A3_temporal_overlap"

OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("=" * 75)
print("E03-A3 TEMPORAL OVERLAP QUANTIFICATION")
print("=" * 75)

# --------------------------------------------------
# Verify previous experiment
# --------------------------------------------------

previous = json.loads(
    (A2 / "fold_membership_summary.json").read_text()
)

assert previous["status"] == "PASS"
assert previous["l1_oof_replay_pass"] == 14
assert previous["membership_records"] == 3570342

# --------------------------------------------------
# Load dataset metadata
# --------------------------------------------------

with np.load(
    DATA / "combined_scale_patient_PSD.npz",
    allow_pickle=False
) as data:

    groups = np.char.lower(
        data["group"].astype(str)
    )

    labels = data["class_label"].reshape(-1)

assert len(groups) == 142385
assert len(labels) == 142385
assert int(labels.sum()) == 14516
assert len(np.unique(groups)) == 14

dataset = pd.DataFrame({
    "sample_index": np.arange(len(groups)),
    "patient": groups,
    "label": labels
})

dataset["window_position"] = (
    dataset.groupby("patient", sort=False)
    .cumcount()
)

patient_sizes = (
    dataset.groupby("patient")
    .size()
    .to_dict()
)

positions = dataset["window_position"].to_numpy()

# --------------------------------------------------
# Load reconstructed membership
# --------------------------------------------------

membership = pd.read_csv(
    A2 / "reconstructed_fold_membership.csv.gz",
    dtype={
        "outer_fold": "category",
        "model": "category",
        "patient": "category",
        "sample_index": "int32",
        "label": "int8",
        "validation_fold": "int8"
    }
)

assert len(membership) == 3570342

assert not membership.duplicated([
    "outer_fold",
    "model",
    "sample_index"
]).any()

idx = membership["sample_index"].to_numpy()

assert idx.min() >= 0
assert idx.max() < len(dataset)

assert np.array_equal(
    membership["patient"].astype(str).to_numpy(),
    groups[idx]
)

assert np.array_equal(
    membership["label"].to_numpy(),
    labels[idx]
)

membership["window_position"] = positions[idx]

assert membership["validation_fold"].between(
    1, 8
).all()

print("Membership records:", len(membership))

# --------------------------------------------------
# Audit assumptions
# --------------------------------------------------

WINDOW_LENGTH = 20
STEP_LENGTH = 1
MAX_DISTANCE = 19

RADII = [1, 5, 10, 19]

# These are conditional overlap estimates.
# Historical timestamps are not yet verified.

def nearest_distance(query, reference):

    query = np.asarray(query, dtype=np.int64)
    reference = np.sort(
        np.asarray(reference, dtype=np.int64)
    )

    if len(reference) == 0:

        return np.full(
            len(query),
            np.inf,
            dtype=float
        )

    insertion = np.searchsorted(
        reference,
        query
    )

    left = np.full(len(query), np.inf)
    right = np.full(len(query), np.inf)

    has_left = insertion > 0
    has_right = insertion < len(reference)

    left[has_left] = (
        query[has_left]
        - reference[insertion[has_left] - 1]
    )

    right[has_right] = (
        reference[insertion[has_right]]
        - query[has_right]
    )

    return np.minimum(left, right)


def neighbor_count(query, reference, radius):

    reference = np.sort(reference)

    lower = np.searchsorted(
        reference,
        query - radius,
        side="left"
    )

    upper = np.searchsorted(
        reference,
        query + radius,
        side="right"
    )

    return upper - lower


def summarize(frame):

    n = len(frame)

    result = {
        "validation_windows": n,
        "positive_windows": int(frame["label"].sum()),
        "negative_windows": int(
            n - frame["label"].sum()
        ),
        "mean_nearest_distance": float(
            frame["nearest_training_distance"].mean()
        ),
        "median_nearest_distance": float(
            frame["nearest_training_distance"].median()
        ),
        "max_nearest_distance": float(
            frame["nearest_training_distance"].max()
        ),
        "mean_potential_overlap": float(
            frame["maximum_potential_overlap"].mean()
        ),
        "mean_overlapping_neighbors": float(
            frame["overlapping_training_neighbors"].mean()
        ),
        "same_label_exposure_19": float(
            frame["same_label_exposure_19"].mean()
        )
    }

    for radius in RADII:

        exposed = (
            frame["nearest_training_distance"]
            <= radius
        )

        result[f"exposed_count_{radius}"] = int(
            exposed.sum()
        )

        result[f"exposure_rate_{radius}"] = float(
            exposed.mean()
        )

        for label in [0, 1]:

            mask = frame["label"] == label

            result[
                f"class_{label}_exposure_rate_{radius}"
            ] = (
                float(exposed[mask].mean())
                if mask.any()
                else np.nan
            )

    return result


# --------------------------------------------------
# Compute window-level exposure
# --------------------------------------------------

window_records = []
patient_records = []

grouped = membership.groupby(
    ["outer_fold", "model", "patient"],
    observed=True,
    sort=False
)

for (outer_fold, model, patient), frame in grouped:

    frame = frame.sort_values(
        "window_position"
    ).reset_index(drop=True)

    assert len(frame) == patient_sizes[str(patient)]

    pos = frame["window_position"].to_numpy()
    y = frame["label"].to_numpy()
    assignment = frame["validation_fold"].to_numpy()

    assert np.array_equal(
        pos,
        np.arange(len(frame))
    )

    assert len(np.unique(assignment)) == 8

    for inner_fold in range(1, 9):

        val_mask = assignment == inner_fold
        train_mask = ~val_mask

        val_pos = pos[val_mask]
        train_pos = pos[train_mask]

        val_y = y[val_mask]
        train_y = y[train_mask]

        assert len(val_pos) > 0
        assert len(train_pos) > 0

        assert len(
            np.intersect1d(val_pos, train_pos)
        ) == 0

        distance = nearest_distance(
            val_pos,
            train_pos
        )

        assert np.isfinite(distance).all()
        assert np.all(distance >= 1)

        counts = neighbor_count(
            val_pos,
            train_pos,
            MAX_DISTANCE
        )

        assert counts.min() >= 0
        assert counts.max() <= 38

        potential_overlap = np.maximum(
            0,
            WINDOW_LENGTH - distance * STEP_LENGTH
        ) / WINDOW_LENGTH

        same_label_distance = np.full(
            len(val_pos),
            np.inf
        )

        for label in [0, 1]:

            mask = val_y == label

            same_label_distance[mask] = (
                nearest_distance(
                    val_pos[mask],
                    train_pos[train_y == label]
                )
            )

        result = pd.DataFrame({
            "outer_fold": str(outer_fold),
            "model": str(model),
            "patient": str(patient),
            "inner_fold": inner_fold,
            "sample_index": (
                frame.loc[val_mask, "sample_index"]
                .to_numpy()
            ),
            "window_position": val_pos,
            "label": val_y,
            "nearest_training_distance": (
                distance.astype(np.int16)
            ),
            "maximum_potential_overlap": (
                potential_overlap.astype(np.float32)
            ),
            "overlapping_training_neighbors": (
                counts.astype(np.int8)
            ),
            "same_label_exposure_19": (
                same_label_distance <= MAX_DISTANCE
            )
        })

        window_records.append(result)

        patient_records.append({
            "outer_fold": str(outer_fold),
            "model": str(model),
            "patient": str(patient),
            "inner_fold": inner_fold,
            **summarize(result)
        })

print("Patient-fold audits:", len(patient_records))

# --------------------------------------------------
# Aggregate results
# --------------------------------------------------

windows = pd.concat(
    window_records,
    ignore_index=True
)

del window_records

assert len(windows) == len(membership)

assert not windows.duplicated([
    "outer_fold",
    "model",
    "sample_index"
]).any()

patients = pd.DataFrame(patient_records)

assert len(patients) == 2808

fold_records = []

for keys, frame in windows.groupby(
    ["outer_fold", "model", "inner_fold"],
    sort=False
):

    outer_fold, model, inner_fold = keys

    fold_records.append({
        "outer_fold": outer_fold,
        "model": model,
        "inner_fold": inner_fold,
        **summarize(frame)
    })

folds = pd.DataFrame(fold_records)

assert len(folds) == 216

model_records = []

for keys, frame in windows.groupby(
    ["outer_fold", "model"],
    sort=False
):

    outer_fold, model = keys

    model_records.append({
        "outer_fold": outer_fold,
        "model": model,
        **summarize(frame)
    })

models = pd.DataFrame(model_records)

assert len(models) == 27

layer_records = []

for model, frame in windows.groupby("model"):

    layer_records.append({
        "model": model,
        "membership_replay_verified": (
            model == "LightGBM_BAG_L1"
        ),
        **summarize(frame)
    })

layers = pd.DataFrame(layer_records)

assert len(layers) == 2

assert int(
    layers.loc[
        layers["model"] == "LightGBM_BAG_L1",
        "validation_windows"
    ].iloc[0]
) == 1851005

# --------------------------------------------------
# Distance distribution
# --------------------------------------------------

distance_distribution = (
    windows.groupby([
        "model",
        "label",
        "nearest_training_distance"
    ])
    .size()
    .rename("windows")
    .reset_index()
)

distance_distribution["proportion"] = (
    distance_distribution["windows"]
    / distance_distribution.groupby(
        ["model", "label"]
    )["windows"].transform("sum")
)

neighbor_distribution = (
    windows.groupby([
        "model",
        "label",
        "overlapping_training_neighbors"
    ])
    .size()
    .rename("windows")
    .reset_index()
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

windows.to_csv(
    OUT / "window_level_overlap.csv.gz",
    index=False,
    compression="gzip"
)

patients.to_csv(
    OUT / "patient_fold_overlap.csv",
    index=False
)

folds.to_csv(
    OUT / "inner_fold_overlap.csv",
    index=False
)

models.to_csv(
    OUT / "outer_model_overlap.csv",
    index=False
)

layers.to_csv(
    OUT / "layer_overlap_summary.csv",
    index=False
)

distance_distribution.to_csv(
    OUT / "nearest_distance_distribution.csv",
    index=False
)

neighbor_distribution.to_csv(
    OUT / "overlapping_neighbor_distribution.csv",
    index=False
)

summary = {
    "historical_outer_folds": 14,
    "model_splitters": 27,
    "inner_folds": len(folds),
    "window_membership_records": len(windows),
    "patient_fold_records": len(patients),
    "l1_membership_replay_verified": True,
    "l2_membership_replay_verified": False,
    "assumed_window_length_seconds": WINDOW_LENGTH,
    "assumed_step_seconds": STEP_LENGTH,
    "original_timestamp_mapping_verified": False,
    "overlap_interpretation": (
        "Conditional on chronological row order, "
        "continuous recordings, 20-second windows "
        "and 1-second stride"
    ),
    "window_position_exposure_verified": True,
    "raw_signal_overlap_verified": False,
    "model_retraining": False,
    "model_inference_repeated": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "temporal_overlap_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== LAYER OVERLAP SUMMARY ==========")

print(layers.to_string(index=False))

print("\n========== OUTER MODEL OVERLAP ==========")

columns = [
    "outer_fold",
    "model",
    "validation_windows",
    "exposure_rate_1",
    "exposure_rate_5",
    "exposure_rate_10",
    "exposure_rate_19",
    "mean_potential_overlap",
    "mean_overlapping_neighbors"
]

print(models[columns].to_string(index=False))

print("\n========== DISTANCE DISTRIBUTION ==========")

print(distance_distribution.to_string(index=False))

print("\n========== EXPERIMENT SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("E03-A3 TEMPORAL OVERLAP QUANTIFICATION COMPLETED")
