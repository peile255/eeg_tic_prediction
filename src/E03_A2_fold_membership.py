from pathlib import Path
import json
import time
import gc
import inspect

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

ROOT = Path.home() / "eeg_tic_prediction"

MODELS = ROOT / "models/legacy"

DATA = ROOT / "data/features"

A1 = ROOT / "results/E03_A1_inner_fold_metadata"

OUT = ROOT / "results/E03_A2_fold_membership"

OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("=" * 75)
print("E03-A2 FOLD MEMBERSHIP RECONSTRUCTION")
print("=" * 75)

summary = json.loads(
    (A1 / "inner_fold_metadata_summary.json").read_text()
)

assert summary["status"] == "PASS"
assert summary["cv_splitter_records"] == 27

with np.load(
    DATA / "combined_scale_patient_PSD.npz",
    allow_pickle=False
) as data:

    groups = np.char.lower(
        data["group"].astype(str)
    )

    labels = data["class_label"].reshape(-1)

    features = data["features"]

assert len(groups) == 142385
assert len(labels) == 142385
assert features.shape == (142385, 130)
assert len(np.unique(groups)) == 14

folds = sorted(
    MODELS.glob("fold_p*"),
    key=lambda p: int(p.name.split("p")[-1])
)

assert len(folds) == 14

membership_records = []
configuration_records = []
split_records = []
patient_records = []
replay_records = []
agreement_records = []

for path in folds:

    heldout = path.name.replace("fold_", "")

    print("\n" + "=" * 70)
    print("OUTER FOLD:", path.name)
    print("=" * 70)

    predictor = TabularPredictor.load(
        str(path),
        require_version_match=True,
        require_py_version_match=True
    )

    trainer = predictor._trainer

    X, y = predictor.load_data_internal(
        data="train"
    )

    assert X.index.equals(y.index)
    assert X.index.is_unique

    sample_index = X.index.to_numpy(dtype=np.int64)

    expected = np.flatnonzero(
        groups != heldout
    )

    assert np.array_equal(
        np.sort(sample_index),
        expected
    )

    assert np.array_equal(
        y.to_numpy(),
        labels[sample_index]
    )

    assert np.array_equal(
        X.to_numpy(),
        features[sample_index]
    )

    local_groups = groups[sample_index]
    local_labels = y.to_numpy(dtype=int)

    assert len(np.unique(local_groups)) == 13
    assert heldout not in local_groups

    assignments = {}

    for name in predictor.model_names():

        if name not in [
            "LightGBM_BAG_L1",
            "LightGBM_BAG_L2"
        ]:
            continue

        model = trainer.load_model(name)

        splitters = model._cv_splitters

        assert len(splitters) == 1

        splitter = splitters[0]

        underlying = getattr(
            splitter, "_splitter", None
        )

        configuration_records.append({
            "outer_fold": path.name,
            "model": name,
            "splitter_class": type(splitter).__name__,
            "underlying_class": type(
                underlying
            ).__name__,
            "n_splits": splitter.n_splits,
            "n_repeats": splitter.n_repeats,
            "random_state": splitter.random_state,
            "stratify": splitter.stratify,
            "groups_is_none": splitter.groups is None,
            "split_signature": str(
                inspect.signature(splitter.split)
            )
        })

        assert splitter.n_splits == 8
        assert splitter.n_repeats == 1
        assert splitter.stratify
        assert splitter.groups is None
        assert len(model.models) == 8

        # Reuse the persisted historical splitter.
        splits = list(
            splitter.split(X, y)
        )

        assert len(splits) == 8

        assignment = np.full(
            len(X),
            -1,
            dtype=np.int16
        )

        replay_probability = np.full(
            len(X),
            np.nan,
            dtype=float
        )

        for inner_fold, (train_pos, val_pos) in enumerate(
            splits, start=1
        ):

            train_pos = np.asarray(
                train_pos, dtype=np.int64
            )

            val_pos = np.asarray(
                val_pos, dtype=np.int64
            )

            assert len(np.unique(train_pos)) == len(train_pos)
            assert len(np.unique(val_pos)) == len(val_pos)

            assert train_pos.min() >= 0
            assert val_pos.min() >= 0

            assert train_pos.max() < len(X)
            assert val_pos.max() < len(X)

            assert len(
                np.intersect1d(train_pos, val_pos)
            ) == 0

            assert np.array_equal(
                np.sort(
                    np.concatenate([train_pos, val_pos])
                ),
                np.arange(len(X))
            )

            assert np.all(
                assignment[val_pos] == -1
            )

            assignment[val_pos] = inner_fold

            train_patients = set(
                local_groups[train_pos]
            )

            val_patients = set(
                local_groups[val_pos]
            )

            shared_patients = (
                train_patients & val_patients
            )

            child_ref = model.models[
                inner_fold - 1
            ]

            child_name = (
                child_ref
                if isinstance(child_ref, str)
                else child_ref.name
            )

            split_records.append({
                "outer_fold": path.name,
                "model": name,
                "inner_fold": inner_fold,
                "child_model": child_name,
                "training_windows": len(train_pos),
                "validation_windows": len(val_pos),
                "training_positive": int(
                    local_labels[train_pos].sum()
                ),
                "validation_positive": int(
                    local_labels[val_pos].sum()
                ),
                "training_positive_rate": float(
                    local_labels[train_pos].mean()
                ),
                "validation_positive_rate": float(
                    local_labels[val_pos].mean()
                ),
                "training_patients": len(train_patients),
                "validation_patients": len(val_patients),
                "shared_patients": len(shared_patients),
                "sample_overlap": 0
            })

            for patient in np.unique(local_groups):

                train_mask = (
                    local_groups[train_pos] == patient
                )

                val_mask = (
                    local_groups[val_pos] == patient
                )

                patient_records.append({
                    "outer_fold": path.name,
                    "model": name,
                    "inner_fold": inner_fold,
                    "patient": patient,
                    "training_windows": int(
                        train_mask.sum()
                    ),
                    "validation_windows": int(
                        val_mask.sum()
                    ),
                    "training_positive": int(
                        local_labels[train_pos][train_mask].sum()
                    ),
                    "validation_positive": int(
                        local_labels[val_pos][val_mask].sum()
                    ),
                    "present_in_both": bool(
                        train_mask.any() and val_mask.any()
                    )
                })

            # Replay only L1 child predictions.
            # L2 requires the original stacking inputs.
            if name == "LightGBM_BAG_L1":

                child = model.load_child(child_ref)

                probability = np.asarray(
                    child.predict_proba(
                        X.iloc[val_pos]
                    )
                )

                if probability.ndim == 2:

                    assert probability.shape[1] == 2

                    probability = probability[:, 1]

                probability = probability.reshape(-1)

                assert len(probability) == len(val_pos)

                assert np.isfinite(
                    probability
                ).all()

                assert (
                    (probability >= 0)
                    & (probability <= 1)
                ).all()

                replay_probability[val_pos] = probability

                del child

            print(
                f"{name} | "
                f"Inner fold {inner_fold} | "
                f"Train={len(train_pos)} | "
                f"Validation={len(val_pos)} | "
                f"Shared patients={len(shared_patients)}",
                flush=True
            )

        assert np.all(assignment >= 1)
        assert np.all(assignment <= 8)

        assignments[name] = assignment.copy()

        membership_records.append(
            pd.DataFrame({
                "outer_fold": path.name,
                "model": name,
                "sample_index": sample_index,
                "patient": local_groups,
                "label": local_labels,
                "validation_fold": assignment
            })
        )

        if name == "LightGBM_BAG_L1":

            assert np.isfinite(
                replay_probability
            ).all()

            reference = predictor.predict_proba_oof(
                model=name,
                transformed=False
            )

            assert reference.index.is_unique

            assert set(reference.index) == set(X.index)

            reference = (
                reference.reindex(X.index)[1]
                .to_numpy(dtype=float)
            )

            difference = np.abs(
                replay_probability - reference
            )

            close = np.isclose(
                replay_probability,
                reference,
                atol=1e-7,
                rtol=1e-6
            )

            passed = bool(close.all())

            replay_records.append({
                "outer_fold": path.name,
                "model": name,
                "windows": len(X),
                "exact_match_count": int(
                    (difference == 0).sum()
                ),
                "tolerance_match_count": int(
                    close.sum()
                ),
                "tolerance_match_rate": float(
                    close.mean()
                ),
                "mae": float(
                    difference.mean()
                ),
                "rmse": float(
                    np.sqrt(
                        np.mean(difference ** 2)
                    )
                ),
                "maximum_absolute_error": float(
                    difference.max()
                ),
                "status": (
                    "PASS" if passed else "REVIEW"
                )
            })

            print(
                "L1 OOF REPLAY | "
                f"Match={close.mean():.8%} | "
                f"MAE={difference.mean():.12g} | "
                f"Max error={difference.max():.12g} | "
                f"{'PASS' if passed else 'REVIEW'}"
            )

        del model

    if len(assignments) == 2:

        l1 = assignments["LightGBM_BAG_L1"]
        l2 = assignments["LightGBM_BAG_L2"]

        agreement_records.append({
            "outer_fold": path.name,
            "windows": len(X),
            "same_numbered_fold_count": int(
                (l1 == l2).sum()
            ),
            "same_numbered_fold_rate": float(
                (l1 == l2).mean()
            )
        })

    del predictor, trainer, X, y
    gc.collect()

# --------------------------------------------------
# Export results
# --------------------------------------------------

membership = pd.concat(
    membership_records,
    ignore_index=True
)

configuration = pd.DataFrame(
    configuration_records
)

splits = pd.DataFrame(split_records)

patients = pd.DataFrame(patient_records)

replay = pd.DataFrame(replay_records)

agreement = pd.DataFrame(agreement_records)

assert len(configuration) == 27
assert len(splits) == 216
assert len(patients) == 2808
assert len(replay) == 14
assert len(agreement) == 13

assert not membership.duplicated([
    "outer_fold",
    "model",
    "sample_index"
]).any()

assert len(membership) == (
    configuration.merge(
        membership.groupby([
            "outer_fold", "model"
        ]).size().rename("windows").reset_index(),
        on=["outer_fold", "model"],
        validate="one_to_one"
    )["windows"].sum()
)

membership.to_csv(
    OUT / "reconstructed_fold_membership.csv.gz",
    index=False,
    compression="gzip"
)

configuration.to_csv(
    OUT / "splitter_configuration_audit.csv",
    index=False
)

splits.to_csv(
    OUT / "inner_fold_summary.csv",
    index=False
)

patients.to_csv(
    OUT / "patient_fold_distribution.csv",
    index=False
)

replay.to_csv(
    OUT / "l1_oof_replay_verification.csv",
    index=False
)

agreement.to_csv(
    OUT / "l1_l2_fold_agreement.csv",
    index=False
)

replay_pass = int(
    (replay["status"] == "PASS").sum()
)

result = {
    "historical_outer_folds": 14,
    "reconstructed_splitters": len(configuration),
    "inner_folds": len(splits),
    "membership_records": len(membership),
    "patient_fold_records": len(patients),
    "inner_folds_with_shared_patients": int(
        (splits["shared_patients"] > 0).sum()
    ),
    "inner_folds_sharing_all_13_patients": int(
        (splits["shared_patients"] == 13).sum()
    ),
    "sample_index_overlap": int(
        splits["sample_overlap"].sum()
    ),
    "l1_oof_replay_pass": replay_pass,
    "l1_oof_replay_review": 14 - replay_pass,
    "l2_membership_reconstructed": 13,
    "l2_oof_replay_verified": False,
    "temporal_overlap_verified": False,
    "model_retraining": False,
    "model_inference_repeated": True,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": (
        "PASS" if replay_pass == 14
        else "REVIEW"
    )
}

(OUT / "fold_membership_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== SPLITTER CONFIGURATION ==========")

print(
    configuration.drop(
        columns="split_signature"
    ).to_string(index=False)
)

print("\n========== L1 OOF REPLAY ==========")

print(
    replay.to_string(index=False)
)

print("\n========== L1-L2 FOLD AGREEMENT ==========")

print(
    agreement.to_string(index=False)
)

print("\n========== EXPERIMENT SUMMARY ==========")

print(json.dumps(result, indent=2))

print("E03-A2 FOLD MEMBERSHIP RECONSTRUCTION COMPLETED")
