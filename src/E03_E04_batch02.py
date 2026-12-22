import os
import sys
import json
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, recall_score, precision_score,
    balanced_accuracy_score, brier_score_loss
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT = Path.home() / "eeg_tic_prediction"
DATA = ROOT / "data/features"
AUDIT = ROOT / "audit/transfer_batch_01"
RESULTS = ROOT / "results"

SEED = 20260810
CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
STAGE = sys.argv[1]

OUT = RESULTS / f"Batch02_{STAGE}"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.json").unlink(missing_ok=True)

START = time.time()

with (RESULTS / "E03_C1_data_integrity/summary.json").open() as f:
    integrity = json.load(f)

assert integrity["status"] == "PASS"
assert integrity["verified_npz_files"] == 98

with np.load(DATA / "combined_PSD.npz",
             allow_pickle=False) as z:
    X = z["features"]
    y = z["class_label"].astype(int).ravel()
    groups = np.char.lower(z["group"].astype(str)).ravel()

patients = np.unique(groups)
positions = np.zeros(len(y), dtype=int)

for patient in patients:
    idx = np.flatnonzero(groups == patient)
    positions[idx] = np.arange(len(idx))

assert X.shape == (142385, 130)
assert len(patients) == 14
assert np.isfinite(X).all()


def metrics(labels, probability):
    labels = np.asarray(labels)
    probability = np.asarray(probability)
    prediction = (probability > 0.5).astype(int)

    return {
        "windows": len(labels),
        "positive": int(labels.sum()),
        "prevalence": float(labels.mean()),
        "roc_auc": (
            roc_auc_score(labels, probability)
            if len(np.unique(labels)) == 2 else np.nan
        ),
        "average_precision": (
            average_precision_score(labels, probability)
            if labels.sum() else np.nan
        ),
        "f1": f1_score(labels, prediction, zero_division=0),
        "recall": recall_score(
            labels, prediction, zero_division=0
        ),
        "precision": precision_score(
            labels, prediction, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            labels, prediction
        ),
        "brier_score": brier_score_loss(labels, probability)
    }


def patient_metrics(frame, keys):
    records = []

    for values, block in frame.groupby(keys + ["patient"]):
        record = dict(zip(keys + ["patient"], values))
        record.update(metrics(
            block["label"], block["probability"]
        ))
        records.append(record)

    return pd.DataFrame(records)


def save_predictions(frame, keys):
    frame.to_csv(
        OUT / "all_predictions.csv.gz",
        index=False, compression="gzip"
    )

    pm = patient_metrics(frame, keys)
    pm.to_csv(OUT / "patient_metrics.csv", index=False)

    macro = pm.groupby(keys)[
        ["roc_auc", "average_precision", "f1",
         "recall", "precision", "balanced_accuracy",
         "brier_score"]
    ].mean().reset_index()

    macro.to_csv(
        OUT / "patient_macro_metrics.csv", index=False
    )

    print(macro.to_string(index=False), flush=True)


def lightgbm(weight=None):
    return LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        random_state=SEED,
        n_jobs=CPU,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        class_weight=weight
    )


def prediction_frame(test, probability, **metadata):
    return pd.DataFrame({
        **metadata,
        "sample_index": test,
        "patient": groups[test],
        "label": y[test],
        "probability": probability
    })


def audit_stage():
    records = []
    temporal = []
    label_cache = {}

    files = sorted(DATA.glob("*.npz"))
    assert len(files) == 98

    for path in files:
        with np.load(path, allow_pickle=False) as z:
            feature_key = next(
                k for k in ("features", "X", "data")
                if k in z.files
            )

            label_key = next(
                k for k in ("class_label", "labels", "label", "y")
                if k in z.files
            )

            features = z[feature_key]
            labels = z[label_key].ravel()

            assert len(features) == len(labels)
            assert np.isfinite(features).all()
            assert np.isin(labels, [0, 1]).all()

            records.append({
                "filename": path.name,
                "windows": len(labels),
                "dimensions": features.shape[1],
                "positive": int(labels.sum()),
                "prevalence": float(labels.mean()),
                "status": "PASS"
            })

            match = re.fullmatch(
                r"patient(\d+)_20_1_(1|20)\.npz",
                path.name
            )

            if match:
                label_cache[match.groups()] = labels.copy()

    for patient in sorted(
        {key[0] for key in label_cache}, key=int
    ):
        if (patient, "1") not in label_cache:
            continue

        if (patient, "20") not in label_cache:
            continue

        a = label_cache[(patient, "1")]
        b = label_cache[(patient, "20")]

        reconstructed = np.lib.stride_tricks.sliding_window_view(
            a, 20
        ).max(axis=1)

        assert len(reconstructed) == len(b)

        temporal.append({
            "patient": patient,
            "windows": len(b),
            "mismatches": int((reconstructed != b).sum())
        })

    pd.DataFrame(records).to_csv(
        OUT / "npz_audit.csv", index=False
    )

    pd.DataFrame(temporal).to_csv(
        OUT / "temporal_label_consistency.csv", index=False
    )

    audit_inventory = []

    for path in sorted(AUDIT.glob("E01_*.csv")):
        df = pd.read_csv(path)

        audit_inventory.append({
            "filename": path.name,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": "|".join(df.columns.astype(str))
        })

    pd.DataFrame(audit_inventory).to_csv(
        OUT / "clinical_channel_audit_inventory.csv",
        index=False
    )

    assert len(temporal) == 23
    assert sum(r["mismatches"] for r in temporal) == 0

    return {
        "npz_files": len(records),
        "temporal_pairs": len(temporal),
        "temporal_mismatches": 0,
        "audit_tables": len(audit_inventory),
        "clinical_timestamp_verified": False,
        "feature_channel_mapping_verified": False
    }


def control_stage():
    frames = []
    audits = []
    rng = np.random.default_rng(SEED)

    blocks = {
        p: np.array_split(
            np.flatnonzero(groups == p), 5
        )
        for p in patients
    }

    for fold in range(5):
        test = np.sort(np.concatenate([
            blocks[p][fold] for p in patients
        ]))

        train = np.setdiff1d(
            np.arange(len(y)), test
        )

        allowed = np.ones(len(y), dtype=bool)

        for patient in patients:
            idx = blocks[patient][fold]

            forbidden = (
                (groups == patient)
                & (positions >= positions[idx[0]] - 60)
                & (positions <= positions[idx[-1]] + 60)
            )

            allowed[forbidden] = False

        purged = train[allowed[train]]

        matched = []

        for patient in patients:
            for label in (0, 1):
                candidates = train[
                    (groups[train] == patient)
                    & (y[train] == label)
                ]

                count = int(np.sum(
                    (groups[purged] == patient)
                    & (y[purged] == label)
                ))

                matched.extend(
                    rng.choice(
                        candidates, count, replace=False
                    ).tolist()
                )

        matched = np.sort(np.asarray(matched, dtype=int))

        assert len(matched) == len(purged)

        for protocol, tr in [
            ("Temporal_Block", train),
            ("Purged_60", purged),
            ("Matched_Size_Class_Patient", matched)
        ]:
            assert not np.intersect1d(tr, test).size

            model = lightgbm()
            model.fit(X[tr], y[tr])

            probability = model.predict_proba(X[test])[:, 1]

            frames.append(prediction_frame(
                test, probability,
                protocol=protocol, fold=fold
            ))

            audits.append({
                "protocol": protocol,
                "fold": fold,
                "train_windows": len(tr),
                "train_positive": int(y[tr].sum()),
                "test_windows": len(test)
            })

            print(protocol, fold, "COMPLETED", flush=True)

    pd.DataFrame(audits).to_csv(
        OUT / "split_audit.csv", index=False
    )

    save_predictions(
        pd.concat(frames, ignore_index=True),
        ["protocol"]
    )

    return {"models": 15, "folds": 5}


def auc_stage():
    source = (
        RESULTS / "E03_B2_normalization_comparison"
        / "all_predictions.csv.gz"
    )

    df = pd.read_csv(source)
    df = df[df["normalization_protocol"] == "N0_Raw"]

    records = []

    for protocol, block in df.groupby("validation_protocol"):
        assert len(block) == len(y)
        assert block["sample_index"].is_unique

        within_sum = 0.0
        within_count = 0
        total_count = int(
            block["label"].sum()
            * (len(block) - block["label"].sum())
        )

        pooled = roc_auc_score(
            block["label"], block["probability"]
        )

        for patient, subset in block.groupby("patient"):
            pos = int(subset["label"].sum())
            neg = len(subset) - pos
            count = pos * neg

            if count:
                auc = roc_auc_score(
                    subset["label"],
                    subset["probability"]
                )

                within_sum += auc * count
                within_count += count

        between_count = total_count - within_count

        records.append({
            "protocol": protocol,
            "pooled_auc": pooled,
            "within_patient_auc": within_sum / within_count,
            "between_patient_auc": (
                pooled * total_count - within_sum
            ) / between_count,
            "within_pair_fraction": within_count / total_count
        })

    pd.DataFrame(records).to_csv(
        OUT / "extended_auc_decomposition.csv",
        index=False
    )

    frames = []

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )

    for fold, (train, test) in enumerate(cv.split(X, y)):
        global_rate = y[train].mean()

        rates = {
            p: y[train[groups[train] == p]].mean()
            for p in patients
        }

        for protocol, probability in [
            ("Global_Prevalence",
             np.full(len(test), global_rate)),
            ("Known_Patient_Prevalence",
             np.array([rates[p] for p in groups[test]]))
        ]:
            frames.append(prediction_frame(
                test, probability,
                protocol=protocol, fold=fold
            ))

    frame = pd.concat(frames, ignore_index=True)

    save_predictions(frame, ["protocol"])

    pooled_records = []

    for protocol, block in frame.groupby("protocol"):
        pooled_records.append({
            "protocol": protocol,
            **metrics(block["label"], block["probability"])
        })

    pd.DataFrame(pooled_records).to_csv(
        OUT / "pooled_prevalence_metrics.csv",
        index=False
    )

    return {
        "auc_protocols": len(records),
        "prevalence_protocols": 2,
        "cross_fold_score_comparability_assumed": False
    }


def pilot_stage():
    frames = []
    audits = []

    for patient in patients:
        train = np.flatnonzero(groups != patient)
        test = np.flatnonzero(groups == patient)

        assert not np.intersect1d(train, test).size

        models = {
            "Logistic": make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000, random_state=SEED
                )
            ),
            "Logistic_Balanced": make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=SEED
                )
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=5,
                n_jobs=CPU,
                random_state=SEED
            ),
            "LightGBM": lightgbm(),
            "LightGBM_Balanced": lightgbm("balanced"),
            "XGBoost": XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                tree_method="hist",
                n_jobs=CPU,
                random_state=SEED
            ),
            "XGBoost_Weighted": XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                tree_method="hist",
                scale_pos_weight=(
                    (y[train] == 0).sum()
                    / (y[train] == 1).sum()
                ),
                n_jobs=CPU,
                random_state=SEED
            )
        }

        for name, model in models.items():
            start = time.time()

            model.fit(X[train], y[train])
            probability = model.predict_proba(X[test])[:, 1]

            frames.append(prediction_frame(
                test, probability, model=name
            ))

            audits.append({
                "patient": patient,
                "model": name,
                "train_windows": len(train),
                "test_windows": len(test),
                "elapsed_seconds": time.time() - start
            })

            pd.DataFrame(audits).to_csv(
                OUT / "training_checkpoint.csv",
                index=False
            )

            print(patient, name, "COMPLETED", flush=True)

    save_predictions(
        pd.concat(frames, ignore_index=True),
        ["model"]
    )

    return {
        "models": 7,
        "patients": len(patients),
        "total_fits": len(audits),
        "validation": "LOSO",
        "test_threshold_optimization": False,
        "hyperparameter_tuning": False,
        "pilot_only": True
    }


functions = {
    "AUDIT": audit_stage,
    "CONTROL": control_stage,
    "AUC": auc_stage,
    "PILOT": pilot_stage
}

summary = functions[STAGE]()
summary.update({
    "stage": STAGE,
    "status": "PASS",
    "elapsed_seconds": round(time.time() - START, 3)
})

temporary = OUT / "summary.json.tmp"
temporary.write_text(json.dumps(summary, indent=2))
temporary.replace(OUT / "summary.json")

print(json.dumps(summary, indent=2), flush=True)
