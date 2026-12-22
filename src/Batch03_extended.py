import os
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, recall_score, precision_score,
    confusion_matrix, brier_score_loss
)

ROOT = Path.home() / "eeg_tic_prediction"
DATA = ROOT / "data/features"
OUT = ROOT / "results/Batch03"
TASKS = OUT / "tasks"

OUT.mkdir(parents=True, exist_ok=True)
TASKS.mkdir(parents=True, exist_ok=True)

SEED = 20260810
CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

MODE = sys.argv[1]


def load_patient(path):
    with np.load(path, allow_pickle=False) as z:
        xkey = next(
            k for k in ("features", "X", "data")
            if k in z.files
        )
        ykey = next(
            k for k in ("class_label", "labels", "label", "y")
            if k in z.files
        )

        x = z[xkey].astype(np.float32)
        y = z[ykey].astype(int).ravel()

    assert len(x) == len(y)
    assert np.isfinite(x).all()
    assert np.isin(y, [0, 1]).all()

    return x, y


def patient_id(path):
    return int(path.name.split("_")[0][7:])


def load_cohort(target, ids=None, align=False):
    files = sorted(
        DATA.glob(f"patient*_20_1_{target}.npz"),
        key=patient_id
    )

    xs, ys, gs, ps = [], [], [], []

    for path in files:
        pid = patient_id(path)

        if ids is not None and pid not in ids:
            continue

        x, y = load_patient(path)

        if align and target == 1:
            x, y = x[:-19], y[:-19]

        assert x.shape[1] == 130

        xs.append(x)
        ys.append(y)
        gs.append(np.full(len(y), pid))
        ps.append(np.arange(len(y)))

    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(gs),
        np.concatenate(ps)
    )


def make_model(weight=None, leaves=31, trees=300):
    return LGBMClassifier(
        objective="binary",
        n_estimators=trees,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=20,
        random_state=SEED,
        n_jobs=CPU,
        deterministic=True,
        force_col_wise=True,
        class_weight=weight,
        verbosity=-1
    )


def evaluate(y, probability):
    prediction = (probability > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, prediction, labels=[0, 1]
    ).ravel()

    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "roc_auc": (
            roc_auc_score(y, probability)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "average_precision": (
            average_precision_score(y, probability)
            if y.sum() else np.nan
        ),
        "f1": (
            f1_score(y, prediction, zero_division=0)
            if y.sum() else np.nan
        ),
        "recall": (
            recall_score(y, prediction, zero_division=0)
            if y.sum() else np.nan
        ),
        "precision": precision_score(
            y, prediction, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp) if tn + fp else np.nan
        ),
        "brier_score": brier_score_loss(y, probability),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def prepare():
    integrity = json.loads(
        (ROOT / "results/E03_C1_data_integrity/summary.json")
        .read_text()
    )

    assert integrity["status"] == "PASS"

    files20 = sorted(
        DATA.glob("patient*_20_1_20.npz"),
        key=patient_id
    )

    files1 = sorted(
        DATA.glob("patient*_20_1_1.npz"),
        key=patient_id
    )

    assert len(files20) == 52
    assert len(files1) == 23

    ids = [patient_id(p) for p in files20]
    paired = []
    inventory = []

    for path in files20 + files1:
        x, y = load_patient(path)
        pid = patient_id(path)

        inventory.append({
            "filename": path.name,
            "patient": pid,
            "windows": len(y),
            "dimensions": x.shape[1],
            "positive": int(y.sum())
        })

        if path in files1 and x.shape[1] == 130:
            other = DATA / f"patient{pid}_20_1_20.npz"
            x20, y20 = load_patient(other)

            reconstructed = (
                np.lib.stride_tricks.sliding_window_view(y, 20)
                .max(axis=1)
            )

            assert np.array_equal(reconstructed, y20)
            assert len(x) - 19 == len(x20)

            paired.append(pid)

    assert len(paired) == 18

    pd.DataFrame(inventory).to_csv(
        OUT / "cohort_inventory.csv", index=False
    )

    tasks = []

    for pid in ids:
        for protocol in (
            "LOSO_Raw",
            "LOSO_Class_Balanced",
            "LOSO_Patient_Balanced"
        ):
            tasks.append({
                "protocol": protocol,
                "patient": pid,
                "target": 20
            })

    for fold in range(5):
        for config in range(5):
            tasks.append({
                "protocol": f"Grouped_Config_{config}",
                "fold": fold,
                "config": config,
                "target": 20
            })

    for pid in paired:
        for target in (1, 20):
            tasks.append({
                "protocol": f"Paired_Target_{target}",
                "patient": pid,
                "target": target
            })

    assert len(tasks) == 217

    (OUT / "task_manifest.json").write_text(
        json.dumps(tasks, indent=2)
    )

    (OUT / "cohort_config.json").write_text(
        json.dumps({
            "extended_patients": ids,
            "paired_patients": paired,
            "total_tasks": len(tasks)
        }, indent=2)
    )

    print("PREPARATION PASS", flush=True)
    print("Extended patients:", len(ids))
    print("Paired patients:", len(paired))
    print("Total tasks:", len(tasks))


def train_task(task_id):
    tasks = json.loads(
        (OUT / "task_manifest.json").read_text()
    )

    config = json.loads(
        (OUT / "cohort_config.json").read_text()
    )

    task = tasks[task_id]
    protocol = task["protocol"]

    directory = TASKS / f"{task_id:03d}"
    directory.mkdir(exist_ok=True)

    (directory / "summary.json").unlink(missing_ok=True)

    start = time.time()

    paired = protocol.startswith("Paired")

    X, y, groups, positions = load_cohort(
        task["target"],
        ids=config["paired_patients"] if paired else None,
        align=paired
    )

    if protocol.startswith("Grouped"):
        splits = list(
            GroupKFold(n_splits=5).split(X, y, groups)
        )

        train, test = splits[task["fold"]]

    else:
        train = np.flatnonzero(groups != task["patient"])
        test = np.flatnonzero(groups == task["patient"])

    assert not np.intersect1d(train, test).size

    assert not np.intersect1d(
        groups[train], groups[test]
    ).size

    assert len(np.unique(y[train])) == 2

    weights = None

    if protocol == "LOSO_Class_Balanced":
        model = make_model("balanced")

    elif protocol == "LOSO_Patient_Balanced":
        model = make_model()

        unique, counts = np.unique(
            groups[train], return_counts=True
        )

        mapping = {
            p: len(train) / (len(unique) * n)
            for p, n in zip(unique, counts)
        }

        weights = np.array([
            mapping[p] for p in groups[train]
        ])

    elif protocol.startswith("Grouped"):
        settings = [
            (31, 300, None),
            (31, 300, "balanced"),
            (15, 300, None),
            (63, 300, None),
            (31, 150, None)
        ]

        leaves, trees, weight = settings[task["config"]]
        model = make_model(weight, leaves, trees)

    else:
        model = make_model()

    print("TASK:", task_id, task, flush=True)
    print("TRAIN:", len(train), "TEST:", len(test), flush=True)

    model.fit(
        X[train], y[train], sample_weight=weights
    )

    probability = model.predict_proba(X[test])[:, 1]

    assert np.isfinite(probability).all()

    predictions = pd.DataFrame({
        "protocol": protocol,
        "target": task["target"],
        "patient": groups[test],
        "patient_position": positions[test],
        "label": y[test],
        "probability": probability
    })

    predictions.to_csv(
        directory / "predictions.csv.gz",
        index=False,
        compression="gzip"
    )

    records = []

    for patient, block in predictions.groupby("patient"):
        records.append({
            "protocol": protocol,
            "target": task["target"],
            "patient": patient,
            **evaluate(
                block["label"].to_numpy(),
                block["probability"].to_numpy()
            )
        })

    pd.DataFrame(records).to_csv(
        directory / "patient_metrics.csv", index=False
    )

    summary = {
        "status": "PASS",
        "task_id": task_id,
        **task,
        "train_windows": len(train),
        "test_windows": len(test),
        "train_patients": np.unique(groups[train]).tolist(),
        "test_patients": np.unique(groups[test]).tolist(),
        "patient_overlap": 0,
        "elapsed_seconds": round(time.time() - start, 3)
    }

    temporary = directory / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2))
    temporary.replace(directory / "summary.json")

    print(json.dumps(summary, indent=2), flush=True)


def aggregate():
    tasks = json.loads(
        (OUT / "task_manifest.json").read_text()
    )

    config = json.loads(
        (OUT / "cohort_config.json").read_text()
    )

    metrics = []
    summaries = []

    for i in range(len(tasks)):
        directory = TASKS / f"{i:03d}"

        summary = json.loads(
            (directory / "summary.json").read_text()
        )

        assert summary["status"] == "PASS"
        assert summary["patient_overlap"] == 0

        summaries.append(summary)

        metrics.append(pd.read_csv(
            directory / "patient_metrics.csv"
        ))

    frame = pd.concat(metrics, ignore_index=True)

    assert not frame.duplicated(
        ["protocol", "patient"]
    ).any()

    for protocol, block in frame.groupby("protocol"):
        expected = (
            config["paired_patients"]
            if protocol.startswith("Paired")
            else config["extended_patients"]
        )

        assert set(block["patient"]) == set(expected)

    frame.to_csv(
        OUT / "all_patient_metrics.csv", index=False
    )

    columns = [
        "roc_auc", "average_precision", "f1",
        "recall", "precision", "specificity",
        "brier_score"
    ]

    macro = frame.groupby("protocol")[columns].mean()

    macro.to_csv(
        OUT / "patient_macro_metrics.csv"
    )

    rng = np.random.default_rng(SEED)
    intervals = []

    for protocol, block in frame.groupby("protocol"):
        for metric in columns:
            values = block[metric].dropna().to_numpy()

            if not len(values):
                continue

            samples = rng.choice(
                values,
                size=(10000, len(values)),
                replace=True
            ).mean(axis=1)

            intervals.append({
                "protocol": protocol,
                "metric": metric,
                "patients": len(values),
                "mean": values.mean(),
                "ci_lower": np.quantile(samples, 0.025),
                "ci_upper": np.quantile(samples, 0.975)
            })

    pd.DataFrame(intervals).to_csv(
        OUT / "patient_bootstrap_ci.csv", index=False
    )

    comparisons = []

    for alternative in (
        "LOSO_Class_Balanced",
        "LOSO_Patient_Balanced"
    ):
        a = frame[
            frame["protocol"] == "LOSO_Raw"
        ].set_index("patient")

        b = frame[
            frame["protocol"] == alternative
        ].set_index("patient")

        for metric in columns:
            delta = (b[metric] - a[metric]).dropna()

            samples = rng.choice(
                delta.to_numpy(),
                size=(10000, len(delta)),
                replace=True
            ).mean(axis=1)

            comparisons.append({
                "comparison": alternative + "_vs_Raw",
                "metric": metric,
                "patients": len(delta),
                "mean_difference": delta.mean(),
                "ci_lower": np.quantile(samples, 0.025),
                "ci_upper": np.quantile(samples, 0.975)
            })

    pd.DataFrame(comparisons).to_csv(
        OUT / "paired_bootstrap_comparisons.csv",
        index=False
    )

    (OUT / "task_summaries.json").write_text(
        json.dumps(summaries, indent=2)
    )

    summary = {
        "status": "PASS",
        "completed_tasks": len(summaries),
        "patient_metric_records": len(frame),
        "extended_patients": 52,
        "paired_patients": 18,
        "bootstrap_repetitions": 10000,
        "clinical_timestamp_verified": False,
        "feature_channel_mapping_verified": False,
        "test_threshold_optimization": False
    }

    temporary = OUT / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2))
    temporary.replace(OUT / "summary.json")

    print(macro.to_string(), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if MODE == "prepare":
    prepare()

elif MODE == "train":
    train_task(int(sys.argv[2]))

elif MODE == "aggregate":
    aggregate()

else:
    raise ValueError(MODE)
