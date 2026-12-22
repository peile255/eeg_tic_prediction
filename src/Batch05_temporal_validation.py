from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, recall_score, precision_score,
    confusion_matrix, brier_score_loss
)
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "eeg_tic_prediction"
OUT = ROOT / "results/Batch05"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260810
N_BOOT = 10000
START = time.time()

print("========== DATA LOADING ==========", flush=True)

files = sorted(
    (ROOT / "data/features").glob(
        "patient*_20_1_20.npz"
    )
)

assert len(files) == 52, len(files)

xs, ys, ps, ts = [], [], [], []

for path in files:
    patient = path.name.split("_")[0]

    with np.load(path, allow_pickle=False) as d:
        x = np.asarray(d["features"], dtype=np.float32)
        key = "labels" if "labels" in d.files else "class_label"
        y = np.asarray(d[key]).reshape(-1).astype(int)

    assert x.shape == (len(y), 130)
    assert np.isfinite(x).all()
    assert set(np.unique(y)).issubset({0, 1})

    xs.append(x)
    ys.append(y)
    ps.append(np.repeat(patient, len(y)))
    ts.append(np.arange(len(y)))

X = np.concatenate(xs)
Y = np.concatenate(ys)
P = np.concatenate(ps)
T = np.concatenate(ts)

del xs, ys, ps, ts

assert X.shape == (564091, 130), X.shape
assert Y.sum() == 38269, Y.sum()

patients = np.unique(P)
indices = np.arange(len(Y))
patient_indices = {
    p: np.flatnonzero(P == p)
    for p in patients
}

print("Patients:", len(patients), flush=True)
print("Windows:", len(Y), flush=True)
print("Positive:", int(Y.sum()), flush=True)

def make_model():
    return LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        max_depth=-1,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_alpha=0,
        reg_lambda=0,
        random_state=SEED,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1
    )

def temporal_splits(gap=None):
    blocks = {
        p: np.array_split(patient_indices[p], 5)
        for p in patients
    }

    for fold in range(5):
        test = np.concatenate([
            blocks[p][fold] for p in patients
        ])

        mask = np.ones(len(Y), dtype=bool)
        mask[test] = False

        if gap is not None:
            for p in patients:
                idx = patient_indices[p]
                block = blocks[p][fold]
                lo = max(0, int(T[block[0]]) - gap)
                hi = min(
                    len(idx),
                    int(T[block[-1]]) + gap + 1
                )
                mask[idx[lo:hi]] = False

        yield indices[mask], test

def matched_splits(repeat):
    rng = np.random.default_rng(SEED + repeat)

    for (train, test), (purged, _) in zip(
        temporal_splits(),
        temporal_splits(60)
    ):
        selected = []

        for p in patients:
            for label in [0, 1]:
                pool = train[
                    (P[train] == p) &
                    (Y[train] == label)
                ]

                n = int(np.sum(
                    (P[purged] == p) &
                    (Y[purged] == label)
                ))

                if n:
                    selected.append(
                        rng.choice(
                            pool, size=n, replace=False
                        )
                    )

        yield np.sort(np.concatenate(selected)), test

def split_audit(train, test):
    distances = []

    for p in patients:
        a = np.sort(T[train[P[train] == p]])
        b = T[test[P[test] == p]]

        if not len(a) or not len(b):
            continue

        k = np.searchsorted(a, b)

        left = np.where(
            k > 0,
            np.abs(b - a[np.maximum(k - 1, 0)]),
            np.inf
        )

        right = np.where(
            k < len(a),
            np.abs(b - a[np.minimum(k, len(a) - 1)]),
            np.inf
        )

        distances.append(np.minimum(left, right))

    d = np.concatenate(distances)

    return {
        "train_windows": len(train),
        "test_windows": len(test),
        "train_positive": int(Y[train].sum()),
        "test_positive": int(Y[test].sum()),
        "min_distance": float(d.min()),
        "mean_distance": float(d.mean()),
        "within_19_fraction": float(np.mean(d <= 19)),
        "within_60_fraction": float(np.mean(d <= 60))
    }

def metrics(y, prob):
    pred = (prob > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    prevalence = float(y.mean())
    both = len(np.unique(y)) == 2

    auc = roc_auc_score(y, prob) if both else np.nan
    ap = average_precision_score(y, prob) if both else np.nan

    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "prevalence": prevalence,
        "roc_auc": auc,
        "average_precision": ap,
        "ap_gain": ap - prevalence if both else np.nan,
        "normalized_ap": (
            (ap - prevalence) / (1 - prevalence)
            if both else np.nan
        ),
        "f1": (
            f1_score(y, pred, zero_division=0)
            if y.sum() else np.nan
        ),
        "recall": (
            recall_score(y, pred, zero_division=0)
            if y.sum() else np.nan
        ),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp) if tn + fp else np.nan
        ),
        "brier_score": brier_score_loss(y, prob),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

records = []
audits = []
pooled = []
fits = 0

protocols = [
    (
        "V0_Random",
        0,
        StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=SEED
        ).split(X, Y)
    ),
    ("V1_Temporal", 0, temporal_splits()),
    ("V2_Purge20", 0, temporal_splits(20)),
    ("V3_Purge60", 0, temporal_splits(60)),
    ("V4_Purge120", 0, temporal_splits(120)),
    ("V5_Purge300", 0, temporal_splits(300))
]

for repeat in range(5):
    protocols.append(
        ("V6_Matched", repeat, matched_splits(repeat))
    )

for protocol, repeat, splits in protocols:
    print(
        f"\n========== {protocol} repeat={repeat} ==========",
        flush=True
    )

    probabilities = np.full(len(Y), np.nan)
    coverage = np.zeros(len(Y), dtype=int)

    for fold, (train, test) in enumerate(splits):
        assert not np.intersect1d(train, test).size

        audit = split_audit(train, test)

        if "Purge" in protocol:
            gap = int(protocol.split("Purge")[1])
            assert audit["min_distance"] > gap

        model = make_model()
        model.fit(X[train], Y[train])

        probabilities[test] = model.predict_proba(
            X[test]
        )[:, 1]

        coverage[test] += 1
        fits += 1

        audits.append({
            "protocol": protocol,
            "repeat": repeat,
            "fold": fold,
            **audit
        })

        del model

        print(
            f"Fit {fits}/55 | "
            f"fold={fold} | "
            f"train={len(train)} | "
            f"test={len(test)} | "
            f"near19={audit['within_19_fraction']:.6f}",
            flush=True
        )

    assert np.all(coverage == 1)
    assert np.isfinite(probabilities).all()

    for p in patients:
        idx = patient_indices[p]

        records.append({
            "protocol": protocol,
            "repeat": repeat,
            "patient": p,
            **metrics(Y[idx], probabilities[idx])
        })

    pooled.append({
        "protocol": protocol,
        "repeat": repeat,
        **metrics(Y, probabilities)
    })

    pd.DataFrame(records).to_csv(
        OUT / "patient_metrics.csv", index=False
    )

    pd.DataFrame(audits).to_csv(
        OUT / "split_audit.csv", index=False
    )

    pd.DataFrame(pooled).to_csv(
        OUT / "pooled_metrics.csv", index=False
    )

assert fits == 55

print("========== STATISTICAL ANALYSIS ==========", flush=True)

df = pd.DataFrame(records)

metric_cols = [
    "roc_auc", "average_precision", "ap_gain",
    "normalized_ap", "f1", "recall",
    "precision", "specificity", "brier_score"
]

# Average matched-control repetitions within each patient.
# Repeated runs are not treated as independent patients.

patient_mean = df.groupby(
    ["protocol", "patient"], as_index=False
)[metric_cols].mean()

patient_mean.to_csv(
    OUT / "patient_repeat_averaged_metrics.csv",
    index=False
)

macro = patient_mean.groupby(
    "protocol", as_index=False
)[metric_cols].mean()

macro.to_csv(
    OUT / "patient_macro_metrics.csv", index=False
)

rng = np.random.default_rng(SEED)
intervals = []

for protocol, group in patient_mean.groupby("protocol"):
    for metric in metric_cols:
        v = group[metric].dropna().to_numpy()

        draws = rng.integers(
            0, len(v), size=(N_BOOT, len(v))
        )

        boot = v[draws].mean(axis=1)

        intervals.append({
            "protocol": protocol,
            "metric": metric,
            "patients": len(v),
            "mean": v.mean(),
            "ci_lower": np.quantile(boot, 0.025),
            "ci_upper": np.quantile(boot, 0.975)
        })

ci = pd.DataFrame(intervals)
ci.to_csv(OUT / "bootstrap_ci.csv", index=False)

comparisons = [
    ("V0_Random", "V1_Temporal"),
    ("V0_Random", "V3_Purge60"),
    ("V1_Temporal", "V2_Purge20"),
    ("V1_Temporal", "V3_Purge60"),
    ("V1_Temporal", "V4_Purge120"),
    ("V1_Temporal", "V5_Purge300"),
    ("V6_Matched", "V3_Purge60"),
    ("V1_Temporal", "V6_Matched")
]

tests = []

for a, b in comparisons:
    for metric in metric_cols:
        pivot = patient_mean.pivot(
            index="patient",
            columns="protocol",
            values=metric
        )

        d = (
            pivot[a] - pivot[b]
        ).dropna().to_numpy()

        p = (
            1.0 if np.all(d == 0)
            else wilcoxon(d).pvalue
        )

        draws = rng.integers(
            0, len(d), size=(N_BOOT, len(d))
        )

        boot = d[draws].mean(axis=1)

        tests.append({
            "comparison": f"{a}-{b}",
            "metric": metric,
            "patients": len(d),
            "mean_difference": d.mean(),
            "ci_lower": np.quantile(boot, 0.025),
            "ci_upper": np.quantile(boot, 0.975),
            "p_raw": p
        })

stats = pd.DataFrame(tests)

stats["p_holm"] = multipletests(
    stats["p_raw"], method="holm"
)[1]

stats.to_csv(
    OUT / "paired_wilcoxon_holm.csv",
    index=False
)

# Publication figures

for metric in [
    "roc_auc", "average_precision",
    "normalized_ap", "f1"
]:
    g = ci[ci.metric == metric].sort_values(
        "protocol"
    )

    means = g["mean"].to_numpy()

    errors = np.vstack([
        np.maximum(0, means - g.ci_lower),
        np.maximum(0, g.ci_upper - means)
    ])

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.bar(
        np.arange(len(g)),
        means,
        yerr=errors,
        capsize=4
    )

    ax.set_xticks(np.arange(len(g)))
    ax.set_xticklabels(
        g.protocol, rotation=30, ha="right"
    )

    ax.set_ylabel(metric)

    if metric == "roc_auc":
        ax.axhline(
            0.5, linestyle="--", color="black"
        )

    if metric == "normalized_ap":
        ax.axhline(
            0, linestyle="--", color="black"
        )

    fig.tight_layout()

    fig.savefig(OUT / f"Figure_{metric}.pdf")
    fig.savefig(
        OUT / f"Figure_{metric}.png", dpi=300
    )

    plt.close(fig)

summary = {
    "status": "PASS",
    "patients": len(patients),
    "windows": len(Y),
    "positive": int(Y.sum()),
    "new_model_fits": fits,
    "patient_metric_records": len(df),
    "matched_control_repetitions": 5,
    "statistical_tests": len(stats),
    "holm_significant": int(
        (stats.p_holm < 0.05).sum()
    ),
    "bootstrap_repetitions": N_BOOT,
    "clinical_timestamp_verified": False,
    "feature_channel_mapping_verified": False,
    "test_threshold_optimization": False,
    "window_predictions_saved": False,
    "elapsed_seconds": time.time() - START
}

report = [
    "# Batch05 Extended Temporal Validation",
    "",
    "## Patient-macro results",
    "",
    "```",
    macro.round(6).to_string(index=False),
    "```",
    "",
    "## Methodological limitations",
    "",
    "- Temporal gaps are measured in window indices.",
    "- Clinical timestamps remain unverified.",
    "- Temporal block validation is not forward-only.",
    "- Matched controls preserve training size, patient and class counts.",
    "- Repeated controls are averaged within patients.",
    "- Statistical intervals condition on fitted models.",
    "- LOSO results remain available in Batch04A.",
    "- No physiological interpretation is claimed."
]

(OUT / "B05_report.md").write_text(
    "\n".join(report), encoding="utf-8"
)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(macro.round(6).to_string(index=False))
print(json.dumps(summary, indent=2))
print("========== BATCH05 COMPLETED ==========")
