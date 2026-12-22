import os
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    brier_score_loss
)

from lightgbm import LGBMClassifier

ROOT = Path.home() / "eeg_tic_prediction"
DATA = ROOT / "data/features"
OUT = ROOT / "results/Batch04A"
TASKS = OUT / "tasks"

OUT.mkdir(parents=True, exist_ok=True)
TASKS.mkdir(parents=True, exist_ok=True)

SEED = 20260810
CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

MODELS = [
    "Logistic_L2",
    "Logistic_Balanced",
    "Logistic_ElasticNet",
    "Logistic_Select30",
    "Logistic_Select60",
    "Logistic_JointWeighted",
    "LightGBM_Raw",
    "LightGBM_JointWeighted"
]


def load_data():
    files = sorted(
        DATA.glob("patient*_20_1_20.npz"),
        key=lambda p: int(p.name.split("_")[0][7:])
    )

    assert len(files) == 52

    xs, ys, gs, positions = [], [], [], []

    for path in files:
        pid = int(path.name.split("_")[0][7:])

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

        assert x.shape == (len(y), 130)
        assert np.isfinite(x).all()
        assert np.isin(y, [0, 1]).all()

        xs.append(x)
        ys.append(y)
        gs.append(np.full(len(y), pid))
        positions.append(np.arange(len(y)))

    X = np.concatenate(xs)
    y = np.concatenate(ys)
    groups = np.concatenate(gs)
    pos = np.concatenate(positions)

    assert len(y) == 564091
    assert y.sum() == 38269

    return X, y, groups, pos


def joint_weights(y, groups):
    w = np.ones(len(y), dtype=float)

    for patient in np.unique(groups):
        idx = groups == patient
        w[idx] = 1.0 / idx.sum()

    for label in (0, 1):
        idx = y == label
        w[idx] *= 0.5 / w[idx].sum()

    return w / w.mean()


def make_model(name):
    if name.startswith("LightGBM"):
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
            verbosity=-1
        )

    steps = [
        ("scale", StandardScaler())
    ]

    if name == "Logistic_Select30":
        steps.append(
            ("select", SelectKBest(f_classif, k=30))
        )

    if name == "Logistic_Select60":
        steps.append(
            ("select", SelectKBest(f_classif, k=60))
        )

    params = {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": SEED,
        "solver": "lbfgs"
    }

    if name == "Logistic_Balanced":
        params["class_weight"] = "balanced"

    if name == "Logistic_ElasticNet":
        params.update({
            "solver": "saga",
            "penalty": "elasticnet",
            "l1_ratio": 0.5,
            "C": 0.1,
            "max_iter": 500,
            "tol": 1e-3
        })

    steps.append(
        ("model", LogisticRegression(**params))
    )

    return Pipeline(steps)


def fit_model(name, X, y, groups):
    model = make_model(name)

    if "JointWeighted" in name:
        weights = joint_weights(y, groups)

        if isinstance(model, Pipeline):
            model.fit(
                X, y,
                model__sample_weight=weights
            )
        else:
            model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)

    return model


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate(method, oof, y, test):
    if method == "Uncalibrated":
        return oof.copy(), test.copy()

    if method == "Platt":
        model = LogisticRegression(
            C=1.0, max_iter=1000
        )
        model.fit(logit(oof), y)

        return (
            model.predict_proba(logit(oof))[:, 1],
            model.predict_proba(logit(test))[:, 1]
        )

    model = IsotonicRegression(
        out_of_bounds="clip"
    )
    model.fit(oof, y)

    return model.predict(oof), model.predict(test)


def select_thresholds(y, p, groups):
    thresholds = np.unique(np.concatenate([
        np.linspace(0.001, 0.1, 40),
        np.linspace(0.11, 0.99, 89),
        [0.5, 1.0]
    ]))

    patients = np.unique(groups)
    f1_values = []
    recall_values = []
    specificity_values = []

    for patient in patients:
        idx = groups == patient

        positive = np.sort(p[idx & (y == 1)])
        negative = np.sort(p[idx & (y == 0)])

        tp = len(positive) - np.searchsorted(
            positive, thresholds, side="right"
        )
        fp = len(negative) - np.searchsorted(
            negative, thresholds, side="right"
        )

        fn = len(positive) - tp

        if len(positive):
            f1_values.append(
                2 * tp / np.maximum(
                    2 * tp + fp + fn, 1
                )
            )
            recall_values.append(tp / len(positive))

        if len(negative):
            specificity_values.append(
                1 - fp / len(negative)
            )

    macro_f1 = np.mean(f1_values, axis=0)
    macro_recall = np.mean(recall_values, axis=0)
    macro_spec = np.mean(specificity_values, axis=0)

    best_f1 = np.argmax(macro_f1)

    result = {
        "Fixed_050": 0.5,
        "Training_Macro_F1": float(thresholds[best_f1])
    }

    for target in (0.90, 0.95, 0.99):
        eligible = np.flatnonzero(macro_spec >= target)

        best = eligible[
            np.argmax(macro_recall[eligible])
        ]

        result[f"Training_Spec_{int(target*100)}"] = (
            float(thresholds[best])
        )

    return result


def evaluate(y, p, threshold):
    pred = (p > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    prevalence = float(y.mean())

    ap = (
        average_precision_score(y, p)
        if y.sum() else np.nan
    )

    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "prevalence": prevalence,
        "roc_auc": (
            roc_auc_score(y, p)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "average_precision": ap,
        "ap_gain": ap - prevalence,
        "ap_lift": (
            ap / prevalence if prevalence else np.nan
        ),
        "normalized_ap": (
            (ap - prevalence) / (1 - prevalence)
            if 0 < prevalence < 1 else np.nan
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
        "brier_score": brier_score_loss(y, p),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def train_patient(task_id):
    start = time.time()

    X, y, groups, positions = load_data()

    patients = np.unique(groups)
    patient = int(patients[task_id])

    train = np.flatnonzero(groups != patient)
    test = np.flatnonzero(groups == patient)

    assert not np.intersect1d(
        groups[train], groups[test]
    ).size

    Xtr = X[train]
    ytr = y[train]
    gtr = groups[train]

    Xte = X[test]
    yte = y[test]

    directory = TASKS / f"{task_id:03d}"
    directory.mkdir(exist_ok=True)

    (directory / "summary.json").unlink(missing_ok=True)

    inner = list(
        GroupKFold(n_splits=3).split(
            Xtr, ytr, gtr
        )
    )

    for a, b in inner:
        assert not np.intersect1d(
            gtr[a], gtr[b]
        ).size

    records = []
    predictions = []
    features = []
    convergence = []

    import warnings
    from sklearn.exceptions import ConvergenceWarning

    for name in MODELS:
        print(
            "PATIENT", patient,
            "MODEL", name,
            flush=True
        )

        oof = np.full(len(train), np.nan)

        for fold, (a, b) in enumerate(inner):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter(
                    "always", ConvergenceWarning
                )

                model = fit_model(
                    name,
                    Xtr[a],
                    ytr[a],
                    gtr[a]
                )

            convergence.append({
                "patient": patient,
                "model": name,
                "fold": fold,
                "convergence_warnings": sum(
                    issubclass(
                        item.category,
                        ConvergenceWarning
                    )
                    for item in w
                )
            })

            oof[b] = model.predict_proba(
                Xtr[b]
            )[:, 1]

        assert np.isfinite(oof).all()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter(
                "always", ConvergenceWarning
            )

            final_model = fit_model(
                name, Xtr, ytr, gtr
            )

        convergence.append({
            "patient": patient,
            "model": name,
            "fold": "outer",
            "convergence_warnings": sum(
                issubclass(
                    item.category,
                    ConvergenceWarning
                )
                for item in w
            )
        })

        raw = final_model.predict_proba(Xte)[:, 1]

        if isinstance(final_model, Pipeline):
            selected = np.arange(X.shape[1])

            if "select" in final_model.named_steps:
                selected = (
                    final_model.named_steps["select"]
                    .get_support(indices=True)
                )

            coef = (
                final_model.named_steps["model"]
                .coef_.ravel()
            )

            for feature, value in zip(selected, coef):
                features.append({
                    "patient": patient,
                    "model": name,
                    "feature": int(feature),
                    "coefficient": float(value)
                })

        for calibration in (
            "Uncalibrated",
            "Platt",
            "Isotonic"
        ):
            calibrated_oof, calibrated_test = calibrate(
                calibration, oof, ytr, raw
            )

            thresholds = select_thresholds(
                ytr, calibrated_oof, gtr
            )

            predictions.append(pd.DataFrame({
                "patient": patient,
                "position": positions[test],
                "model": name,
                "calibration": calibration,
                "label": yte,
                "probability": calibrated_test
            }))

            for rule, threshold in thresholds.items():
                records.append({
                    "patient": patient,
                    "model": name,
                    "calibration": calibration,
                    "threshold_rule": rule,
                    "threshold": threshold,
                    **evaluate(
                        yte,
                        calibrated_test,
                        threshold
                    )
                })

        pd.DataFrame(records).to_csv(
            directory / "metrics.csv",
            index=False
        )

        print(
            "COMPLETED", patient, name,
            flush=True
        )

    pd.concat(predictions).to_csv(
        directory / "predictions.csv.gz",
        index=False,
        compression="gzip"
    )

    pd.DataFrame(features).to_csv(
        directory / "coefficients.csv",
        index=False
    )

    pd.DataFrame(convergence).to_csv(
        directory / "convergence.csv",
        index=False
    )

    summary = {
        "status": "PASS",
        "patient": patient,
        "task_id": task_id,
        "models": len(MODELS),
        "base_model_fits": len(MODELS) * 4,
        "inner_folds": 3,
        "patient_overlap": 0,
        "test_threshold_optimization": False,
        "metric_records": len(records),
        "elapsed_seconds": round(
            time.time() - start, 3
        )
    }

    tmp = directory / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(directory / "summary.json")

    print(json.dumps(summary, indent=2))


def aggregate():
    metrics = []
    coefficients = []
    convergence = []

    for i in range(52):
        directory = TASKS / f"{i:03d}"

        summary = json.loads(
            (directory / "summary.json").read_text()
        )

        assert summary["status"] == "PASS"
        assert summary["patient_overlap"] == 0

        metrics.append(pd.read_csv(
            directory / "metrics.csv"
        ))

        coefficients.append(pd.read_csv(
            directory / "coefficients.csv"
        ))

        convergence.append(pd.read_csv(
            directory / "convergence.csv"
        ))

    df = pd.concat(metrics, ignore_index=True)

    keys = [
        "model",
        "calibration",
        "threshold_rule"
    ]

    assert len(df) == 52 * 8 * 3 * 5
    assert not df.duplicated(
        ["patient"] + keys
    ).any()

    df.to_csv(
        OUT / "all_patient_metrics.csv",
        index=False
    )

    columns = [
        "roc_auc", "average_precision",
        "ap_gain", "ap_lift", "normalized_ap",
        "f1", "recall", "precision",
        "specificity", "brier_score"
    ]

    macro = (
        df.groupby(keys)[columns]
        .mean().reset_index()
    )

    macro.to_csv(
        OUT / "patient_macro_metrics.csv",
        index=False
    )

    rng = np.random.default_rng(SEED)
    intervals = []

    for protocol, block in df.groupby(keys):
        for metric in columns:
            values = block[metric].dropna().to_numpy()

            if not len(values):
                continue

            boot = rng.choice(
                values,
                size=(10000, len(values)),
                replace=True
            ).mean(axis=1)

            intervals.append({
                **dict(zip(keys, protocol)),
                "metric": metric,
                "patients": len(values),
                "mean": values.mean(),
                "ci_lower": np.quantile(boot, 0.025),
                "ci_upper": np.quantile(boot, 0.975)
            })

    pd.DataFrame(intervals).to_csv(
        OUT / "bootstrap_ci.csv",
        index=False
    )

    baseline = df[
        (df.model == "LightGBM_Raw") &
        (df.calibration == "Uncalibrated") &
        (df.threshold_rule == "Fixed_050")
    ].set_index("patient")

    tests = []

    primary = df[
        (df.calibration == "Uncalibrated") &
        (df.threshold_rule == "Fixed_050")
    ]

    for name, block in primary.groupby("model"):
        if name == "LightGBM_Raw":
            continue

        block = block.set_index("patient")

        for metric in (
            "roc_auc",
            "normalized_ap",
            "f1",
            "recall",
            "specificity",
            "brier_score"
        ):
            delta = (
                block[metric] - baseline[metric]
            ).dropna()

            if np.all(delta == 0):
                pvalue = 1.0
            else:
                pvalue = wilcoxon(
                    delta,
                    alternative="two-sided"
                ).pvalue

            tests.append({
                "model": name,
                "baseline": "LightGBM_Raw",
                "metric": metric,
                "patients": len(delta),
                "mean_difference": delta.mean(),
                "median_difference": delta.median(),
                "p_raw": pvalue
            })

    stats = pd.DataFrame(tests)

    stats["p_holm"] = multipletests(
        stats.p_raw, method="holm"
    )[1]

    stats.to_csv(
        OUT / "wilcoxon_holm.csv",
        index=False
    )

    df["prevalence_group"] = pd.cut(
        df.prevalence,
        bins=[-1, 0, 0.01, 0.05, 0.20, 1],
        labels=[
            "Zero",
            "Very_Low",
            "Low",
            "Moderate",
            "High"
        ]
    )

    robustness = df.groupby(
        keys + ["prevalence_group"],
        observed=True
    )[columns].mean()

    robustness.to_csv(
        OUT / "prevalence_robustness.csv"
    )

    coef = pd.concat(coefficients)

    coef.to_csv(
        OUT / "all_coefficients.csv",
        index=False
    )

    coef["abs_coefficient"] = (
        coef.coefficient.abs()
    )

    stability = coef.groupby(
        ["model", "feature"]
    ).agg(
        selected_patients=("patient", "nunique"),
        mean_abs_coefficient=(
            "abs_coefficient", "mean"
        ),
        positive_fraction=(
            "coefficient",
            lambda x: (x > 0).mean()
        )
    ).reset_index()

    stability["selection_frequency"] = (
        stability.selected_patients / 52
    )

    stability.to_csv(
        OUT / "feature_stability.csv",
        index=False
    )

    conv = pd.concat(convergence)

    conv.to_csv(
        OUT / "convergence_audit.csv",
        index=False
    )

    paired = pd.read_csv(
        ROOT / "results/Batch03/all_patient_metrics.csv"
    )

    paired = paired[
        paired.protocol.str.startswith("Paired")
    ].copy()

    paired["ap_gain"] = (
        paired.average_precision - paired.prevalence
    )

    paired["normalized_ap"] = (
        paired.ap_gain / (1 - paired.prevalence)
    )

    paired.groupby("protocol")[
        ["prevalence", "average_precision",
         "ap_gain", "normalized_ap", "roc_auc"]
    ].mean().to_csv(
        OUT / "paired_target_adjusted_ap.csv"
    )

    summary = {
        "status": "PASS",
        "patients": 52,
        "models": 8,
        "base_model_fits": 1664,
        "calibration_methods": 3,
        "threshold_rules": 5,
        "evaluation_configurations": 120,
        "patient_metric_records": len(df),
        "bootstrap_repetitions": 10000,
        "wilcoxon_tests": len(stats),
        "convergence_warnings": int(
            conv.convergence_warnings.sum()
        ),
        "clinical_timestamp_verified": False,
        "feature_channel_mapping_verified": False,
        "test_threshold_optimization": False
    }

    tmp = OUT / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(OUT / "summary.json")

    print(json.dumps(summary, indent=2))

    print(
        macro.sort_values(
            "normalized_ap", ascending=False
        ).head(15).to_string(index=False)
    )


if sys.argv[1] == "train":
    train_patient(int(sys.argv[2]))

elif sys.argv[1] == "aggregate":
    aggregate()

else:
    raise ValueError(sys.argv[1])
