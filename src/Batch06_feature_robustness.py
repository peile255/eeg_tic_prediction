import os
import sys
import json
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, balanced_accuracy_score,
    f1_score, recall_score, confusion_matrix,
    brier_score_loss
)
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "eeg_tic_prediction"
OUT = ROOT / "results/Batch06"
TASKS = OUT / "tasks"

SEED = 20260810
CPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
N_BOOT = 10000
REMOVE = [10, 30, 50]
REPEATS = 5
FEATURES = np.arange(130)

OUT.mkdir(parents=True, exist_ok=True)
TASKS.mkdir(parents=True, exist_ok=True)


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def load_data():
    files = sorted(
        (ROOT / "data/features").glob(
            "patient*_20_1_20.npz"
        ),
        key=lambda p: int(p.name.split("_")[0][7:])
    )

    assert len(files) == 52

    xs, ys, gs, ts = [], [], [], []

    for path in files:
        pid = int(path.name.split("_")[0][7:])

        with np.load(path, allow_pickle=False) as z:
            x = z["features"].astype(np.float32)
            key = "labels" if "labels" in z.files else "class_label"
            y = z[key].astype(int).ravel()

        assert x.shape == (len(y), 130)
        assert np.isfinite(x).all()
        assert np.isin(y, [0, 1]).all()

        xs.append(x)
        ys.append(y)
        gs.append(np.full(len(y), pid))
        ts.append(np.arange(len(y)))

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    G = np.concatenate(gs)
    T = np.concatenate(ts)

    assert X.shape == (564091, 130)
    assert Y.sum() == 38269
    assert len(np.unique(G)) == 52

    return X, Y, G, T


def model():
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


def feature_statistics(X, Y, G):
    means, variances, effects = [], [], []

    for patient in np.unique(G):
        xp = X[G == patient].astype(np.float64)
        yp = Y[G == patient]

        means.append(xp.mean(axis=0))
        variances.append(xp.var(axis=0))

        if np.sum(yp == 1) >= 2 and np.sum(yp == 0) >= 2:
            a = xp[yp == 1]
            b = xp[yp == 0]

            pooled = np.sqrt(
                (a.var(axis=0, ddof=1) +
                 b.var(axis=0, ddof=1)) / 2
            )

            effect = np.divide(
                a.mean(axis=0) - b.mean(axis=0),
                pooled,
                out=np.zeros(130),
                where=pooled > 1e-12
            )

            effects.append(effect)

    between = np.var(means, axis=0)
    within = np.mean(variances, axis=0)

    eta = np.divide(
        between, between + within,
        out=np.zeros(130),
        where=(between + within) > 1e-12
    )

    effects = np.asarray(effects)

    return pd.DataFrame({
        "feature": FEATURES,
        "patient_eta_squared": eta,
        "median_abs_within_effect": np.median(
            np.abs(effects), axis=0
        ),
        "mean_signed_effect": effects.mean(axis=0),
        "direction_consistency": np.maximum(
            (effects > 0).mean(axis=0),
            (effects < 0).mean(axis=0)
        ),
        "effect_patients": len(effects)
    })


def identity_analysis():
    X, Y, G, T = load_data()

    stats = feature_statistics(X, Y, G)
    stats.to_csv(
        OUT / "descriptive_feature_statistics.csv",
        index=False
    )

    patients = np.unique(G)
    idx = np.arange(len(Y))
    blocks = {
        p: np.array_split(np.flatnonzero(G == p), 5)
        for p in patients
    }

    records = []
    importance = []

    for protocol in ["Random", "Temporal", "Purge60"]:

        if protocol == "Random":
            splitter = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=SEED
            )
            splits = list(splitter.split(X, G))
        else:
            splits = []

            for fold in range(5):
                test = np.concatenate([
                    blocks[p][fold] for p in patients
                ])

                mask = np.ones(len(Y), dtype=bool)
                mask[test] = False

                if protocol == "Purge60":
                    for p in patients:
                        local = np.flatnonzero(G == p)
                        block = blocks[p][fold]

                        lo = max(0, T[block[0]] - 60)
                        hi = min(
                            len(local),
                            T[block[-1]] + 61
                        )

                        mask[local[lo:hi]] = False

                splits.append((idx[mask], test))

        for fold, (train, test) in enumerate(splits):

            assert not np.intersect1d(train, test).size

            clf = LGBMClassifier(
                objective="multiclass",
                n_estimators=100,
                learning_rate=0.1,
                num_leaves=31,
                random_state=SEED,
                n_jobs=CPU,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1
            )

            clf.fit(X[train], G[train])
            pred = clf.predict(X[test])

            records.append({
                "protocol": protocol,
                "fold": fold,
                "accuracy": accuracy_score(G[test], pred),
                "balanced_accuracy":
                    balanced_accuracy_score(G[test], pred),
                "train_windows": len(train),
                "test_windows": len(test)
            })

            gain = clf.booster_.feature_importance(
                importance_type="gain"
            )

            gain = gain / max(gain.sum(), 1e-12)

            for f, value in enumerate(gain):
                importance.append({
                    "protocol": protocol,
                    "fold": fold,
                    "feature": f,
                    "normalized_gain": value
                })

            print(protocol, fold, records[-1], flush=True)

    df = pd.DataFrame(records)
    df.to_csv(OUT / "identity_metrics.csv", index=False)

    df.groupby("protocol").mean(
        numeric_only=True
    ).to_csv(OUT / "identity_summary.csv")

    pd.DataFrame(importance).to_csv(
        OUT / "identity_importance.csv", index=False
    )

    save_json(OUT / "identity_status.json", {
        "status": "PASS",
        "patients": 52,
        "windows": len(Y),
        "positive": int(Y.sum()),
        "features": 130,
        "fits": len(records),
        "chance_balanced_accuracy": 1 / 52
    })


def evaluate(y, prob):
    pred = (prob > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    prevalence = float(y.mean())
    valid = len(np.unique(y)) == 2

    auc = roc_auc_score(y, prob) if valid else np.nan
    ap = average_precision_score(y, prob) if valid else np.nan

    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "prevalence": prevalence,
        "roc_auc": auc,
        "average_precision": ap,
        "ap_gain": ap - prevalence,
        "normalized_ap":
            (ap - prevalence) / (1 - prevalence)
            if valid else np.nan,
        "f1": f1_score(y, pred, zero_division=0)
            if y.sum() else np.nan,
        "recall": recall_score(y, pred, zero_division=0)
            if y.sum() else np.nan,
        "specificity": tn / (tn + fp)
            if tn + fp else np.nan,
        "brier": brier_score_loss(y, prob),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def train_task(task):
    start = time.time()
    X, Y, G, T = load_data()

    patient = int(np.unique(G)[task])
    train = G != patient
    test = G == patient

    assert patient not in np.unique(G[train])

    folder = TASKS / f"{task:03d}"
    folder.mkdir(exist_ok=True)

    rng = np.random.default_rng(SEED + patient)

    stats = feature_statistics(
        X[train], Y[train], G[train]
    )

    stats.to_csv(
        folder / "training_feature_statistics.csv",
        index=False
    )

    identity_rank = np.argsort(
        -stats.patient_eta_squared.to_numpy(),
        kind="stable"
    )

    effect_rank = np.argsort(
        -stats.median_abs_within_effect.to_numpy(),
        kind="stable"
    )

    records, selections = [], []

    def run(name, columns, repeat=0, baseline=False):
        columns = np.sort(np.asarray(columns, dtype=int))

        clf = model()
        clf.fit(X[train][:, columns], Y[train])

        prob = clf.predict_proba(
            X[test][:, columns]
        )[:, 1]

        assert np.isfinite(prob).all()

        result = evaluate(Y[test], prob)
        result.update({
            "patient": patient,
            "protocol": name,
            "repeat": repeat,
            "features": len(columns)
        })

        records.append(result)

        selections.append({
            "patient": patient,
            "protocol": name,
            "repeat": repeat,
            "selected_features":
                ",".join(map(str, columns))
        })

        if baseline:
            gain = clf.booster_.feature_importance(
                importance_type="gain"
            )

            gain = gain / max(gain.sum(), 1e-12)

            pd.DataFrame({
                "patient": patient,
                "feature": columns,
                "normalized_gain": gain
            }).to_csv(
                folder / "baseline_importance.csv",
                index=False
            )

            # Native LightGBM TreeSHAP contributions.
            # Two non-overlapping samples of held-out windows.
            # Contributions are on the raw-score scale.
            xt = X[test][:, columns]
            yt = Y[test]

            order = rng.permutation(len(xt))
            n = min(1000, len(xt) // 2)

            shap_records = []

            for sample in range(2):
                ids = order[sample*n:(sample+1)*n]

                values = clf.booster_.predict(
                    xt[ids],
                    pred_contrib=True
                )

                assert values.shape == (n, 131)

                raw = clf.booster_.predict(
                    xt[ids],
                    raw_score=True
                )

                assert np.allclose(
                    values.sum(axis=1),
                    raw,
                    atol=1e-5
                )

                for f in FEATURES:
                    shap_records.append({
                        "patient": patient,
                        "sample": sample,
                        "feature": int(f),
                        "mean_abs_shap":
                            float(np.abs(values[:, f]).mean()),
                        "mean_signed_shap":
                            float(values[:, f].mean()),
                        "sample_windows": n,
                        "sample_positive": int(yt[ids].sum())
                    })

            pd.DataFrame(shap_records).to_csv(
                folder / "shap_importance.csv",
                index=False
            )

            pd.DataFrame({
                "patient": patient,
                "sample_index": T[test],
                "label": Y[test],
                "probability": prob
            }).to_csv(
                folder / "baseline_predictions.csv.gz",
                index=False,
                compression="gzip"
            )

        print(
            f"Patient={patient} Protocol={name} "
            f"Repeat={repeat} Features={len(columns)} "
            f"AUC={result['roc_auc']:.6f} "
            f"AP={result['average_precision']:.6f}",
            flush=True
        )

    run("All130", FEATURES, baseline=True)

    for k in REMOVE:
        kept = np.setdiff1d(
            FEATURES, identity_rank[:k]
        )

        run(f"IdentityRemove{k}", kept)

        for repeat in range(REPEATS):
            removed = rng.choice(
                FEATURES, size=k, replace=False
            )

            run(
                f"RandomRemove{k}",
                np.setdiff1d(FEATURES, removed),
                repeat
            )

    for k in [10, 20, 30, 50, 80, 100]:
        run(f"EffectSelect{k}", effect_rank[:k])

    pd.DataFrame(records).to_csv(
        folder / "metrics.csv", index=False
    )

    pd.DataFrame(selections).to_csv(
        folder / "feature_selections.csv", index=False
    )

    assert len(records) == 25

    save_json(folder / "summary.json", {
        "status": "PASS",
        "patient": patient,
        "fits": len(records),
        "training_patients": 51,
        "test_windows": int(test.sum()),
        "elapsed_seconds": time.time() - start,
        "test_feature_selection": False,
        "test_threshold_optimization": False
    })


def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return np.nan, np.nan

    samples = rng.choice(
        values,
        size=(N_BOOT, len(values)),
        replace=True
    ).mean(axis=1)

    return tuple(np.quantile(samples, [0.025, 0.975]))


def rank_similarity(a, b):
    rho = spearmanr(a, b).statistic

    result = {"spearman": rho}

    for k in [5, 10, 20]:
        aa = set(np.argsort(-a, kind="stable")[:k])
        bb = set(np.argsort(-b, kind="stable")[:k])
        result[f"overlap_at_{k}"] = len(aa & bb) / k

    return result


def aggregate():
    folders = [TASKS / f"{i:03d}" for i in range(52)]

    summaries = [
        json.loads((f / "summary.json").read_text())
        for f in folders
    ]

    assert all(s["status"] == "PASS" for s in summaries)
    assert len({s["patient"] for s in summaries}) == 52

    identity = json.loads(
        (OUT / "identity_status.json").read_text()
    )
    assert identity["status"] == "PASS"

    df = pd.concat([
        pd.read_csv(f / "metrics.csv") for f in folders
    ], ignore_index=True)

    assert len(df) == 1300

    df.to_csv(
        OUT / "all_patient_metrics.csv", index=False
    )

    metrics = [
        "roc_auc", "average_precision", "ap_gain",
        "normalized_ap", "f1", "recall",
        "specificity", "brier"
    ]

    averaged = df.groupby(
        ["patient", "protocol"], as_index=False
    )[metrics].mean()

    averaged.to_csv(
        OUT / "patient_repeat_averaged_metrics.csv",
        index=False
    )

    macro = averaged.groupby("protocol")[metrics].mean()

    macro.to_csv(OUT / "patient_macro_metrics.csv")

    rng = np.random.default_rng(SEED)

    ci_rows = []

    for name, group in averaged.groupby("protocol"):
        for metric in metrics:
            low, high = bootstrap(group[metric], rng)

            ci_rows.append({
                "protocol": name,
                "metric": metric,
                "patients": int(group[metric].notna().sum()),
                "mean": group[metric].mean(),
                "ci_lower": low,
                "ci_upper": high
            })

    pd.DataFrame(ci_rows).to_csv(
        OUT / "bootstrap_ci.csv", index=False
    )

    comparisons = [
        (name, "All130")
        for name in macro.index
        if name != "All130"
    ]

    comparisons += [
        (f"IdentityRemove{k}", f"RandomRemove{k}")
        for k in REMOVE
    ]

    tests = []

    for a, b in comparisons:
        left = averaged[
            averaged.protocol == a
        ].set_index("patient")

        right = averaged[
            averaged.protocol == b
        ].set_index("patient")

        for metric in metrics:
            diff = (left[metric] - right[metric]).dropna()

            if len(diff) == 0:
                continue

            p = 1.0 if np.all(diff == 0) else float(
                wilcoxon(diff).pvalue
            )

            low, high = bootstrap(diff, rng)

            tests.append({
                "protocol_a": a,
                "protocol_b": b,
                "metric": metric,
                "patients": len(diff),
                "mean_difference": diff.mean(),
                "ci_lower": low,
                "ci_upper": high,
                "p_raw": p
            })

    tests = pd.DataFrame(tests)
    tests["p_holm"] = multipletests(
        tests.p_raw, method="holm"
    )[1]

    tests.to_csv(
        OUT / "paired_wilcoxon_holm.csv", index=False
    )

    gain = pd.concat([
        pd.read_csv(f / "baseline_importance.csv")
        for f in folders
    ], ignore_index=True)

    shap = pd.concat([
        pd.read_csv(f / "shap_importance.csv")
        for f in folders
    ], ignore_index=True)

    selections = pd.concat([
        pd.read_csv(f / "feature_selections.csv")
        for f in folders
    ], ignore_index=True)

    gain.to_csv(
        OUT / "baseline_feature_importance.csv",
        index=False
    )

    shap.to_csv(
        OUT / "all_shap_importance.csv", index=False
    )

    selections.to_csv(
        OUT / "all_feature_selections.csv", index=False
    )

    within = []

    for patient, group in shap.groupby("patient"):
        a = group[group["sample"] == 0].sort_values(
            "feature"
        ).mean_abs_shap.to_numpy()

        b = group[group["sample"] == 1].sort_values(
            "feature"
        ).mean_abs_shap.to_numpy()

        within.append({
            "patient": patient,
            **rank_similarity(a, b)
        })

    pd.DataFrame(within).to_csv(
        OUT / "within_patient_shap_stability.csv",
        index=False
    )

    matrix = shap.groupby(
        ["patient", "feature"]
    ).mean_abs_shap.mean().unstack()

    between = []

    for a, b in combinations(matrix.index, 2):
        between.append({
            "patient_a": a,
            "patient_b": b,
            **rank_similarity(
                matrix.loc[a].to_numpy(),
                matrix.loc[b].to_numpy()
            )
        })

    pd.DataFrame(between).to_csv(
        OUT / "between_patient_shap_stability.csv",
        index=False
    )

    stats = pd.read_csv(
        OUT / "descriptive_feature_statistics.csv"
    ).set_index("feature")

    stats["mean_gain"] = gain.groupby(
        "feature"
    ).normalized_gain.mean()

    stats["mean_abs_shap"] = shap.groupby(
        "feature"
    ).mean_abs_shap.mean()

    stats["identity_gain_purge60"] = pd.read_csv(
        OUT / "identity_importance.csv"
    ).query(
        "protocol == 'Purge60'"
    ).groupby("feature").normalized_gain.mean()

    stats.to_csv(
        OUT / "integrated_feature_statistics.csv"
    )

    stats.corr(method="spearman").to_csv(
        OUT / "feature_spearman_correlations.csv"
    )

    for metric in [
        "roc_auc", "average_precision",
        "normalized_ap", "f1"
    ]:
        values = macro[metric].sort_values()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(values.index, values.values)
        ax.axvline(
            macro.loc["All130", metric],
            linestyle="--",
            label="All-feature baseline"
        )
        ax.set_xlabel(metric.replace("_", " ").title())
        ax.legend()
        fig.tight_layout()

        fig.savefig(OUT / f"Figure_{metric}.pdf")
        fig.savefig(
            OUT / f"Figure_{metric}.png", dpi=300
        )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        stats.patient_eta_squared,
        stats.median_abs_within_effect,
        alpha=0.7
    )

    ax.set_xlabel("Between-patient eta squared")
    ax.set_ylabel("Median absolute within-patient effect")

    fig.tight_layout()
    fig.savefig(OUT / "Figure_identity_effect.pdf")
    fig.savefig(
        OUT / "Figure_identity_effect.png", dpi=300
    )
    plt.close(fig)

    macro.round(6).to_latex(
        OUT / "Table_feature_ablation.tex"
    )

    summary = {
        "status": "PASS",
        "patients": 52,
        "windows": 564091,
        "positive": 38269,
        "features": 130,
        "identity_fits": 15,
        "loso_fits": len(df),
        "random_ablation_repeats": REPEATS,
        "bootstrap_repetitions": N_BOOT,
        "statistical_tests": len(tests),
        "holm_significant":
            int((tests.p_holm < 0.05).sum()),
        "shap_patient_pairs": len(between),
        "test_feature_selection": False,
        "test_threshold_optimization": False,
        "clinical_timestamp_verified": False,
        "feature_channel_mapping_verified": False
    }

    report = [
        "# Batch06: Feature Robustness and Explainability",
        "",
        "## Experimental design",
        "",
        "Outer leave-one-patient-out evaluation.",
        "Feature rankings use training patients only.",
        "Random ablation controls are averaged within patient.",
        "SHAP contributions use held-out patient windows.",
        "",
        "## Patient macro metrics",
        "",
        "```",
        macro.round(6).to_string(),
        "```",
        "",
        "## Limitations",
        "",
        "Feature-to-channel mapping is unverified.",
        "SHAP describes model behavior, not causal physiology.",
        "Identity association does not establish confounding.",
        "Bootstrap intervals are unadjusted and descriptive.",
        "LOSO models share overlapping training populations.",
        "Between-patient SHAP pairs are not independent.",
        "Clinical event timing remains unverified."
    ]

    (OUT / "B06_report.md").write_text(
        "\n".join(report) + "\n"
    )

    save_json(OUT / "summary.json", summary)

    print(macro.to_string(), flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("BATCH06: PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]

    if mode == "identity":
        identity_analysis()
    elif mode == "train":
        train_task(int(sys.argv[2]))
    elif mode == "report":
        aggregate()
    else:
        raise ValueError(mode)
