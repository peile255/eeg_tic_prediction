from pathlib import Path
import sys
import json
import time
import hashlib
import tarfile

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef
)
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    LabelEncoder
)
from lightgbm import LGBMClassifier

ROOT = Path.home() / "eeg_tic_prediction"
RESULTS = ROOT / "results"
SEED = 20260810
PURGE = 60
N_SPLITS = 5
STAGE = sys.argv[1]
START = time.perf_counter()

NAMES = {
    "B5D": "E03_B5D_prevalence_baseline",
    "B5E": "E03_B5E_patient_contribution",
    "B5F": "E03_B5F_normalization_identity",
    "B5G": "E03_B5G_generalization_association",
    "B6": "E03_B6_integrated_report"
}

OUT = RESULTS / NAMES[STAGE]
OUT.mkdir(parents=True, exist_ok=True)

# Remove only the previous completion marker.

(OUT / "summary.json").unlink(missing_ok=True)

print("=" * 75)
print("STAGE:", STAGE)
print("OUTPUT:", OUT)
print("=" * 75)


def save(df, name):

    df.to_csv(OUT / name, index=False)

    print("\nOUTPUT:", name)
    print("ROWS:", len(df))

    if len(df) <= 100:
        print(df.to_string(index=False))


def finish(**kwargs):

    summary = {
        "stage": STAGE,
        "status": "PASS",
        "elapsed_seconds": round(
            time.perf_counter() - START, 3
        ),
        **kwargs
    }

    tmp = OUT / "summary.tmp"

    tmp.write_text(
        json.dumps(summary, indent=2)
    )

    tmp.replace(OUT / "summary.json")

    print(json.dumps(summary, indent=2))


def load_data():

    with np.load(
        ROOT / "data/features/combined_PSD.npz",
        allow_pickle=False
    ) as d:

        X = d["features"].astype(np.float64)

        y = d["class_label"].reshape(-1)

        g = np.char.lower(
            d["group"].astype(str).reshape(-1)
        )

    assert X.shape == (142385, 130)
    assert len(y) == len(g) == len(X)
    assert np.isfinite(X).all()
    assert set(np.unique(y)) == {0, 1}
    assert int(y.sum()) == 14516

    patients = np.unique(g)

    assert len(patients) == 14

    indices = {
        p: np.flatnonzero(g == p)
        for p in patients
    }

    suffix = np.sort(
        np.concatenate([
            idx[660:]
            for idx in indices.values()
        ])
    )

    assert len(suffix) == 133145
    assert int(y[suffix].sum()) == 12996

    return X, y, g, patients, indices, suffix


def metrics(y, prob):

    y = np.asarray(y)
    prob = np.asarray(prob)

    pred = (prob > 0.5).astype(int)

    return {
        "windows": len(y),
        "positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "roc_auc": (
            roc_auc_score(y, prob)
            if len(np.unique(y)) == 2
            else np.nan
        ),
        "average_precision": (
            average_precision_score(y, prob)
            if y.sum() > 0
            else np.nan
        ),
        "brier_score": brier_score_loss(y, prob),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": (
            balanced_accuracy_score(y, pred)
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "mcc": matthews_corrcoef(y, pred)
    }


def load_predictions():

    paths = [
        RESULTS
        / "E03_B3_patient_calibration"
        / "all_predictions.csv.gz",

        RESULTS
        / "E03_B4_rolling_normalization"
        / "all_predictions.csv.gz"
    ]

    frames = []

    for path in paths:

        df = pd.read_csv(path)

        required = {
            "patient",
            "protocol",
            "sample_index",
            "label",
            "probability"
        }

        assert required.issubset(df.columns)

        df["patient"] = (
            df["patient"].str.lower()
        )

        assert not df.duplicated(
            ["protocol", "patient", "sample_index"]
        ).any()

        assert np.isfinite(
            df["probability"]
        ).all()

        assert df["probability"].between(
            0, 1
        ).all()

        frames.append(df)

    data = pd.concat(
        frames, ignore_index=True
    )

    assert data["protocol"].nunique() == 15

    reference = None

    for protocol, part in data.groupby(
        "protocol"
    ):

        assert len(part) == 133145
        assert part["patient"].nunique() == 14
        assert int(part["label"].sum()) == 12996

        current = part[
            ["patient", "sample_index", "label"]
        ].sort_values(
            ["patient", "sample_index"]
        ).reset_index(drop=True)

        if reference is None:
            reference = current
        else:
            assert current.equals(reference)

    return data


# ==========================================================
# B5-D: Patient prevalence baseline
# ==========================================================

def run_b5d():

    X, y, g, patients, indices, suffix = (
        load_data()
    )

    records = []
    pooled_records = []

    for scope, idx in [
        ("Full", np.arange(len(y))),
        ("Suffix_660", suffix)
    ]:

        # Known-patient validation.
        # Patient prevalence estimated from training
        # blocks only, with a 60-position purge.

        blocks = {
            p: np.array_split(
                idx[g[idx] == p], N_SPLITS
            )
            for p in patients
        }

        for fold in range(N_SPLITS):

            train_parts = []
            test_parts = []

            for p in patients:

                local = idx[g[idx] == p]
                test = blocks[p][fold]

                positions = np.flatnonzero(
                    np.isin(local, test)
                )

                keep = np.ones(
                    len(local), dtype=bool
                )

                lo = max(
                    0, positions[0] - PURGE
                )

                hi = min(
                    len(local),
                    positions[-1] + PURGE + 1
                )

                keep[lo:hi] = False

                train_parts.append(local[keep])
                test_parts.append(test)

            train = np.concatenate(train_parts)
            test = np.concatenate(test_parts)

            assert not np.intersect1d(
                train, test
            ).size

            global_rate = y[train].mean()

            rates = {
                p: y[
                    train[g[train] == p]
                ].mean()
                for p in patients
            }

            for protocol in [
                "Known_Patient_Global",
                "Known_Patient_Prevalence"
            ]:

                if protocol.endswith("Global"):

                    prob = np.full(
                        len(test), global_rate
                    )

                else:

                    prob = np.array([
                        rates[p] for p in g[test]
                    ])

                pooled_records.append(
                    pd.DataFrame({
                        "scope": scope,
                        "protocol": protocol,
                        "fold": fold + 1,
                        "patient": g[test],
                        "sample_index": test,
                        "label": y[test],
                        "probability": prob
                    })
                )

        # Unseen-patient LOSO baseline.
        # No held-out labels used to estimate prevalence.

        for p in patients:

            train = idx[g[idx] != p]
            test = idx[g[idx] == p]

            rate = y[train].mean()

            pooled_records.append(
                pd.DataFrame({
                    "scope": scope,
                    "protocol": "LOSO_Training_Prevalence",
                    "fold": p,
                    "patient": p,
                    "sample_index": test,
                    "label": y[test],
                    "probability": rate
                })
            )

        # Oracle diagnostic, not deployable.

        for p in patients:

            test = idx[g[idx] == p]

            pooled_records.append(
                pd.DataFrame({
                    "scope": scope,
                    "protocol": "Oracle_Test_Prevalence",
                    "fold": p,
                    "patient": p,
                    "sample_index": test,
                    "label": y[test],
                    "probability": y[test].mean()
                })
            )

    pred = pd.concat(
        pooled_records, ignore_index=True
    )

    assert not pred.duplicated(
        ["scope", "protocol", "sample_index"]
    ).any()

    for keys, part in pred.groupby(
        ["scope", "protocol", "patient"]
    ):

        scope, protocol, patient = keys

        records.append({
            "scope": scope,
            "protocol": protocol,
            "patient": patient,
            **metrics(
                part["label"],
                part["probability"]
            )
        })

    patient_df = pd.DataFrame(records)

    pooled = []

    for keys, part in pred.groupby(
        ["scope", "protocol"]
    ):

        pooled.append({
            "scope": keys[0],
            "protocol": keys[1],
            **metrics(
                part["label"],
                part["probability"]
            )
        })

    macro = (
        patient_df.groupby(
            ["scope", "protocol"]
        )
        .mean(numeric_only=True)
        .reset_index()
    )

    save(patient_df, "patient_metrics.csv")
    save(pd.DataFrame(pooled), "pooled_metrics.csv")
    save(macro, "patient_macro_metrics.csv")

    pred.to_csv(
        OUT / "all_predictions.csv.gz",
        index=False,
        compression="gzip"
    )

    finish(
        patients=14,
        scopes=2,
        protocols=4,
        patient_records=len(patient_df),
        prediction_records=len(pred),
        oracle_is_diagnostic_only=True
    )


# ==========================================================
# B5-E: Within/between-patient AUC decomposition
# ==========================================================

def pair_auc(positive_scores, negative_scores):

    pos = np.asarray(positive_scores)
    neg = np.sort(
        np.asarray(negative_scores)
    )

    if len(pos) == 0 or len(neg) == 0:
        return 0.0, 0

    left = np.searchsorted(
        neg, pos, side="left"
    )

    right = np.searchsorted(
        neg, pos, side="right"
    )

    credit = (
        left + 0.5 * (right - left)
    ).sum()

    pairs = int(len(pos) * len(neg))

    return float(credit), pairs


def run_b5e():

    pred = load_predictions()

    records = []
    summary = []
    influence = []

    for protocol, part in pred.groupby(
        "protocol"
    ):

        patients = sorted(
            part["patient"].unique()
        )

        within_credit = 0.0
        within_pairs = 0
        between_credit = 0.0
        between_pairs = 0

        for p in patients:

            pos = part.loc[
                (part["patient"] == p)
                & (part["label"] == 1),
                "probability"
            ].to_numpy()

            for q in patients:

                neg = part.loc[
                    (part["patient"] == q)
                    & (part["label"] == 0),
                    "probability"
                ].to_numpy()

                credit, pairs = pair_auc(
                    pos, neg
                )

                records.append({
                    "protocol": protocol,
                    "positive_patient": p,
                    "negative_patient": q,
                    "pair_type": (
                        "Within"
                        if p == q else "Between"
                    ),
                    "pairs": pairs,
                    "concordance_credit": credit,
                    "pair_auc": (
                        credit / pairs
                        if pairs else np.nan
                    )
                })

                if p == q:

                    within_credit += credit
                    within_pairs += pairs

                else:

                    between_credit += credit
                    between_pairs += pairs

        total_pairs = (
            within_pairs + between_pairs
        )

        reconstructed = (
            within_credit + between_credit
        ) / total_pairs

        observed = roc_auc_score(
            part["label"],
            part["probability"]
        )

        assert np.isclose(
            reconstructed,
            observed,
            atol=1e-12,
            rtol=0
        )

        patient_auc = []

        for p, group in part.groupby(
            "patient"
        ):

            patient_auc.append(
                roc_auc_score(
                    group["label"],
                    group["probability"]
                )
            )

            remain = part[
                part["patient"] != p
            ]

            removed_auc = roc_auc_score(
                remain["label"],
                remain["probability"]
            )

            influence.append({
                "protocol": protocol,
                "removed_patient": p,
                "full_pooled_auc": observed,
                "remaining_pooled_auc": removed_auc,
                "auc_change": (
                    removed_auc - observed
                )
            })

        summary.append({
            "protocol": protocol,
            "patient_macro_auc": np.mean(
                patient_auc
            ),
            "within_patient_pair_auc": (
                within_credit / within_pairs
            ),
            "between_patient_pair_auc": (
                between_credit / between_pairs
            ),
            "within_pair_fraction": (
                within_pairs / total_pairs
            ),
            "between_pair_fraction": (
                between_pairs / total_pairs
            ),
            "pooled_auc": observed,
            "reconstructed_auc": reconstructed,
            "reconstruction_error": abs(
                observed - reconstructed
            )
        })

    save(
        pd.DataFrame(records),
        "patient_pair_auc.csv"
    )

    save(
        pd.DataFrame(summary),
        "auc_decomposition_summary.csv"
    )

    save(
        pd.DataFrame(influence),
        "leave_one_patient_out_influence.csv"
    )

    finish(
        protocols=15,
        patient_pair_records=len(records),
        influence_records=len(influence),
        exact_auc_reconstruction=True,
        cross_fold_score_comparability_assumed=False
    )


# ==========================================================
# B5-F: Normalization and patient identity
# ==========================================================

def run_b5f():

    X, y, g, patients, indices, suffix = (
        load_data()
    )

    encoder = LabelEncoder()

    identity = encoder.fit_transform(g)

    protocols = [
        "F0_Raw",
        "F1_Training_Standard",
        "F2_Training_Robust",
        "F3_Full_Patient",
        "F4_Prefix_300",
        "F5_Prefix_600",
        "F6_Rolling_600",
        "F7_Rolling_600_Purge_60"
    ]

    representations = {
        "F0_Raw": X
    }

    # Patient-specific transformations.
    # Full-patient scaling is noncausal.

    for protocol in protocols[3:]:

        Z = np.full_like(X, np.nan)

        for p in patients:

            idx = indices[p]
            values = X[idx]

            if protocol == "F3_Full_Patient":

                Z[idx] = (
                    StandardScaler()
                    .fit_transform(values)
                )

            elif protocol.startswith(
                "F4_Prefix"
            ) or protocol.startswith(
                "F5_Prefix"
            ):

                n = (
                    300
                    if protocol.startswith("F4")
                    else 600
                )

                scaler = StandardScaler()

                scaler.fit(values[:n])

                Z[idx] = scaler.transform(
                    values
                )

            else:

                gap = (
                    60
                    if protocol.startswith("F7")
                    else 0
                )

                frame = pd.DataFrame(values)

                history = frame.shift(
                    gap + 1
                ).rolling(
                    600, min_periods=600
                )

                mean = history.mean().to_numpy()

                sd = history.std(
                    ddof=0
                ).to_numpy()

                sd[sd < 1e-12] = 1.0

                Z[idx] = (
                    values - mean
                ) / sd

        assert np.isfinite(
            Z[suffix]
        ).all()

        representations[protocol] = Z

    blocks = {
        p: np.array_split(
            indices[p][660:],
            N_SPLITS
        )
        for p in patients
    }

    records = []
    predictions = []
    split_audit = []

    config = {
        "objective": "multiclass",
        "num_class": 14,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "random_state": SEED,
        "n_jobs": 4,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1
    }

    (OUT / "model_configuration.json").write_text(
        json.dumps(config, indent=2)
    )

    for fold in range(N_SPLITS):

        train_parts = []
        test_parts = []

        for p in patients:

            local = indices[p][660:]
            test = blocks[p][fold]

            positions = np.flatnonzero(
                np.isin(local, test)
            )

            keep = np.ones(
                len(local), dtype=bool
            )

            lo = max(
                0, positions[0] - PURGE
            )

            hi = min(
                len(local),
                positions[-1] + PURGE + 1
            )

            keep[lo:hi] = False

            train = local[keep]

            assert len(train) > 0

            train_pos = np.flatnonzero(keep)

            min_distance = min(
                abs(train_pos - positions[0]).min(),
                abs(train_pos - positions[-1]).min()
            )

            assert min_distance > PURGE

            train_parts.append(train)
            test_parts.append(test)

            split_audit.append({
                "fold": fold + 1,
                "patient": p,
                "train_windows": len(train),
                "test_windows": len(test),
                "minimum_position_distance": (
                    int(min_distance)
                )
            })

        train = np.concatenate(train_parts)
        test = np.concatenate(test_parts)

        assert not np.intersect1d(
            train, test
        ).size

        for protocol in protocols:

            if protocol == "F1_Training_Standard":

                scaler = StandardScaler()

                Xtr = scaler.fit_transform(
                    X[train]
                )

                Xte = scaler.transform(X[test])

            elif protocol == "F2_Training_Robust":

                scaler = RobustScaler()

                Xtr = scaler.fit_transform(
                    X[train]
                )

                Xte = scaler.transform(X[test])

            else:

                Z = representations[protocol]

                Xtr = Z[train]
                Xte = Z[test]

            assert np.isfinite(Xtr).all()
            assert np.isfinite(Xte).all()

            model = LGBMClassifier(**config)

            model.fit(
                Xtr, identity[train]
            )

            prob = model.predict_proba(Xte)

            pred = model.classes_[
                np.argmax(prob, axis=1)
            ]

            top3 = model.classes_[
                np.argsort(prob, axis=1)[:, -3:]
            ]

            actual = identity[test]

            top3_correct = (
                top3 == actual[:, None]
            ).any(axis=1)

            records.append({
                "protocol": protocol,
                "fold": fold + 1,
                "test_windows": len(test),
                "accuracy": accuracy_score(
                    actual, pred
                ),
                "balanced_accuracy": (
                    balanced_accuracy_score(
                        actual, pred
                    )
                ),
                "macro_f1": f1_score(
                    actual,
                    pred,
                    average="macro"
                ),
                "mcc": matthews_corrcoef(
                    actual, pred
                ),
                "top3_accuracy": (
                    top3_correct.mean()
                )
            })

            predictions.append(
                pd.DataFrame({
                    "protocol": protocol,
                    "fold": fold + 1,
                    "sample_index": test,
                    "patient": g[test],
                    "predicted_patient": (
                        encoder.inverse_transform(
                            pred
                        )
                    ),
                    "correct": actual == pred,
                    "top3_correct": top3_correct
                })
            )

            print(
                f"Completed {len(records)}/40",
                protocol,
                "fold", fold + 1,
                "accuracy",
                round(records[-1]["accuracy"], 6),
                flush=True
            )

            pd.DataFrame(records).to_csv(
                OUT / "checkpoint.csv",
                index=False
            )

    assert len(records) == 40

    pred = pd.concat(
        predictions, ignore_index=True
    )

    assert len(pred) == 8 * len(suffix)

    assert not pred.duplicated(
        ["protocol", "sample_index"]
    ).any()

    for protocol, part in pred.groupby(
        "protocol"
    ):

        assert np.array_equal(
            np.sort(part["sample_index"]),
            suffix
        )

    pooled = []

    for protocol, part in pred.groupby(
        "protocol"
    ):

        actual = part["patient"]
        predicted = part["predicted_patient"]

        pooled.append({
            "protocol": protocol,
            "accuracy": accuracy_score(
                actual, predicted
            ),
            "balanced_accuracy": (
                balanced_accuracy_score(
                    actual, predicted
                )
            ),
            "macro_f1": f1_score(
                actual,
                predicted,
                average="macro"
            ),
            "mcc": matthews_corrcoef(
                actual, predicted
            ),
            "top3_accuracy": (
                part["top3_correct"].mean()
            )
        })

    patient = (
        pred.groupby(
            ["protocol", "patient"],
            as_index=False
        )
        .agg(
            windows=("correct", "size"),
            identity_recall=("correct", "mean"),
            top3_recall=("top3_correct", "mean")
        )
    )

    save(
        pd.DataFrame(records),
        "fold_metrics.csv"
    )

    save(
        pd.DataFrame(pooled),
        "pooled_identity_metrics.csv"
    )

    save(patient, "patient_identity_metrics.csv")

    save(
        pd.DataFrame(split_audit),
        "split_audit.csv"
    )

    pred.to_csv(
        OUT / "all_predictions.csv.gz",
        index=False,
        compression="gzip"
    )

    finish(
        models=40,
        protocols=8,
        patients=14,
        prediction_records=len(pred),
        common_suffix_windows=len(suffix),
        full_patient_scaling_noncausal=True,
        rolling_history_may_cross_cv_blocks=True,
        task="Known-patient identity diagnostic"
    )


# ==========================================================
# B5-G: Patient-level association analysis
# ==========================================================

def run_b5g():

    for stage in ["B5D", "B5E", "B5F"]:

        status = json.loads(
            (
                RESULTS
                / NAMES[stage]
                / "summary.json"
            ).read_text()
        )

        assert status["status"] == "PASS"

    X, y, g, patients, indices, suffix = (
        load_data()
    )

    pred = load_predictions()

    identity = pd.read_csv(
        RESULTS
        / NAMES["B5F"]
        / "patient_identity_metrics.csv"
    )

    records = []

    for p in patients:

        test = suffix[g[suffix] == p]
        train = suffix[g[suffix] != p]

        prevalence = y[test].mean()
        train_prevalence = y[train].mean()

        mu = X[train].mean(axis=0)
        sd = X[train].std(axis=0)

        sd[sd < 1e-12] = 1.0

        distance = np.sqrt(
            np.mean(
                (
                    (X[test].mean(axis=0) - mu)
                    / sd
                ) ** 2
            )
        )

        for protocol, part in pred[
            pred["patient"] == p
        ].groupby("protocol"):

            row = {
                "patient": p,
                "protocol": protocol,
                "test_prevalence": prevalence,
                "train_prevalence": train_prevalence,
                "absolute_prevalence_shift": abs(
                    prevalence - train_prevalence
                ),
                "standardized_mean_distance": distance,
                **metrics(
                    part["label"],
                    part["probability"]
                )
            }

            for _, ir in identity[
                identity["patient"] == p
            ].iterrows():

                row[
                    ir["protocol"] + "_recall"
                ] = ir["identity_recall"]

            records.append(row)

    df = pd.DataFrame(records)

    assert len(df) == 15 * 14

    correlations = []

    variables = [
        "test_prevalence",
        "absolute_prevalence_shift",
        "standardized_mean_distance",
        "F0_Raw_recall",
        "F3_Full_Patient_recall",
        "F5_Prefix_600_recall",
        "F6_Rolling_600_recall"
    ]

    for protocol, part in df.groupby(
        "protocol"
    ):

        for variable in variables:

            for metric in [
                "roc_auc",
                "average_precision",
                "f1",
                "brier_score"
            ]:

                valid = part[
                    [variable, metric]
                ].dropna()

                if (
                    valid[variable].nunique() < 2
                    or valid[metric].nunique() < 2
                ):

                    rho = np.nan

                else:

                    rho = spearmanr(
                        valid[variable],
                        valid[metric]
                    ).statistic

                correlations.append({
                    "protocol": protocol,
                    "variable": variable,
                    "metric": metric,
                    "patients": len(valid),
                    "spearman_rho": rho,
                    "interpretation": "Exploratory"
                })

    corr = pd.DataFrame(correlations)

    corr["absolute_rho"] = (
        corr["spearman_rho"].abs()
    )

    save(df, "patient_evidence.csv")

    save(
        corr,
        "exploratory_associations.csv"
    )

    save(
        corr.nlargest(30, "absolute_rho"),
        "top30_exploratory_associations.csv"
    )

    finish(
        patients=14,
        protocols=15,
        patient_records=len(df),
        correlation_records=len(corr),
        inferential_significance_claimed=False,
        causal_relationship_claimed=False
    )


# ==========================================================
# B6: Integrated report
# ==========================================================

def run_b6():

    summaries = []

    for stage in [
        "B5D", "B5E", "B5F", "B5G"
    ]:

        path = (
            RESULTS
            / NAMES[stage]
            / "summary.json"
        )

        status = json.loads(
            path.read_text()
        )

        assert status["status"] == "PASS"

        summaries.append(status)

    tables = [
        (
            "Prevalence baselines",
            NAMES["B5D"],
            "pooled_metrics.csv"
        ),
        (
            "AUC decomposition",
            NAMES["B5E"],
            "auc_decomposition_summary.csv"
        ),
        (
            "Identity classification",
            NAMES["B5F"],
            "pooled_identity_metrics.csv"
        ),
        (
            "Exploratory associations",
            NAMES["B5G"],
            "top30_exploratory_associations.csv"
        ),
        (
            "Feature variance",
            "E03_B5C_feature_variance",
            "variance_descriptive_summary.csv"
        ),
        (
            "Normalization comparison",
            "E03_B2_normalization_comparison",
            "patient_macro_metrics.csv"
        ),
        (
            "Patient calibration",
            "E03_B3_patient_calibration",
            "patient_macro_metrics.csv"
        ),
        (
            "Rolling normalization",
            "E03_B4_rolling_normalization",
            "combined_macro_metrics.csv"
        )
    ]

    lines = [
        "# E03-B Integrated Experimental Report",
        "",
        "## Batch completion",
        ""
    ]

    for status in summaries:

        lines.append(
            "- " + status["stage"] + ": PASS"
        )

    for title, folder, filename in tables:

        source = RESULTS / folder / filename

        assert source.is_file(), str(source)

        df = pd.read_csv(source)

        lines.extend([
            "",
            "## " + title,
            "",
            "```text",
            df.to_string(index=False),
            "```"
        ])

    lines.extend([
        "",
        "## Methodological limitations",
        "",
        "- Patient identity is confounded with recording identity.",
        "- Patient-level sample size is 14.",
        "- Overlapping EEG windows are not independent observations.",
        "- Full-patient normalization is noncausal.",
        "- Oracle prevalence is not a deployable baseline.",
        "- Pooled AUC may compare differently calibrated LOSO scores.",
        "- Feature associations are exploratory, not causal.",
        "- Feature-to-channel mapping remains unverified.",
        "- Sample-index to timestamp mapping remains unverified.",
        "- Rolling identity representations may share historical",
        "  context across cross-validation block boundaries.",
        "- No clinical deployment claim is supported."
    ])

    report = OUT / "E03_B6_report.md"

    report.write_text(
        "\n".join(lines) + "\n"
    )

    # Collect aggregate results only.
    # No raw EEG or window-level prediction files.

    selected = [report]

    for _, folder, filename in tables:

        selected.append(
            RESULTS / folder / filename
        )

    for stage in [
        "B5D", "B5E", "B5F", "B5G"
    ]:

        selected.append(
            RESULTS
            / NAMES[stage]
            / "summary.json"
        )

    manifest = []

    for path in selected:

        manifest.append({
            "file": str(
                path.relative_to(ROOT)
            ),
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        })

    manifest_path = OUT / "manifest.csv"

    pd.DataFrame(manifest).to_csv(
        manifest_path, index=False
    )

    archive = OUT / "E03_B6_results.tar.gz"

    with tarfile.open(
        archive, "w:gz"
    ) as tar:

        for path in selected + [manifest_path]:

            tar.add(
                path,
                arcname=str(
                    path.relative_to(ROOT)
                )
            )

    print(report.read_text())

    finish(
        completed_stages=4,
        report_tables=len(tables),
        archived_files=len(selected) + 1,
        archive=str(archive),
        raw_eeg_included=False,
        window_predictions_included=False
    )


RUNNERS = {
    "B5D": run_b5d,
    "B5E": run_b5e,
    "B5F": run_b5f,
    "B5G": run_b5g,
    "B6": run_b6
}

RUNNERS[STAGE]()
