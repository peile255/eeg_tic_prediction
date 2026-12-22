from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path.home() / "eeg_tic_prediction"

D1 = ROOT / "results/E02_D1_heldout_prediction"
D2 = ROOT / "results/E02_D2_normalization_sensitivity"
D2D = D2 / "threshold_sensitivity"
C6 = ROOT / "results/E02_C6_oof_recovery"

OUT = D2 / "generalization_failure"
OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("=" * 75)
print("E02-D2e GENERALIZATION FAILURE ANALYSIS")
print("=" * 75)

summary = json.loads(
    (D2D / "threshold_sensitivity_summary.json").read_text()
)

assert summary["status"] == "PASS"

ranking = pd.read_csv(
    D2D / "threshold_independent_metrics.csv"
)

oracle = pd.read_csv(
    D2D / "patient_oracle_thresholds.csv"
)

baseline = pd.read_csv(
    D2D / "historical_threshold_baselines.csv"
)

common = pd.read_csv(
    D2D / "common_oracle_thresholds.csv"
)

operating = pd.read_csv(
    D2D / "false_positive_constrained_operating_points.csv"
)

assert len(ranking) == 98
assert len(oracle) == 294
assert len(baseline) == 196
assert len(common) == 42
assert len(operating) == 28

KEYS = ["normalization_protocol", "patient"]

assert not ranking.duplicated(KEYS).any()

# --------------------------------------------------
# A. Trivial prediction baselines
# --------------------------------------------------

ranking["always_negative_accuracy"] = (
    1 - ranking["positive_rate"]
)

ranking["always_negative_f1"] = 0.0

ranking["always_positive_accuracy"] = (
    ranking["positive_rate"]
)

ranking["always_positive_f1"] = (
    2 * ranking["positive_rate"]
    / (1 + ranking["positive_rate"])
)

ranking["random_roc_auc"] = 0.5

ranking["constant_score_ap"] = (
    ranking["positive_rate"]
)

ranking["roc_auc_gain"] = (
    ranking["roc_auc"] - 0.5
)

ranking["ap_gain"] = (
    ranking["average_precision"]
    - ranking["positive_rate"]
)

ranking["ap_lift"] = (
    ranking["average_precision"]
    / ranking["positive_rate"]
)

ranking.to_csv(
    OUT / "patient_trivial_baselines.csv",
    index=False
)

# --------------------------------------------------
# B. Patient-specific oracle improvement
# --------------------------------------------------

f1_oracle = oracle.loc[
    oracle["optimization_metric"] == "f1",
    KEYS + [
        "threshold", "f1", "precision",
        "recall", "specificity", "mcc",
        "balanced_accuracy"
    ]
].copy()

f1_oracle = f1_oracle.rename(
    columns={
        col: f"oracle_{col}"
        for col in f1_oracle.columns
        if col not in KEYS
    }
)

audit = ranking.merge(
    f1_oracle,
    on=KEYS,
    validate="one_to_one"
)

audit["oracle_f1_gain"] = (
    audit["oracle_f1"]
    - audit["always_positive_f1"]
)

audit["oracle_f1_relative_gain"] = (
    audit["oracle_f1_gain"]
    / audit["always_positive_f1"]
)

audit["oracle_fpr"] = (
    1 - audit["oracle_specificity"]
)

audit["oracle_improves_baseline"] = (
    audit["oracle_f1_gain"] > 1e-10
)

assert len(audit) == 98
assert (audit["oracle_f1_gain"] >= -1e-10).all()

audit.to_csv(
    OUT / "patient_oracle_baseline_comparison.csv",
    index=False
)

metrics = [
    "positive_rate",
    "roc_auc",
    "roc_auc_gain",
    "average_precision",
    "ap_gain",
    "ap_lift",
    "always_positive_f1",
    "oracle_f1",
    "oracle_f1_gain",
    "oracle_f1_relative_gain",
    "oracle_precision",
    "oracle_recall",
    "oracle_specificity",
    "oracle_fpr",
    "oracle_mcc",
    "oracle_balanced_accuracy"
]

macro = audit.groupby(
    "normalization_protocol"
)[metrics].mean().reset_index()

macro.to_csv(
    OUT / "oracle_baseline_macro_summary.csv",
    index=False
)

print("\n========== ORACLE BASELINE COMPARISON ==========")

print(
    macro[
        [
            "normalization_protocol",
            "roc_auc",
            "average_precision",
            "positive_rate",
            "always_positive_f1",
            "oracle_f1",
            "oracle_f1_gain",
            "oracle_mcc"
        ]
    ].round(6).to_string(index=False)
)

# --------------------------------------------------
# C. Patient-level prevalence associations
# --------------------------------------------------

correlations = []

def add_correlation(protocol, name, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if (
        len(x) < 3
        or np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        rho = np.nan
        p = np.nan
    else:
        rho, p = spearmanr(x, y)

    correlations.append({
        "normalization_protocol": protocol,
        "association": name,
        "n_patients": len(x),
        "spearman_rho": rho,
        "p_value": p
    })

for protocol, sub in audit.groupby(
    "normalization_protocol"
):
    for target in [
        "oracle_f1",
        "oracle_f1_gain",
        "roc_auc",
        "average_precision",
        "ap_gain"
    ]:
        add_correlation(
            protocol,
            f"Prevalence_vs_{target}",
            sub["positive_rate"],
            sub[target]
        )

# --------------------------------------------------
# D. Distribution shift associations
# --------------------------------------------------

required = {
    "patient",
    "normalization_protocol",
    "outside_training_range_rate",
    "mean_probability"
}

distribution = None
distribution_source = None

for path in sorted(D2.glob("*.csv")):
    columns = set(
        pd.read_csv(path, nrows=0).columns
    )

    if required.issubset(columns):
        candidate = pd.read_csv(path)

        if (
            len(candidate) == 84
            and not candidate.duplicated(KEYS).any()
        ):
            distribution = candidate
            distribution_source = path.name
            break

if distribution is None:
    raise RuntimeError(
        "Patient-level distribution audit not found. "
        "Inspect E02-D2c output filenames and columns."
    )

assert distribution["patient"].nunique() == 14

distribution = distribution.merge(
    audit,
    on=KEYS,
    validate="one_to_one",
    suffixes=("", "_ranking")
)

assert len(distribution) == 84

distribution.to_csv(
    OUT / "distribution_generalization_comparison.csv",
    index=False
)

for protocol, sub in distribution.groupby(
    "normalization_protocol"
):
    add_correlation(
        protocol,
        "Distribution_Shift_vs_Mean_Probability",
        sub["outside_training_range_rate"],
        sub["mean_probability"]
    )

    add_correlation(
        protocol,
        "Distribution_Shift_vs_ROC_AUC",
        sub["outside_training_range_rate"],
        sub["roc_auc"]
    )

    add_correlation(
        protocol,
        "Distribution_Shift_vs_AP_Gain",
        sub["outside_training_range_rate"],
        sub["ap_gain"]
    )

    add_correlation(
        protocol,
        "Distribution_Shift_vs_Oracle_F1_Gain",
        sub["outside_training_range_rate"],
        sub["oracle_f1_gain"]
    )

corr = pd.DataFrame(correlations)

corr["p_value_holm"] = np.nan
corr["significant_holm_0_05"] = False

valid = corr["p_value"].notna()

if valid.any():
    reject, adjusted, _, _ = multipletests(
        corr.loc[valid, "p_value"],
        alpha=0.05,
        method="holm"
    )

    corr.loc[valid, "p_value_holm"] = adjusted
    corr.loc[
        valid, "significant_holm_0_05"
    ] = reject

corr.to_csv(
    OUT / "exploratory_patient_correlations.csv",
    index=False
)

print("\n========== EXPLORATORY ASSOCIATIONS ==========")

print(
    corr.round(6).to_string(index=False)
)

# --------------------------------------------------
# E. Historical OOF versus LOSO
# --------------------------------------------------

comparison = pd.read_csv(
    D1 / "oof_loso_comparison.csv"
)

assert not comparison.empty

comparison.to_csv(
    OUT / "historical_oof_loso_comparison.csv",
    index=False
)

print("\n========== HISTORICAL GENERALIZATION GAP ==========")

print(
    comparison.round(6).to_string(index=False)
)

# --------------------------------------------------
# F. Common-threshold and FPR summaries
# --------------------------------------------------

common.to_csv(
    OUT / "common_threshold_failure_summary.csv",
    index=False
)

operating.to_csv(
    OUT / "false_positive_failure_summary.csv",
    index=False
)

# --------------------------------------------------
# G. Evidence register
# --------------------------------------------------

evidence = pd.DataFrame([
    {
        "evidence_id": "EV01",
        "finding": "Historical model recovery",
        "status": "Confirmed",
        "source": "E02-C5"
    },
    {
        "evidence_id": "EV02",
        "finding": "Historical outer patient separation",
        "status": "Confirmed",
        "source": "E02-C1"
    },
    {
        "evidence_id": "EV03",
        "finding": "Near-perfect internal OOF performance",
        "status": "Confirmed",
        "source": "E02-C6"
    },
    {
        "evidence_id": "EV04",
        "finding": "Poor reconstructed held-out performance",
        "status": "Confirmed",
        "source": "E02-D1"
    },
    {
        "evidence_id": "EV05",
        "finding": "Normalization sensitivity",
        "status": "Confirmed",
        "source": "E02-D2b"
    },
    {
        "evidence_id": "EV06",
        "finding": "Short-prefix variance reduction",
        "status": "Confirmed",
        "source": "E02-D2c"
    },
    {
        "evidence_id": "EV07",
        "finding": "Limited threshold-based recovery",
        "status": "Confirmed",
        "source": "E02-D2d"
    },
    {
        "evidence_id": "EV08",
        "finding": "Temporal leakage in historical inner CV",
        "status": "Unverified",
        "source": "E03-A"
    },
    {
        "evidence_id": "EV09",
        "finding": "Cross-platform numerical equivalence",
        "status": "Unverified",
        "source": "Independent platform replay"
    },
    {
        "evidence_id": "EV10",
        "finding": "Clinical annotation and label alignment",
        "status": "Partially verified",
        "source": "E01 and E03-C"
    }
])

evidence.to_csv(
    OUT / "generalization_evidence_register.csv",
    index=False
)

result = {
    "patients": 14,
    "evaluation_protocols": 7,
    "patient_baseline_records": len(ranking),
    "oracle_comparison_records": len(audit),
    "distribution_comparison_records": len(distribution),
    "distribution_source": distribution_source,
    "correlation_records": len(corr),
    "valid_correlation_tests": int(valid.sum()),
    "holm_significant_associations": int(
        corr["significant_holm_0_05"].sum()
    ),
    "evidence_records": len(evidence),
    "model_retraining": False,
    "model_inference_repeated": False,
    "analysis_type": "Retrospective_Exploratory",
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "generalization_failure_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(result, indent=2))

print("E02-D2e GENERALIZATION FAILURE ANALYSIS COMPLETED")
