from pathlib import Path
import os
import json
import warnings
import numpy as np
import pandas as pd

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path.home() / "eeg_tic_prediction"
SOURCE = ROOT / "results/Batch04A"
OUT = ROOT / "results/Batch04B"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260810
N_BOOT = 10000

METRICS = [
    "roc_auc",
    "average_precision",
    "ap_gain",
    "ap_lift",
    "normalized_ap",
    "f1",
    "recall",
    "precision",
    "specificity",
    "brier_score",
]

KEYS = ["model", "calibration", "threshold_rule"]

BASE_MODEL = "LightGBM_Raw"
BASE_CAL = "Uncalibrated"
BASE_THRESHOLD = "Fixed_050"

status = {}
notes = []
tests = []


def save(df, filename):
    path = OUT / filename
    df.to_csv(path, index=False)
    print(f"SAVED: {filename} | rows={len(df)}", flush=True)


def mark(task, state="PASS", **kwargs):
    status[task] = {"status": state, **kwargs}
    print(f"{task}: {state} {kwargs}", flush=True)


def bootstrap_ci(values, seed=SEED):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    idx = rng.integers(
        0, len(values), size=(N_BOOT, len(values))
    )
    means = values[idx].mean(axis=1)

    return tuple(np.quantile(means, [0.025, 0.975]))


def paired_result(a, b, family, comparison, metric):
    pair = pd.concat(
        [a.rename("a"), b.rename("b")], axis=1,
        join="inner"
    ).dropna()

    d = (pair["a"] - pair["b"]).to_numpy(dtype=float)
    d = d[np.isfinite(d)]

    if len(d) < 2:
        return

    if np.all(d == 0):
        p = 1.0
    else:
        p = float(
            wilcoxon(
                d,
                alternative="two-sided",
                zero_method="wilcox"
            ).pvalue
        )

    low, high = bootstrap_ci(d)

    tests.append({
        "family": family,
        "comparison": comparison,
        "metric": metric,
        "patients": len(d),
        "mean_difference": float(np.mean(d)),
        "median_difference": float(np.median(d)),
        "ci_lower": low,
        "ci_upper": high,
        "p_raw": p,
    })


print("========== INPUT VALIDATION ==========", flush=True)

df = pd.read_csv(SOURCE / "all_patient_metrics.csv")
macro = pd.read_csv(SOURCE / "patient_macro_metrics.csv")

patient_col = next(
    (
        c for c in ["patient", "patient_id", "heldout_patient"]
        if c in df.columns
    ),
    None
)

if patient_col is None:
    raise RuntimeError(
        f"Patient column not found: {df.columns.tolist()}"
    )

df = df.rename(columns={patient_col: "patient"})
df["patient"] = df["patient"].astype(str)

required = set(KEYS + METRICS + ["patient"])

if not required.issubset(df.columns):
    raise RuntimeError(
        f"Missing columns: {required - set(df.columns)}"
    )

assert len(df) == 6240
assert df["patient"].nunique() == 52
assert len(df[KEYS].drop_duplicates()) == 120
assert not df.duplicated(KEYS + ["patient"]).any()

group_sizes = df.groupby(KEYS)["patient"].nunique()
assert group_sizes.eq(52).all()

print(f"Patient metric records: {len(df)}")
print(f"Patients: {df.patient.nunique()}")
print(f"Configurations: {len(group_sizes)}")
print(f"Columns: {df.columns.tolist()}", flush=True)


# ==========================================================
# B04B-01: Bootstrap confidence intervals
# ==========================================================

print("========== B04B-01 ==========", flush=True)

ci = pd.read_csv(SOURCE / "bootstrap_ci.csv")
save(ci, "B04B_01_bootstrap_ci.csv")

mark("B04B-01", records=len(ci))


# ==========================================================
# B04B-02: Calibration comparison
# ==========================================================

print("========== B04B-02 ==========", flush=True)

fixed = df[df.threshold_rule == BASE_THRESHOLD]

for model, g in fixed.groupby("model"):
    base = g[g.calibration == BASE_CAL].set_index("patient")

    for calibration in ["Platt", "Isotonic"]:
        alt = g[g.calibration == calibration].set_index(
            "patient"
        )

        for metric in [
            "roc_auc",
            "average_precision",
            "normalized_ap",
            "brier_score"
        ]:
            paired_result(
                alt[metric],
                base[metric],
                "Calibration",
                f"{model}:{calibration}-Uncalibrated",
                metric
            )

calibration_table = macro[
    macro.threshold_rule == BASE_THRESHOLD
].copy()

save(
    calibration_table,
    "B04B_02_calibration_summary.csv"
)

mark("B04B-02", comparisons=64)


# ==========================================================
# B04B-03: Threshold comparison
# ==========================================================

print("========== B04B-03 ==========", flush=True)

for (model, cal), g in df.groupby(["model", "calibration"]):
    base = g[g.threshold_rule == BASE_THRESHOLD].set_index(
        "patient"
    )

    for rule in sorted(g.threshold_rule.unique()):
        if rule == BASE_THRESHOLD:
            continue

        alt = g[g.threshold_rule == rule].set_index("patient")

        for metric in [
            "f1", "recall", "precision", "specificity"
        ]:
            paired_result(
                alt[metric],
                base[metric],
                "Threshold",
                f"{model}:{cal}:{rule}-Fixed_050",
                metric
            )

threshold_table = macro.copy()
threshold_table["false_positive_rate"] = (
    1 - threshold_table["specificity"]
)

save(
    threshold_table,
    "B04B_03_threshold_tradeoffs.csv"
)

mark("B04B-03", configurations=len(threshold_table))


# ==========================================================
# B04B-04: Prevalence-adjusted discrimination
# ==========================================================

print("========== B04B-04 ==========", flush=True)

# Threshold-independent metrics are evaluated only once
# per model and calibration combination.

for (model, cal), g in fixed.groupby(
    ["model", "calibration"]
):
    g = g.set_index("patient")

    for metric, reference in [
        ("roc_auc", 0.5),
        ("ap_gain", 0.0),
        ("normalized_ap", 0.0)
    ]:
        baseline = pd.Series(reference, index=g.index)

        paired_result(
            g[metric],
            baseline,
            "ChanceReference",
            f"{model}:{cal}",
            metric
        )

adjusted = macro[
    macro.threshold_rule == BASE_THRESHOLD
][[
    "model", "calibration", "roc_auc",
    "average_precision", "ap_gain",
    "ap_lift", "normalized_ap"
]].copy()

adjusted = adjusted.sort_values(
    "normalized_ap", ascending=False
)

save(adjusted, "B04B_04_prevalence_adjusted.csv")

mark("B04B-04", configurations=len(adjusted))


# ==========================================================
# B04B-05: Paired prediction target comparison
# ==========================================================

print("========== B04B-05 ==========", flush=True)

batch03 = pd.read_csv(
    ROOT / "results/Batch03/all_patient_metrics.csv"
)

print(
    "Batch03 columns:",
    batch03.columns.tolist(),
    flush=True
)

target_summary = pd.read_csv(
    SOURCE / "paired_target_adjusted_ap.csv"
)

save(
    target_summary,
    "B04B_05_target_descriptive_summary.csv"
)

# Identify target configurations from metadata columns.
# Never infer target identity from metric values.

target1 = pd.Series(False, index=batch03.index)
target20 = pd.Series(False, index=batch03.index)

import re

for c in batch03.select_dtypes(
    include=["object", "string"]
).columns:
    text = batch03[c].astype(str).str.lower()

    target1 |= text.str.contains(
        r"(?:target|horizon)[_\s-]*1(?:s)?(?:$|[^0-9])",
        regex=True
    )

    target20 |= text.str.contains(
        r"(?:target|horizon)[_\s-]*20(?:s)?(?:$|[^0-9])",
        regex=True
    )

pc = next(
    (
        c for c in [
            "patient", "patient_id", "heldout_patient"
        ] if c in batch03.columns
    ),
    None
)

a = batch03[target1 & ~target20].copy()
b = batch03[target20 & ~target1].copy()

print(f"Target 1 candidate rows: {len(a)}")
print(f"Target 20 candidate rows: {len(b)}")

if (
    pc is not None
    and len(a) == 18
    and len(b) == 18
    and a[pc].nunique() == 18
    and b[pc].nunique() == 18
    and set(a[pc]) == set(b[pc])
):
    a = a.set_index(pc)
    b = b.set_index(pc)

    for table in [a, b]:
        if {
            "average_precision", "prevalence"
        }.issubset(table.columns):
            table["ap_gain"] = (
                table.average_precision - table.prevalence
            )
            table["normalized_ap"] = (
                table.ap_gain / (1 - table.prevalence)
            )

    for metric in [
        "roc_auc", "average_precision", "ap_gain",
        "normalized_ap", "f1", "recall", "specificity"
    ]:
        if metric in a.columns and metric in b.columns:
            paired_result(
                b[metric],
                a[metric],
                "PredictionTarget",
                "Target20-Target1",
                metric
            )

    mark("B04B-05", paired_patients=18)

else:
    mark(
        "B04B-05",
        "REVIEW_REQUIRED",
        target1_candidates=len(a),
        target20_candidates=len(b)
    )
    notes.append(
        "Target comparison requires explicit configuration "
        "identification before paired inference."
    )


# ==========================================================
# B04B-06: Prevalence robustness
# ==========================================================

print("========== B04B-06 ==========", flush=True)

robustness = pd.read_csv(
    SOURCE / "prevalence_robustness.csv"
)

save(
    robustness,
    "B04B_06_prevalence_robustness.csv"
)

prevalence_col = next(
    (
        c for c in [
            "prevalence", "positive_rate",
            "positive_fraction"
        ] if c in df.columns
    ),
    None
)

if prevalence_col is not None:
    patient_prev = df.groupby("patient")[
        prevalence_col
    ].first()

    prev_counts = pd.DataFrame({
        "patient": patient_prev.index,
        "prevalence": patient_prev.values
    })

    # Explicit, non-overlapping descriptive groups.
    prev_counts["prevalence_group"] = pd.cut(
        prev_counts.prevalence,
        bins=[-1e-12, 0, 0.01, 0.05, 0.20, 1.0],
        labels=[
            "Zero", "Very_Low", "Low",
            "Moderate", "High"
        ],
        include_lowest=True
    )

    counts = (
        prev_counts.groupby(
            "prevalence_group", observed=False
        )
        .size()
        .rename("patients")
        .reset_index()
    )

    save(counts, "B04B_06_group_counts.csv")

mark("B04B-06", records=len(robustness))


# ==========================================================
# B04B-07: Feature stability
# ==========================================================

print("========== B04B-07 ==========", flush=True)

stability = pd.read_csv(
    SOURCE / "feature_stability.csv"
)

save(
    stability,
    "B04B_07_feature_stability.csv"
)

print(
    "Feature stability columns:",
    stability.columns.tolist(),
    flush=True
)

mark("B04B-07", records=len(stability))

notes.append(
    "Feature indices have no verified physiological "
    "channel or frequency-band mapping."
)


# ==========================================================
# B04B-08: Brier skill score
# ==========================================================

print("========== B04B-08 ==========", flush=True)

# Constant probability reference is estimated from
# outer-training patients only.
# No held-out prevalence is used as a prediction.

count_pairs = [
    ("n_positive", "n_samples"),
    ("positives", "samples"),
    ("positive_count", "n_windows"),
    ("positive_windows", "total_windows"),
    ("n_pos", "n"),
    ("n_pos", "n_samples"),
]

patient_data = df.groupby("patient").first()

if {"tp", "tn", "fp", "fn"}.issubset(df.columns):
    patient_data["reference_positive"] = (
        patient_data.tp + patient_data.fn
    )
    patient_data["reference_total"] = (
        patient_data.tp + patient_data.tn
        + patient_data.fp + patient_data.fn
    )
    count_cols = ("reference_positive", "reference_total")
else:
    count_cols = next(
        (
            (p, n) for p, n in count_pairs
            if p in patient_data.columns
            and n in patient_data.columns
        ),
        None
    )

if count_cols is not None:
    pcol, ncol = count_cols

    positive = patient_data[pcol].astype(float)
    total = patient_data[ncol].astype(float)

    if (
        positive.sum() == 38269
        and total.sum() == 564091
        and (total > 0).all()
    ):
        train_probability = (
            (positive.sum() - positive)
            / (total.sum() - total)
        )

        observed_prevalence = positive / total

        reference_brier = (
            observed_prevalence * (1-train_probability)**2
            + (1-observed_prevalence)*train_probability**2
        )

        ref = pd.DataFrame({
            "patient": patient_data.index,
            "train_probability": train_probability.values,
            "test_prevalence": observed_prevalence.values,
            "reference_brier": reference_brier.values
        })

        skill = fixed.merge(
            ref, on="patient", validate="many_to_one"
        )

        skill["brier_skill_score"] = (
            1 - skill.brier_score / skill.reference_brier
        )

        skill["brier_improvement"] = (
            skill.reference_brier - skill.brier_score
        )

        save(
            skill[[
                "patient", "model", "calibration",
                "train_probability", "test_prevalence",
                "reference_brier", "brier_score",
                "brier_skill_score", "brier_improvement"
            ]],
            "B04B_08_patient_brier_skill.csv"
        )

        skill_summary = (
            skill.groupby(["model", "calibration"])
            .agg(
                model_brier=("brier_score", "mean"),
                reference_brier=("reference_brier", "mean"),
                mean_patient_bss=("brier_skill_score", "mean"),
                median_patient_bss=("brier_skill_score", "median"),
                mean_brier_improvement=(
                    "brier_improvement", "mean"
                )
            )
            .reset_index()
        )

        skill_summary["macro_brier_skill"] = (
            1 - skill_summary.model_brier
            / skill_summary.reference_brier
        )

        save(
            skill_summary,
            "B04B_08_brier_skill_summary.csv"
        )

        for (model, cal), g in skill.groupby(
            ["model", "calibration"]
        ):
            g = g.set_index("patient")

            paired_result(
                g.reference_brier,
                g.brier_score,
                "BrierReference",
                f"{model}:{cal}",
                "brier_improvement"
            )

        mark("B04B-08", configurations=len(skill_summary))

    else:
        mark(
            "B04B-08",
            "REVIEW_REQUIRED",
            observed_samples=float(total.sum()),
            observed_positives=float(positive.sum())
        )
else:
    mark(
        "B04B-08",
        "REVIEW_REQUIRED",
        reason="Verified patient counts unavailable"
    )


# ==========================================================
# Multiple comparison correction
# ==========================================================

print("========== STATISTICAL CORRECTION ==========", flush=True)

stats = pd.DataFrame(tests)

stats["p_holm_family"] = np.nan

for family, g in stats.groupby("family"):
    valid = g.index[g.p_raw.notna()]

    if len(valid):
        stats.loc[valid, "p_holm_family"] = multipletests(
            stats.loc[valid, "p_raw"],
            method="holm"
        )[1]

stats["p_holm_global"] = np.nan
valid = stats.index[stats.p_raw.notna()]

stats.loc[valid, "p_holm_global"] = multipletests(
    stats.loc[valid, "p_raw"],
    method="holm"
)[1]

stats["significant_family"] = stats.p_holm_family < 0.05
stats["significant_global"] = stats.p_holm_global < 0.05

save(stats, "B04B_all_statistical_tests.csv")

test_summary = (
    stats.groupby("family")
    .agg(
        tests=("p_raw", "size"),
        significant_family=("significant_family", "sum"),
        significant_global=("significant_global", "sum")
    )
    .reset_index()
)

save(test_summary, "B04B_statistical_summary.csv")


# ==========================================================
# B04B-09: Publication figures and tables
# ==========================================================

print("========== B04B-09 ==========", flush=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150
})


def save_figure(fig, name):
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )
    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# Figure 1: Cross-patient discrimination

base = macro[
    (macro.calibration == BASE_CAL)
    & (macro.threshold_rule == BASE_THRESHOLD)
].sort_values("roc_auc")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(base.model, base.roc_auc, color="#4477AA")
ax.axvline(0.5, color="black", linestyle="--")
ax.set_xlim(0, 1)
ax.set_xlabel("Patient-macro ROC-AUC")
ax.set_title("Cross-patient discrimination")

for i, value in enumerate(base.roc_auc):
    ax.text(value + 0.012, i, f"{value:.3f}", va="center")

save_figure(fig, "Figure_01_cross_patient_auc")


# Figure 2: Prevalence-adjusted AP

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(base.model, base.ap_gain, color="#228833")
ax.axvline(0, color="black", linestyle="--")
ax.set_xlabel("Average precision minus prevalence")
ax.set_title("Prevalence-adjusted discrimination")

save_figure(fig, "Figure_02_ap_gain")


# Figure 3: Calibration

cal = calibration_table.pivot(
    index="model",
    columns="calibration",
    values="brier_score"
)

cal = cal.reindex(
    columns=["Uncalibrated", "Platt", "Isotonic"]
)

ax = cal.plot(
    kind="barh",
    figsize=(9, 5.5),
    color=["#999999", "#4477AA", "#228833"]
)

ax.set_xlabel("Patient-macro Brier score")
ax.set_ylabel("")
ax.set_title("Probability calibration")
ax.legend(title="Calibration")

save_figure(ax.figure, "Figure_03_calibration")


# Figure 4: Threshold trade-off

fig, ax = plt.subplots(figsize=(7, 5.5))

for model in [
    "LightGBM_Raw",
    "Logistic_Balanced",
    "LightGBM_JointWeighted"
]:
    g = threshold_table[
        (threshold_table.model == model)
        & (threshold_table.calibration == BASE_CAL)
    ].sort_values("false_positive_rate")

    ax.plot(
        g.false_positive_rate,
        g.recall,
        marker="o",
        label=model
    )

ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Patient-macro false-positive rate")
ax.set_ylabel("Patient-macro recall")
ax.set_title("Operating-point trade-offs")
ax.legend(fontsize=8)

save_figure(fig, "Figure_04_threshold_tradeoffs")


# Figure 5: Paired model differences

existing_tests = pd.read_csv(
    SOURCE / "wilcoxon_holm.csv"
)

g = existing_tests[
    existing_tests.metric == "roc_auc"
].sort_values("mean_difference")

fig, ax = plt.subplots(figsize=(8, 4.8))

ax.barh(
    g.model,
    g.mean_difference,
    color="#4477AA"
)

ax.axvline(0, color="black", linestyle="--")
ax.set_xlabel("Mean paired ROC-AUC difference")
ax.set_title("Differences relative to raw LightGBM")

save_figure(fig, "Figure_05_model_differences")


# Publication-ready baseline table

publication_table = base[[
    "model", "roc_auc", "average_precision",
    "ap_gain", "normalized_ap", "f1",
    "recall", "specificity", "brier_score"
]].sort_values("roc_auc", ascending=False)

save(
    publication_table,
    "Table_01_cross_patient_performance.csv"
)

publication_table.to_latex(
    OUT / "Table_01_cross_patient_performance.tex",
    index=False,
    float_format="%.4f",
    escape=True
)

mark("B04B-09", figures=5)


# ==========================================================
# Integrated report
# ==========================================================

notes.extend([
    "All analyses reuse existing held-out predictions or "
    "patient-level metrics; no models were retrained.",

    "Bootstrap intervals resample patients, not windows.",

    "LOSO training sets overlap; inferential results are "
    "conditional on the existing fitted models.",

    "Holm corrections are reported within statistical "
    "families and globally.",

    "Statistical comparisons are exploratory because "
    "the existing outer-test results have already "
    "been inspected.",

    "Threshold comparisons are not evidence of improved "
    "threshold-independent discrimination.",

    "Chance-reference tests are descriptive comparisons, "
    "not temporal permutation tests.",

    "Clinical timestamps and physiological feature "
    "mapping remain unverified."
])

report = [
    "# Batch04B Statistical Validation",
    "",
    "## Experimental scope",
    "",
    "- Patients: 52",
    "- Existing evaluation configurations: 120",
    "- Existing patient metric records: 6240",
    "- New model fits: 0",
    "- Bootstrap repetitions: 10000",
    f"- Statistical comparisons: {len(stats)}",
    "",
    "## Task status",
    ""
]

for task, result in status.items():
    report.append(
        f"- {task}: {result['status']}"
    )

report += ["", "## Statistical summary", "", "```"]
report.append(test_summary.to_string(index=False))
report += ["```", "", "## Methodological limitations", ""]

report.extend(f"- {note}" for note in notes)

(OUT / "B04B_report.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

overall = (
    "PASS_WITH_REVIEW"
    if any(
        s["status"] != "PASS"
        for s in status.values()
    )
    else "PASS"
)

summary = {
    "status": overall,
    "patients": 52,
    "evaluation_configurations": 120,
    "patient_metric_records": 6240,
    "new_model_fits": 0,
    "bootstrap_repetitions": N_BOOT,
    "statistical_tests": len(stats),
    "significant_family": int(
        stats.significant_family.sum()
    ),
    "significant_global": int(
        stats.significant_global.sum()
    ),
    "clinical_timestamp_verified": False,
    "feature_channel_mapping_verified": False,
    "test_threshold_optimization": False,
    "tasks": status
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n========== BATCH04B SUMMARY ==========")
print(json.dumps(summary, indent=2))
print("\n========== STATISTICAL SUMMARY ==========")
print(test_summary.to_string(index=False))
print("\n========== BATCH04B COMPLETED ==========")
