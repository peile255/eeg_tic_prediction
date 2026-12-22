from pathlib import Path
import json
import time
import shutil

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "eeg_tic_prediction"

C4 = ROOT / "audit"
C5 = ROOT / "results/E02_C5_model_recovery"
C6 = ROOT / "results/E02_C6_oof_recovery"
D1 = ROOT / "results/E02_D1_heldout_prediction"
D2 = ROOT / "results/E02_D2_normalization_sensitivity"
D2E = D2 / "generalization_failure"

OUT = ROOT / "results/E02_D3_historical_report"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"

for directory in [OUT, TABLES, FIGURES, REPORTS]:
    directory.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("=" * 75)
print("E02-D3 HISTORICAL PERFORMANCE REPORT")
print("=" * 75)

# --------------------------------------------------
# A. Verify previous experiment status
# --------------------------------------------------

summary_paths = {
    "E02_C4": C4 / "E02_C4_integrity_summary.json",
    "E02_C5": C5 / "recovery_summary.json",
    "E02_C6": C6 / "oof_recovery_summary.json",
    "E02_D1": D1 / "experiment_summary.json",
    "E02_D2e": D2E / "generalization_failure_summary.json"
}

summaries = {}

for name, path in summary_paths.items():
    content = json.loads(path.read_text())
    assert content["status"] == "PASS", name
    summaries[name] = content
    print(f"{name}: PASS")

# --------------------------------------------------
# B. Load verified results
# --------------------------------------------------

recovery = pd.read_csv(
    C5 / "fold_recovery_summary.csv"
)

comparison = pd.read_csv(
    D2E / "historical_oof_loso_comparison.csv"
)

macro = pd.read_csv(
    D2E / "oracle_baseline_macro_summary.csv"
)

patient = pd.read_csv(
    D2E / "patient_oracle_baseline_comparison.csv"
)

correlations = pd.read_csv(
    D2E / "exploratory_patient_correlations.csv"
)

evidence = pd.read_csv(
    D2E / "generalization_evidence_register.csv"
)

saved = comparison.loc[
    comparison["threshold_protocol"]
    == "Saved_Predictor_Threshold"
].copy()

assert len(recovery) == 14
assert len(saved) == 14
assert saved["patient"].nunique() == 14
assert len(macro) == 7
assert len(patient) == 98
assert len(correlations) == 59

saved["patient_number"] = (
    saved["patient"]
    .str.extract(r"(\d+)")[0]
    .astype(int)
)

saved = saved.sort_values("patient_number")

metrics = [
    "roc_auc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "mcc",
    "brier_score"
]

records = []

for metric in metrics:
    oof = saved[f"{metric}_oof"]
    loso = saved[f"{metric}_loso"]

    records.append({
        "metric": metric,
        "oof_mean": oof.mean(),
        "oof_sd": oof.std(ddof=1),
        "loso_mean": loso.mean(),
        "loso_sd": loso.std(ddof=1),
        "mean_gap": (oof - loso).mean(),
        "loso_min": loso.min(),
        "loso_max": loso.max(),
        "n_folds": len(saved)
    })

performance = pd.DataFrame(records)

# --------------------------------------------------
# C. Export publication tables
# --------------------------------------------------

table_sources = {
    "T01_model_recovery.csv": recovery,
    "T02_oof_loso_performance.csv": performance,
    "T04_oracle_baseline_comparison.csv": macro,
    "T05_exploratory_correlations.csv": correlations,
    "T06_evidence_register.csv": evidence
}

for filename, frame in table_sources.items():
    frame.to_csv(
        TABLES / filename,
        index=False
    )

normalization_source = (
    D2 / "normalization_macro_metrics.csv"
)

shutil.copy2(
    normalization_source,
    TABLES / "T03_normalization_sensitivity.csv"
)

saved.to_csv(
    TABLES / "T07_patient_level_performance.csv",
    index=False
)

patient.to_csv(
    TABLES / "T08_patient_oracle_comparison.csv",
    index=False
)

# --------------------------------------------------
# D. Publication figure configuration
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

BLUE = "#326A9A"
ORANGE = "#D17B36"
GRAY = "#9CA3AF"

def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Figure saved: {name}")

# --------------------------------------------------
# F01. Overall performance comparison
# --------------------------------------------------

selected_metrics = [
    "roc_auc",
    "average_precision",
    "f1",
    "recall",
    "balanced_accuracy",
    "mcc"
]

selected = (
    performance.set_index("metric")
    .loc[selected_metrics]
    .reset_index()
)

labels = [
    "ROC-AUC",
    "AP",
    "F1",
    "Recall",
    "Balanced\nAccuracy",
    "MCC"
]

x = np.arange(len(labels))
width = 0.36

fig, ax = plt.subplots(figsize=(9, 4.8))

ax.bar(
    x - width / 2,
    selected["oof_mean"],
    width,
    label="Internal OOF",
    color=GRAY
)

ax.bar(
    x + width / 2,
    selected["loso_mean"],
    width,
    label="Held-out LOSO",
    color=BLUE
)

ax.set_xticks(x, labels)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Macro performance")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "F01_internal_oof_vs_loso"
)

# --------------------------------------------------
# F02. Patient-level generalization gap
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(saved))

ax.plot(
    x,
    saved["roc_auc_oof"],
    marker="o",
    color=GRAY,
    label="Internal OOF"
)

ax.plot(
    x,
    saved["roc_auc_loso"],
    marker="o",
    color=BLUE,
    label="Held-out LOSO"
)

ax.axhline(
    0.5,
    linestyle="--",
    color="black",
    linewidth=1,
    label="Chance-level AUC"
)

ax.set_xticks(
    x,
    saved["patient"].str.upper(),
    rotation=45
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("ROC-AUC")
ax.set_xlabel("Held-out patient")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "F02_patient_generalization_gap"
)

# --------------------------------------------------
# F03. Normalization sensitivity
# --------------------------------------------------

protocol_order = [
    "N0_Raw",
    "N1_Full_Patient",
    "N2_Training_Only",
    "N3_Prefix_60",
    "N4_Prefix_300",
    "N5_Prefix_600"
]

norm = (
    macro.set_index("normalization_protocol")
    .loc[protocol_order]
    .reset_index()
)

protocol_labels = [
    "Raw",
    "Full Patient",
    "Training Only",
    "Prefix 60",
    "Prefix 300",
    "Prefix 600"
]

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.bar(
    protocol_labels,
    norm["roc_auc"],
    color=BLUE
)

ax.axhline(
    0.5,
    linestyle="--",
    color="black",
    linewidth=1
)

ax.set_ylim(0, 1)
ax.set_ylabel("Macro ROC-AUC")
ax.tick_params(axis="x", rotation=25)

save_figure(
    fig,
    "F03_normalization_sensitivity"
)

# --------------------------------------------------
# F04. Oracle performance versus trivial baseline
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.bar(
    protocol_labels,
    norm["always_positive_f1"],
    label="Always Positive",
    color=GRAY
)

ax.bar(
    protocol_labels,
    norm["oracle_f1_gain"],
    bottom=norm["always_positive_f1"],
    label="Patient Oracle Gain",
    color=BLUE
)

ax.set_ylabel("Macro F1")
ax.set_ylim(0, 0.23)
ax.tick_params(axis="x", rotation=25)
ax.legend(frameon=False)

save_figure(
    fig,
    "F04_oracle_vs_trivial_baseline"
)

# --------------------------------------------------
# F05. Prevalence dependence
# --------------------------------------------------

full = patient.loc[
    patient["normalization_protocol"]
    == "N1_Full_Recording"
].copy()

assert len(full) == 14

fig, ax = plt.subplots(figsize=(6.5, 5))

ax.scatter(
    full["positive_rate"],
    full["oracle_f1"],
    color=BLUE,
    label="Patient Oracle F1",
    marker="o"
)

ax.scatter(
    full["positive_rate"],
    full["average_precision"],
    color=ORANGE,
    label="Average Precision",
    marker="s"
)

p = np.linspace(
    0,
    full["positive_rate"].max() * 1.05,
    300
)

ax.plot(
    p,
    2 * p / (1 + p),
    linestyle="--",
    color=BLUE,
    label="Always Positive F1"
)

ax.plot(
    p,
    p,
    linestyle=":",
    color=ORANGE,
    label="Constant-score AP"
)

ax.set_xlabel("Positive window prevalence")
ax.set_ylabel("Performance")
ax.legend(frameon=False)
ax.grid(alpha=0.2)

save_figure(
    fig,
    "F05_prevalence_dependence"
)

# --------------------------------------------------
# E. Generate English research report
# --------------------------------------------------

perf = performance.set_index("metric")

report = [
    "# E02 Historical Model Recovery Report",
    "",
    "## 1. Scope",
    "",
    "This report documents retrospective recovery and",
    "evaluation of historical EEG-based tic prediction",
    "models across 14 held-out patients.",
    "",
    "The analysis does not involve model retraining.",
    "",
    "## 2. Recovery and Evaluation",
    "",
    "- Historical folds recovered: 14",
    "- Registered models recovered: 55",
    "- Historical dataset windows: 142385",
    "- Positive windows: 14516",
    "- Historical outer split: verified LOSO",
    "- Historical inner split: not yet verified",
    "",
    "## 3. Historical Generalization Gap",
    "",
    "| Metric | Internal OOF | Held-out LOSO | Gap |",
    "|---|---:|---:|---:|"
]

for _, row in performance.iterrows():
    report.append(
        f"| {row['metric']} "
        f"| {row['oof_mean']:.6f} "
        f"| {row['loso_mean']:.6f} "
        f"| {row['mean_gap']:.6f} |"
    )

report.extend([
    "",
    "All threshold-dependent results use the",
    "historically saved predictor thresholds.",
    "",
    "## 4. Principal Findings",
    "",
    "1. Near-perfect internal OOF performance did not",
    "   translate into reconstructed held-out",
    "   patient performance.",
    "",
    "2. Alternative normalization protocols did not",
    "   restore reliable cross-patient discrimination",
    "   in the frozen historical models.",
    "",
    "3. Retrospective oracle thresholds provided",
    "   limited improvement over trivial baselines.",
    "",
    "4. Oracle F1 and average precision were strongly",
    "   associated with positive window prevalence.",
    "",
    "5. No tested distribution-shift association",
    "   remained significant after Holm correction.",
    "",
    "## 5. Statistical Interpretation",
    "",
    f"- Correlation records: {len(correlations)}",
    f"- Valid tests: {correlations['p_value'].notna().sum()}",
    f"- Holm-significant associations: "
    f"{correlations['significant_holm_0_05'].sum()}",
    "",
    "The analyses are exploratory and based on only",
    "14 patients. Outer training sets overlap.",
    "The results do not establish causal mechanisms.",
    "",
    "## 6. Limitations",
    "",
    "- Historical inner cross-validation assignments",
    "  remain unverified.",
    "- Temporal leakage has not yet been established.",
    "- Full-record normalization is non-causal for",
    "  prospective deployment.",
    "- Frozen-model normalization comparisons may",
    "  introduce training-inference distribution mismatch.",
    "- Oracle thresholds use held-out labels and",
    "  are not independently validated.",
    "- Cross-platform numerical equivalence remains",
    "  unverified.",
    "- Window-level labels are not equivalent to",
    "  independently verified clinical tic events.",
    "",
    "## 7. Next Stage",
    "",
    "E03 Data Leakage Analysis will investigate",
    "historical inner-fold membership, temporal",
    "overlap, preprocessing leakage, label alignment",
    "and feature provenance.",
    "",
    "## 8. Conclusion",
    "",
    "The recovered historical models demonstrate",
    "a substantial discrepancy between internal",
    "validation and reconstructed cross-patient",
    "evaluation. Further leakage-controlled",
    "experiments are required before drawing",
    "conclusions about prospective tic prediction."
])

(REPORTS / "R01_historical_performance_report.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

# --------------------------------------------------
# F. Preserve source experiment summaries
# --------------------------------------------------

(OUT / "source_experiment_summaries.json").write_text(
    json.dumps(summaries, indent=2)
)

# --------------------------------------------------
# G. Verify generated assets
# --------------------------------------------------

csv_files = sorted(TABLES.glob("*.csv"))
pdf_files = sorted(FIGURES.glob("*.pdf"))
png_files = sorted(FIGURES.glob("*.png"))
md_files = sorted(REPORTS.glob("*.md"))

assert len(csv_files) == 8
assert len(pdf_files) == 5
assert len(png_files) == 5
assert len(md_files) == 1

assets = csv_files + pdf_files + png_files + md_files

assert all(
    path.stat().st_size > 0
    for path in assets
)

result = {
    "patients": 14,
    "historical_models": 55,
    "tables": len(csv_files),
    "pdf_figures": len(pdf_files),
    "png_figures": len(png_files),
    "reports": len(md_files),
    "publication_assets": len(assets),
    "macro_oof_roc_auc": float(
        perf.loc["roc_auc", "oof_mean"]
    ),
    "macro_loso_roc_auc": float(
        perf.loc["roc_auc", "loso_mean"]
    ),
    "macro_oof_f1": float(
        perf.loc["f1", "oof_mean"]
    ),
    "macro_loso_f1": float(
        perf.loc["f1", "loso_mean"]
    ),
    "model_retraining": False,
    "model_inference_repeated": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "historical_report_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== PERFORMANCE SUMMARY ==========")
print(performance.round(6).to_string(index=False))

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(result, indent=2))

print("\nE02-D3 HISTORICAL PERFORMANCE REPORT COMPLETED")
