from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd

root = Path("results/Batch06")
out = Path("results/Batch06B")
out.mkdir(exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")

def show(name, df):
    df.to_csv(out / f"{name}.csv", index=False)
    print("\n==========", name, "==========")
    print(df.to_string(index=False))

# 1. Identity classification
identity = pd.read_csv(root / "identity_metrics.csv")

rows = []
for protocol, g in identity.groupby("protocol"):
    for metric in ["accuracy", "balanced_accuracy"]:
        x = g[metric]
        rows.append({
            "protocol": protocol,
            "metric": metric,
            "folds": len(x),
            "mean": x.mean(),
            "sd": x.std(),
            "min": x.min(),
            "max": x.max(),
            "chance_reference": 1 / 52
        })

show("B06B_01_identity_summary", pd.DataFrame(rows))

# 2. SHAP stability
rows = []

for scope, filename in [
    ("WithinPatient", "within_patient_shap_stability.csv"),
    ("BetweenPatient", "between_patient_shap_stability.csv")
]:
    df = pd.read_csv(root / filename)

    for metric in [
        "spearman",
        "overlap_at_5",
        "overlap_at_10",
        "overlap_at_20"
    ]:
        x = df[metric].dropna()
        rows.append({
            "scope": scope,
            "metric": metric,
            "n": len(x),
            "mean": x.mean(),
            "sd": x.std(),
            "median": x.median(),
            "q25": x.quantile(.25),
            "q75": x.quantile(.75),
            "min": x.min(),
            "max": x.max()
        })

show("B06B_02_shap_stability", pd.DataFrame(rows))

# 3. Feature rankings
features = pd.read_csv(
    root / "integrated_feature_statistics.csv"
)

for metric in [
    "patient_eta_squared",
    "median_abs_within_effect",
    "mean_gain",
    "mean_abs_shap",
    "identity_gain_purge60"
]:
    ranked = features.sort_values(
        metric, ascending=False
    ).head(20).copy()

    ranked.insert(0, "rank", range(1, len(ranked)+1))
    show(f"B06B_03_top20_{metric}", ranked)

# 4. Feature selection consistency
selections = pd.read_csv(
    root / "all_feature_selections.csv"
)

rows = []
frequencies = []

for protocol, g in selections.groupby("protocol"):

    if protocol == "All130" or protocol.startswith("Random"):
        continue

    sets = [
        set(map(int, str(s).split(",")))
        for s in g["selected_features"]
    ]

    scores = [
        len(a & b) / len(a | b)
        for a, b in combinations(sets, 2)
    ]

    rows.append({
        "protocol": protocol,
        "patients": len(sets),
        "selected_features": len(sets[0]),
        "mean_jaccard": np.mean(scores),
        "median_jaccard": np.median(scores),
        "min_jaccard": np.min(scores),
        "max_jaccard": np.max(scores)
    })

    for f in range(130):
        frequencies.append({
            "protocol": protocol,
            "feature": f,
            "selection_frequency": np.mean([
                f in s for s in sets
            ])
        })

show("B06B_04_selection_stability", pd.DataFrame(rows))

pd.DataFrame(frequencies).to_csv(
    out / "B06B_04_selection_frequency.csv",
    index=False
)

# 5. Patient-level heterogeneity
metrics = pd.read_csv(
    root / "patient_repeat_averaged_metrics.csv"
)

rows = []

for metric in [
    "roc_auc",
    "average_precision",
    "normalized_ap",
    "f1",
    "recall",
    "specificity",
    "brier"
]:
    wide = metrics.pivot(
        index="patient",
        columns="protocol",
        values=metric
    )

    for protocol in wide.columns:
        if protocol == "All130":
            continue

        d = (wide[protocol] - wide["All130"]).dropna()

        if metric == "brier":
            d = -d

        rows.append({
            "protocol": protocol,
            "metric": metric,
            "patients": len(d),
            "improved": int((d > 1e-12).sum()),
            "worsened": int((d < -1e-12).sum()),
            "unchanged": int((abs(d) <= 1e-12).sum()),
            "mean_improvement": d.mean(),
            "median_improvement": d.median()
        })

heterogeneity = pd.DataFrame(rows)
heterogeneity.to_csv(
    out / "B06B_05_patient_heterogeneity.csv",
    index=False
)

print("\n========== AUC HETEROGENEITY ==========")
print(heterogeneity[
    heterogeneity.metric == "roc_auc"
].to_string(index=False))

# 6. Statistical audit
tests = pd.read_csv(
    root / "paired_wilcoxon_holm.csv"
)

show(
    "B06B_06_smallest_adjusted_p",
    tests.sort_values("p_holm").head(20)
)

assert len(tests) == 120
assert len(identity) == 15
assert len(selections) == 1300
assert len(metrics) == 676

summary = {
    "status": "PASS",
    "identity_fits": len(identity),
    "loso_fits": len(selections),
    "statistical_tests": len(tests),
    "holm_significant": int((tests.p_holm < .05).sum()),
    "minimum_holm_p": float(tests.p_holm.min()),
    "new_model_fits": 0,
    "clinical_timestamp_verified": False,
    "feature_channel_mapping_verified": False
}

(out / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== FINAL SUMMARY ==========")
print(json.dumps(summary, indent=2))
