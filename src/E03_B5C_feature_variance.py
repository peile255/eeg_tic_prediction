from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

ROOT = Path.home() / "eeg_tic_prediction"
OUT = ROOT / "results/E03_B5C_feature_variance"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
EPS = 1e-12

print("=" * 75)
print("E03-B5C FEATURE VARIANCE DECOMPOSITION")
print("=" * 75)

# Load original dataset

with np.load(
    ROOT / "data/features/combined_PSD.npz",
    allow_pickle=False
) as data:

    X = data["features"].astype(np.float64)

    groups = np.char.lower(
        data["group"].astype(str).reshape(-1)
    )

    y = data["class_label"].reshape(-1)

assert X.shape == (142385, 130)
assert len(groups) == len(y) == len(X)
assert np.isfinite(X).all()
assert set(np.unique(y)) == {0, 1}

patients = np.unique(groups)

assert len(patients) == 14

patient_indices = {
    p: np.flatnonzero(groups == p)
    for p in patients
}

print("Dataset:", X.shape)
print("Patients:", len(patients))
print("Positive windows:", int(y.sum()))

# Load patient identity importance

importance = pd.read_csv(
    ROOT
    / "results/E03_B5B_patient_identity"
    / "feature_importance_summary.csv"
)

identity = importance.pivot(
    index="feature_index",
    columns="protocol",
    values="mean_normalized_gain"
).reset_index()

assert len(identity) == 130

identity = identity.rename(columns={
    "I0_Random_Stratified": "identity_gain_random",
    "I1_Temporal_Block": "identity_gain_temporal",
    "I2_Purged_60": "identity_gain_purged"
})

# Variance decomposition

def decompose(indices, protocol):

    means = []
    variances = []
    counts = []

    for p in patients:

        idx = indices[groups[indices] == p]
        assert len(idx) > 0

        values = X[idx]

        means.append(values.mean(axis=0))
        variances.append(values.var(axis=0, ddof=0))
        counts.append(len(idx))

    means = np.asarray(means)
    variances = np.asarray(variances)
    counts = np.asarray(counts)

    weights = counts / counts.sum()

    # Window-weighted decomposition

    grand_mean = np.sum(
        weights[:, None] * means,
        axis=0
    )

    between = np.sum(
        weights[:, None]
        * (means - grand_mean) ** 2,
        axis=0
    )

    within = np.sum(
        weights[:, None] * variances,
        axis=0
    )

    total = X[indices].var(
        axis=0,
        ddof=0
    )

    reconstructed = between + within

    assert np.allclose(
        total,
        reconstructed,
        rtol=1e-8,
        atol=1e-12
    )

    eta2 = np.divide(
        between,
        reconstructed,
        out=np.full(130, np.nan),
        where=reconstructed > 0
    )

    # Patient-balanced decomposition

    balanced_mean = means.mean(axis=0)

    balanced_between = (
        (means - balanced_mean) ** 2
    ).mean(axis=0)

    balanced_within = variances.mean(axis=0)

    balanced_total = (
        balanced_between + balanced_within
    )

    balanced_eta2 = np.divide(
        balanced_between,
        balanced_total,
        out=np.full(130, np.nan),
        where=balanced_total > 0
    )

    return pd.DataFrame({
        "protocol": protocol,
        "feature_index": np.arange(130),
        "windows": len(indices),
        "total_variance": total,
        "between_patient_variance": between,
        "within_patient_variance": within,
        "eta_squared": eta2,
        "balanced_between_variance": (
            balanced_between
        ),
        "balanced_within_variance": (
            balanced_within
        ),
        "balanced_eta_squared": balanced_eta2,
        "decomposition_absolute_error": np.abs(
            total - reconstructed
        )
    })


# Full and common evaluation datasets

full_idx = np.arange(len(X))

suffix_idx = np.sort(
    np.concatenate([
        idx[660:]
        for idx in patient_indices.values()
    ])
)

assert len(suffix_idx) == 133145
assert int(y[suffix_idx].sum()) == 12996

variance_parts = [
    decompose(full_idx, "Full"),
    decompose(suffix_idx, "Suffix_660")
]

# Temporal subsampling sensitivity

for stride in [20, 60, 120]:

    # Five deterministic offsets per stride

    offsets = np.linspace(
        0,
        stride - 1,
        5,
        dtype=int
    )

    for offset in offsets:

        idx = np.sort(
            np.concatenate([
                pidx[offset::stride]
                for pidx in patient_indices.values()
            ])
        )

        protocol = (
            f"Stride_{stride}_Offset_{offset}"
        )

        variance_parts.append(
            decompose(idx, protocol)
        )

variance = pd.concat(
    variance_parts,
    ignore_index=True
)

assert len(variance) == 17 * 130

variance.to_csv(
    OUT / "feature_variance_decomposition.csv",
    index=False
)

# Within-patient class separation

effect_records = []

for scope, scope_idx in [
    ("Full", full_idx),
    ("Suffix_660", suffix_idx)
]:

    for p in patients:

        idx = scope_idx[
            groups[scope_idx] == p
        ]

        pos = X[idx[y[idx] == 1]]
        neg = X[idx[y[idx] == 0]]

        n_pos = len(pos)
        n_neg = len(neg)

        assert n_pos >= 2
        assert n_neg >= 2

        mean_difference = (
            pos.mean(axis=0)
            - neg.mean(axis=0)
        )

        pooled_variance = (
            (n_pos - 1)
            * pos.var(axis=0, ddof=1)
            + (n_neg - 1)
            * neg.var(axis=0, ddof=1)
        ) / (n_pos + n_neg - 2)

        pooled_sd = np.sqrt(
            pooled_variance
        )

        # Cohen's d: descriptive only

        d = np.divide(
            mean_difference,
            pooled_sd,
            out=np.full(130, np.nan),
            where=pooled_sd > EPS
        )

        for j in range(130):

            effect_records.append({
                "scope": scope,
                "patient": p,
                "feature_index": j,
                "positive_windows": n_pos,
                "negative_windows": n_neg,
                "mean_difference": (
                    mean_difference[j]
                ),
                "cohens_d": d[j],
                "absolute_cohens_d": abs(d[j]),
                "low_positive_support": (
                    n_pos < 20
                )
            })

effects = pd.DataFrame(effect_records)

assert len(effects) == 3640

effects.to_csv(
    OUT / "within_patient_class_effects.csv",
    index=False
)

# Patient-balanced class effect summary

effect_summary = (
    effects.groupby(
        ["scope", "feature_index"],
        as_index=False
    )
    .agg(
        mean_signed_d=("cohens_d", "mean"),
        mean_absolute_d=(
            "absolute_cohens_d", "mean"
        ),
        median_absolute_d=(
            "absolute_cohens_d", "median"
        ),
        valid_patients=("cohens_d", "count"),
        positive_direction_fraction=(
            "cohens_d",
            lambda s: (
                (s.dropna() > 0).mean()
            )
        ),
        low_support_patients=(
            "low_positive_support", "sum"
        )
    )
)

effect_summary["direction_consistency"] = (
    np.maximum(
        effect_summary[
            "positive_direction_fraction"
        ],
        1 - effect_summary[
            "positive_direction_fraction"
        ]
    )
)

effect_summary.to_csv(
    OUT / "within_patient_effect_summary.csv",
    index=False
)

# Sensitivity excluding patients with fewer
# than 20 positive windows

supported = effects[
    ~effects["low_positive_support"]
]

supported_summary = (
    supported.groupby(
        ["scope", "feature_index"],
        as_index=False
    )
    .agg(
        supported_mean_absolute_d=(
            "absolute_cohens_d", "mean"
        ),
        supported_mean_signed_d=(
            "cohens_d", "mean"
        ),
        supported_patients=(
            "cohens_d", "count"
        )
    )
)

supported_summary.to_csv(
    OUT / "supported_patient_effect_summary.csv",
    index=False
)

# Integrated feature evidence

integrated_parts = []

for scope in ["Full", "Suffix_660"]:

    part = variance[
        variance["protocol"] == scope
    ].copy()

    part = part.merge(
        identity,
        on="feature_index",
        validate="one_to_one"
    )

    part = part.merge(
        effect_summary[
            effect_summary["scope"] == scope
        ],
        on="feature_index",
        validate="one_to_one"
    )

    part = part.merge(
        supported_summary[
            supported_summary["scope"] == scope
        ].drop(columns="scope"),
        on="feature_index",
        validate="one_to_one"
    )

    part["identity_variance_rank"] = (
        part["balanced_eta_squared"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    part["identity_gain_rank"] = (
        part["identity_gain_purged"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    part["within_patient_effect_rank"] = (
        part["median_absolute_d"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    integrated_parts.append(part)

integrated = pd.concat(
    integrated_parts,
    ignore_index=True
)

assert len(integrated) == 260

integrated.to_csv(
    OUT / "integrated_feature_evidence.csv",
    index=False
)

# Exploratory feature-level associations

correlation_records = []

pairs = [
    (
        "balanced_eta_squared",
        "identity_gain_purged"
    ),
    (
        "eta_squared",
        "identity_gain_random"
    ),
    (
        "balanced_eta_squared",
        "median_absolute_d"
    ),
    (
        "identity_gain_purged",
        "median_absolute_d"
    ),
    (
        "balanced_eta_squared",
        "supported_mean_absolute_d"
    ),
    (
        "identity_gain_purged",
        "supported_mean_absolute_d"
    )
]

for scope in ["Full", "Suffix_660"]:

    part = integrated[
        integrated["scope"] == scope
    ]

    for a, b in pairs:

        valid = part[[a, b]].dropna()

        rho = spearmanr(
            valid[a],
            valid[b]
        ).statistic

        correlation_records.append({
            "scope": scope,
            "variable_a": a,
            "variable_b": b,
            "features": len(valid),
            "spearman_rho": rho,
            "interpretation": "Descriptive"
        })

correlations = pd.DataFrame(
    correlation_records
)

correlations.to_csv(
    OUT / "feature_associations.csv",
    index=False
)

# Subsampling stability

reference = variance[
    variance["protocol"] == "Full"
].sort_values("feature_index")

stability_records = []

for protocol, part in variance.groupby(
    "protocol"
):

    part = part.sort_values(
        "feature_index"
    )

    a = reference[
        "balanced_eta_squared"
    ].to_numpy()

    b = part[
        "balanced_eta_squared"
    ].to_numpy()

    valid = np.isfinite(a) & np.isfinite(b)

    top_ref = set(
        reference.nlargest(
            20,
            "balanced_eta_squared"
        )["feature_index"]
    )

    top_part = set(
        part.nlargest(
            20,
            "balanced_eta_squared"
        )["feature_index"]
    )

    stability_records.append({
        "protocol": protocol,
        "windows": int(
            part["windows"].iloc[0]
        ),
        "spearman_rho": spearmanr(
            a[valid], b[valid]
        ).statistic,
        "mean_absolute_eta2_difference": (
            np.mean(
                np.abs(a[valid] - b[valid])
            )
        ),
        "top20_overlap": len(
            top_ref & top_part
        ),
        "top20_jaccard": (
            len(top_ref & top_part)
            / len(top_ref | top_part)
        )
    })

stability = pd.DataFrame(
    stability_records
)

stability.to_csv(
    OUT / "subsampling_stability.csv",
    index=False
)

# Descriptive variance summaries

summary_records = []

for protocol, part in variance.groupby(
    "protocol"
):

    values = part[
        "balanced_eta_squared"
    ].dropna()

    summary_records.append({
        "protocol": protocol,
        "windows": int(
            part["windows"].iloc[0]
        ),
        "valid_features": len(values),
        "mean_eta2": values.mean(),
        "median_eta2": values.median(),
        "minimum_eta2": values.min(),
        "maximum_eta2": values.max(),
        "features_eta2_ge_0_10": int(
            (values >= 0.10).sum()
        ),
        "features_eta2_ge_0_25": int(
            (values >= 0.25).sum()
        ),
        "features_eta2_ge_0_50": int(
            (values >= 0.50).sum()
        )
    })

descriptive = pd.DataFrame(
    summary_records
)

descriptive.to_csv(
    OUT / "variance_descriptive_summary.csv",
    index=False
)

# Top feature rankings

full = integrated[
    integrated["scope"] == "Full"
]

full.nlargest(
    20,
    "balanced_eta_squared"
).to_csv(
    OUT / "top20_between_patient_features.csv",
    index=False
)

full.nlargest(
    20,
    "median_absolute_d"
).to_csv(
    OUT / "top20_within_patient_features.csv",
    index=False
)

full.nlargest(
    20,
    "identity_gain_purged"
).to_csv(
    OUT / "top20_identity_gain_features.csv",
    index=False
)

# Final summary

summary = {
    "patients": len(patients),
    "full_windows": len(full_idx),
    "suffix_windows": len(suffix_idx),
    "features": X.shape[1],
    "variance_protocols": 17,
    "variance_records": len(variance),
    "within_patient_effect_records": len(effects),
    "integrated_feature_records": len(integrated),
    "correlation_records": len(correlations),
    "subsampling_stability_records": len(stability),
    "variance_decomposition_verified": True,
    "patient_balanced_analysis": True,
    "feature_mapping_verified": False,
    "timestamp_mapping_verified": False,
    "inferential_significance_claimed": False,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
    "status": "PASS"
}

(OUT / "feature_variance_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== VARIANCE SUMMARY ==========")
print(descriptive.to_string(index=False))

print("\n========== FEATURE ASSOCIATIONS ==========")
print(correlations.to_string(index=False))

print("\n========== SUBSAMPLING STABILITY ==========")
print(stability.to_string(index=False))

columns = [
    "feature_index",
    "balanced_eta_squared",
    "identity_gain_purged",
    "median_absolute_d",
    "direction_consistency"
]

print("\n========== TOP BETWEEN-PATIENT FEATURES ==========")

print(
    full.nlargest(
        20,
        "balanced_eta_squared"
    )[columns].to_string(index=False)
)

print("\n========== TOP WITHIN-PATIENT FEATURES ==========")

print(
    full.nlargest(
        20,
        "median_absolute_d"
    )[columns].to_string(index=False)
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("E03-B5C FEATURE VARIANCE DECOMPOSITION COMPLETED")
