from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

ROOT = Path.home() / "eeg_tic_prediction"
OUT = ROOT / "results/E03_B5A_patient_prevalence"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SUFFIX_START = 660

print("=" * 75)
print("E03-B5A PATIENT PREVALENCE AUDIT")
print("=" * 75)

# Load dataset metadata

with np.load(
    ROOT / "data/features/combined_PSD.npz",
    allow_pickle=False
) as data:

    groups = data["group"].astype(str).reshape(-1)
    labels = data["class_label"].reshape(-1)

assert len(groups) == len(labels) == 142385
assert set(np.unique(labels)) == {0, 1}

patients = sorted(np.unique(groups))

assert len(patients) == 14
assert labels.sum() == 14516

# Patient-level prevalence audit

records = []

for patient in patients:

    idx = np.flatnonzero(groups == patient)

    y_full = labels[idx]
    y_prefix = y_full[:SUFFIX_START]
    y_suffix = y_full[SUFFIX_START:]

    records.append({
        "patient": patient,
        "full_windows": len(y_full),
        "full_positive": int(y_full.sum()),
        "full_negative": int((y_full == 0).sum()),
        "full_prevalence": float(y_full.mean()),
        "excluded_windows": len(y_prefix),
        "excluded_positive": int(y_prefix.sum()),
        "excluded_prevalence": float(y_prefix.mean()),
        "suffix_windows": len(y_suffix),
        "suffix_positive": int(y_suffix.sum()),
        "suffix_negative": int((y_suffix == 0).sum()),
        "suffix_prevalence": float(y_suffix.mean()),
        "prevalence_change": float(
            y_suffix.mean() - y_full.mean()
        )
    })

audit = pd.DataFrame(records)

assert audit["full_windows"].sum() == 142385
assert audit["full_positive"].sum() == 14516
assert audit["suffix_windows"].sum() == 133145
assert audit["suffix_positive"].sum() == 12996

# Contribution concentration

for period in ["full", "suffix"]:

    audit[f"{period}_window_share"] = (
        audit[f"{period}_windows"]
        / audit[f"{period}_windows"].sum()
    )

    audit[f"{period}_positive_share"] = (
        audit[f"{period}_positive"]
        / audit[f"{period}_positive"].sum()
    )

    audit[f"{period}_negative_share"] = (
        audit[f"{period}_negative"]
        / audit[f"{period}_negative"].sum()
    )

audit.to_csv(
    OUT / "patient_prevalence_audit.csv",
    index=False
)

concentration_records = []

for period in ["full", "suffix"]:

    ranked = audit.sort_values(
        f"{period}_positive",
        ascending=False
    ).copy()

    shares = ranked[
        f"{period}_positive_share"
    ].to_numpy()

    ranked["positive_rank"] = np.arange(
        1, len(ranked) + 1
    )

    ranked["cumulative_positive_share"] = (
        np.cumsum(shares)
    )

    ranked.to_csv(
        OUT / f"{period}_positive_concentration.csv",
        index=False
    )

    hhi = float(np.square(shares).sum())

    concentration_records.append({
        "period": period,
        "top_1_positive_share": float(shares[:1].sum()),
        "top_2_positive_share": float(shares[:2].sum()),
        "top_3_positive_share": float(shares[:3].sum()),
        "top_4_positive_share": float(shares[:4].sum()),
        "top_5_positive_share": float(shares[:5].sum()),
        "positive_contribution_hhi": hhi,
        "effective_positive_patient_count": 1 / hhi
    })

concentration = pd.DataFrame(
    concentration_records
)

concentration.to_csv(
    OUT / "positive_concentration_summary.csv",
    index=False
)

# LOSO prevalence shift

shift_records = []

for period in ["full", "suffix"]:

    total_n = audit[f"{period}_windows"].sum()
    total_p = audit[f"{period}_positive"].sum()

    for _, row in audit.iterrows():

        test_n = int(row[f"{period}_windows"])
        test_p = int(row[f"{period}_positive"])

        train_n = int(total_n - test_n)
        train_p = int(total_p - test_p)

        train_prev = train_p / train_n
        test_prev = test_p / test_n

        shift_records.append({
            "period": period,
            "heldout_patient": row["patient"],
            "training_patients": 13,
            "train_windows": train_n,
            "train_positive": train_p,
            "test_windows": test_n,
            "test_positive": test_p,
            "train_prevalence": train_prev,
            "test_prevalence": test_prev,
            "prevalence_difference": (
                test_prev - train_prev
            ),
            "absolute_prevalence_difference": abs(
                test_prev - train_prev
            ),
            "test_train_prevalence_ratio": (
                test_prev / train_prev
            )
        })

shift = pd.DataFrame(shift_records)

shift.to_csv(
    OUT / "loso_prevalence_shift.csv",
    index=False
)

# Verify against B4 split audit

b4 = pd.read_csv(
    ROOT
    / "results/E03_B4_rolling_normalization"
    / "split_audit.csv"
)

suffix_shift = shift[
    shift["period"] == "suffix"
].copy()

merged = suffix_shift.merge(
    b4,
    on="heldout_patient",
    suffixes=("_reconstructed", "_b4"),
    validate="one_to_one"
)

assert len(merged) == 14

for column in [
    "train_windows",
    "train_positive",
    "test_windows",
    "test_positive"
]:

    assert np.array_equal(
        merged[f"{column}_reconstructed"],
        merged[f"{column}_b4"]
    ), column

assert (merged["sample_overlap"] == 0).all()
assert (merged["patient_overlap"] == 0).all()

print("B4 SPLIT RECONSTRUCTION: 14/14 PASS")

# Descriptive prevalence statistics

stats = []

for period in ["full", "suffix"]:

    prevalence = audit[
        f"{period}_prevalence"
    ].to_numpy()

    pooled_prevalence = (
        audit[f"{period}_positive"].sum()
        / audit[f"{period}_windows"].sum()
    )

    stats.append({
        "period": period,
        "patients": len(patients),
        "windows": int(
            audit[f"{period}_windows"].sum()
        ),
        "positive_windows": int(
            audit[f"{period}_positive"].sum()
        ),
        "pooled_prevalence": float(
            pooled_prevalence
        ),
        "patient_macro_prevalence": float(
            prevalence.mean()
        ),
        "median_prevalence": float(
            np.median(prevalence)
        ),
        "minimum_prevalence": float(
            prevalence.min()
        ),
        "maximum_prevalence": float(
            prevalence.max()
        ),
        "prevalence_sd": float(
            prevalence.std(ddof=1)
        ),
        "always_negative_pooled_accuracy": float(
            1 - pooled_prevalence
        ),
        "always_negative_macro_accuracy": float(
            1 - prevalence.mean()
        ),
        "constant_score_macro_ap": float(
            prevalence.mean()
        ),
        "constant_score_pooled_ap": float(
            pooled_prevalence
        ),
        "constant_score_auc": 0.5
    })

stats = pd.DataFrame(stats)

stats.to_csv(
    OUT / "prevalence_descriptive_summary.csv",
    index=False
)

summary = {
    "patients": 14,
    "full_windows": 142385,
    "full_positive_windows": 14516,
    "suffix_start_position": SUFFIX_START,
    "suffix_windows": 133145,
    "suffix_positive_windows": 12996,
    "excluded_windows": 9240,
    "excluded_positive_windows": 1520,
    "verified_b4_splits": 14,
    "patient_prevalence_records": len(audit),
    "loso_shift_records": len(shift),
    "model_training": False,
    "model_inference": False,
    "clinical_event_counts_verified": False,
    "timestamp_mapping_verified": False,
    "elapsed_seconds": round(
        time.perf_counter() - START, 3
    ),
    "status": "PASS"
}

(OUT / "prevalence_audit_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== PATIENT PREVALENCE ==========")

print(audit.to_string(index=False))

print("\n========== POSITIVE CONCENTRATION ==========")

print(concentration.to_string(index=False))

print("\n========== PREVALENCE STATISTICS ==========")

print(stats.to_string(index=False))

print("\n========== LOSO PREVALENCE SHIFT ==========")

print(shift.to_string(index=False))

print("\n========== EXPERIMENT SUMMARY ==========")

print(json.dumps(summary, indent=2))

print("E03-B5A PATIENT PREVALENCE AUDIT COMPLETED")
