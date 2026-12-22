from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path.home() / "eeg_tic_prediction"

SOURCE = ROOT / "results/E02_D1_heldout_prediction"
OUTPUT = ROOT / "results/E02_D2_normalization_sensitivity"

OUTPUT.mkdir(parents=True, exist_ok=True)

summary = json.loads(
    (SOURCE / "experiment_summary.json").read_text()
)

assert summary["status"] == "PASS"

df = pd.read_csv(
    SOURCE / "best_model_predictions.csv.gz"
)

assert len(df) == 142385
assert df["sample_index"].is_unique
assert df["label"].sum() == 14516
assert df["patient"].nunique() == 14
assert np.isfinite(df["probability"]).all()
assert df["probability"].between(0, 1).all()

records = []
class_records = []

patients = sorted(
    df["patient"].unique(),
    key=lambda p: int(p.removeprefix("p"))
)

for patient in patients:

    sub = df.loc[df["patient"] == patient]

    prob = sub["probability"].to_numpy()
    labels = sub["label"].to_numpy()

    thresholds = sub["saved_threshold"].unique()
    assert len(thresholds) == 1

    threshold = float(thresholds[0])

    positive_prob = prob[labels == 1]
    negative_prob = prob[labels == 0]

    records.append({
        "patient": patient,
        "windows": len(sub),
        "positive_windows": int(labels.sum()),
        "positive_rate": float(labels.mean()),
        "saved_threshold": threshold,
        "probability_min": float(prob.min()),
        "probability_mean": float(prob.mean()),
        "probability_std": float(prob.std()),
        "probability_median": float(np.median(prob)),
        "probability_p90": float(np.quantile(prob, 0.90)),
        "probability_p95": float(np.quantile(prob, 0.95)),
        "probability_p99": float(np.quantile(prob, 0.99)),
        "probability_max": float(prob.max()),
        "mean_positive_probability": float(
            positive_prob.mean()
        ),
        "mean_negative_probability": float(
            negative_prob.mean()
        ),
        "class_probability_gap": float(
            positive_prob.mean() - negative_prob.mean()
        ),
        "predicted_positive_default": int(
            (prob > 0.5).sum()
        ),
        "predicted_positive_saved": int(
            (prob > threshold).sum()
        )
    })

    for label in [0, 1]:

        values = prob[labels == label]

        class_records.append({
            "patient": patient,
            "label": label,
            "windows": len(values),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "p01": float(np.quantile(values, 0.01)),
            "p05": float(np.quantile(values, 0.05)),
            "p25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)),
            "p75": float(np.quantile(values, 0.75)),
            "p95": float(np.quantile(values, 0.95)),
            "p99": float(np.quantile(values, 0.99)),
            "max": float(values.max())
        })

audit = pd.DataFrame(records)
class_audit = pd.DataFrame(class_records)

audit.to_csv(
    OUTPUT / "probability_distribution_audit.csv",
    index=False
)

class_audit.to_csv(
    OUTPUT / "class_probability_distribution.csv",
    index=False
)

columns = [
    "patient",
    "positive_rate",
    "saved_threshold",
    "probability_mean",
    "probability_median",
    "probability_p99",
    "probability_max",
    "mean_positive_probability",
    "mean_negative_probability",
    "class_probability_gap",
    "predicted_positive_saved"
]

print("=" * 70)
print("E02-D2a PROBABILITY DISTRIBUTION AUDIT")
print("=" * 70)

print(
    audit[columns].round(6).to_string(index=False)
)

print("\n========== POOLED DISTRIBUTION ==========")

prob = df["probability"].to_numpy()

for q in [0, 0.01, 0.05, 0.25, 0.5,
          0.75, 0.90, 0.95, 0.99, 1]:

    print(
        f"Quantile {q:.2f}: "
        f"{np.quantile(prob, q):.8f}"
    )

print("\n========== CLASS CONDITIONAL MEANS ==========")

print(
    df.groupby("label")["probability"]
    .agg(["count", "mean", "std", "min", "max"])
    .round(8)
    .to_string()
)

result = {
    "patients": int(df["patient"].nunique()),
    "windows": len(df),
    "positive_windows": int(df["label"].sum()),
    "predicted_positive_default": int(
        audit["predicted_positive_default"].sum()
    ),
    "predicted_positive_saved": int(
        audit["predicted_positive_saved"].sum()
    ),
    "patients_with_positive_probability_gap": int(
        (audit["class_probability_gap"] > 0).sum()
    ),
    "patients_with_zero_positive_predictions": int(
        (audit["predicted_positive_saved"] == 0).sum()
    ),
    "status": "PASS"
}

assert result["predicted_positive_default"] == 128
assert result["predicted_positive_saved"] == 175

(OUTPUT / "probability_audit_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== AUDIT SUMMARY ==========")
print(json.dumps(result, indent=2))

print("E02-D2a PROBABILITY AUDIT COMPLETED")
