from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

ROOT = Path.home() / "eeg_tic_prediction"
SOURCE = ROOT / "results/E02_D2_normalization_sensitivity"
D1 = ROOT / "results/E02_D1_heldout_prediction"
OUT = SOURCE / "threshold_sensitivity"

OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

summary = json.loads(
    (SOURCE / "feature_distribution_audit_summary.json").read_text()
)

assert summary["status"] == "PASS"

df = pd.read_csv(
    SOURCE / "normalization_predictions.csv.gz"
)

assert len(df) == 803910
assert df["patient"].nunique() == 14
assert df["normalization_protocol"].nunique() == 6

assert not df.duplicated(
    ["normalization_protocol", "sample_index"]
).any()

assert np.isfinite(df["probability"]).all()
assert df["probability"].between(0, 1).all()
assert set(df["label"].unique()) == {0, 1}

for protocol, sub in df.groupby("normalization_protocol"):
    assert len(sub) == 133985
    assert sub["label"].sum() == 13160

full = pd.read_csv(
    D1 / "best_model_predictions.csv.gz"
)

assert len(full) == 142385
assert full["sample_index"].is_unique
assert full["label"].sum() == 14516

full["normalization_protocol"] = "N1_Full_Recording"

df = pd.concat(
    [df, full[df.columns]],
    ignore_index=True
)

thresholds = np.unique(
    np.concatenate([
        [0.0, 0.5, 1.0],
        np.logspace(-8, -1, 141),
        np.linspace(0.01, 0.99, 99),
        df["saved_threshold"].unique()
    ])
)

def safe_divide(a, b):
    return np.divide(
        a, b,
        out=np.zeros_like(a, dtype=float),
        where=b != 0
    )


def calculate_metrics(tp, fp, fn, tn):
    tp = np.asarray(tp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    fn = np.asarray(fn, dtype=float)
    tn = np.asarray(tn, dtype=float)

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * tp, 2 * tp + fp + fn
    )

    mcc = safe_divide(
        tp * tn - fp * fn,
        np.sqrt(
            (tp + fp) * (tp + fn)
            * (tn + fp) * (tn + fn)
        )
    )

    return {
        "tp": tp.astype(int),
        "fp": fp.astype(int),
        "fn": fn.astype(int),
        "tn": tn.astype(int),
        "predicted_positive": (tp + fp).astype(int),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "false_positive_rate": 1 - specificity,
        "f1": f1,
        "mcc": mcc,
        "balanced_accuracy": (
            recall + specificity
        ) / 2,
        "accuracy": safe_divide(
            tp + tn, tp + tn + fp + fn
        )
    }


def sweep(labels, probabilities, grid):
    order = np.argsort(
        probabilities, kind="stable"
    )

    prob = probabilities[order]
    lab = labels[order].astype(np.int64)

    prefix_positive = np.concatenate([
        [0], np.cumsum(lab)
    ])

    # Historical decision rule: probability > threshold.
    cut = np.searchsorted(
        prob, grid, side="right"
    )

    positive = int(labels.sum())
    negative = len(labels) - positive

    tp = positive - prefix_positive[cut]
    fp = len(labels) - cut - tp
    fn = positive - tp
    tn = negative - fp

    return pd.DataFrame({
        "threshold": grid,
        **calculate_metrics(tp, fp, fn, tn)
    })


patient_records = []
baseline_records = []
oracle_records = []
ranking_records = []

print("=" * 75)
print("E02-D2d THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 75)

for (protocol, patient), sub in df.groupby([
    "normalization_protocol", "patient"
]):

    labels = sub["label"].to_numpy(dtype=int)
    prob = sub["probability"].to_numpy(dtype=float)

    assert len(np.unique(labels)) == 2

    saved = sub["saved_threshold"].unique()
    assert len(saved) == 1
    saved = float(saved[0])

    result = sweep(labels, prob, thresholds)

    result.insert(0, "patient", patient)
    result.insert(0, "normalization_protocol", protocol)

    patient_records.append(result)

    ranking_records.append({
        "normalization_protocol": protocol,
        "patient": patient,
        "windows": len(labels),
        "positive_windows": int(labels.sum()),
        "positive_rate": float(labels.mean()),
        "roc_auc": roc_auc_score(labels, prob),
        "average_precision": average_precision_score(
            labels, prob
        )
    })

    for name, value in [
        ("Default_0.5", 0.5),
        ("Saved_Predictor_Threshold", saved)
    ]:

        baseline = sweep(
            labels, prob, np.array([value])
        ).iloc[0].to_dict()

        baseline_records.append({
            "normalization_protocol": protocol,
            "patient": patient,
            "threshold_protocol": name,
            **baseline
        })

    # Exact empirical oracle search.
    # Test labels are used only for retrospective analysis.
    exact_grid = np.unique(
        np.concatenate([
            [np.nextafter(prob.min(), -np.inf)],
            prob,
            [1.0]
        ])
    )

    exact = sweep(labels, prob, exact_grid)

    for metric in ["f1", "mcc", "balanced_accuracy"]:

        best = exact.loc[
            exact[metric] == exact[metric].max()
        ].sort_values(
            "threshold", ascending=False
        ).iloc[0]

        oracle_records.append({
            "normalization_protocol": protocol,
            "patient": patient,
            "optimization_metric": metric,
            "evaluation_type": "Test_Label_Oracle",
            **best.to_dict()
        })

    print(
        f"{protocol:24s} | {patient:4s} | "
        f"Oracle F1={exact['f1'].max():.6f} | "
        f"Oracle MCC={exact['mcc'].max():.6f}",
        flush=True
    )

patient = pd.concat(
    patient_records, ignore_index=True
)

baseline = pd.DataFrame(baseline_records)
oracle = pd.DataFrame(oracle_records)
ranking = pd.DataFrame(ranking_records)

assert len(baseline) == 196
assert len(oracle) == 294
assert len(ranking) == 98

patient.to_csv(
    OUT / "patient_threshold_sweep.csv.gz",
    index=False,
    compression="gzip"
)

baseline.to_csv(
    OUT / "historical_threshold_baselines.csv",
    index=False
)

oracle.to_csv(
    OUT / "patient_oracle_thresholds.csv",
    index=False
)

ranking.to_csv(
    OUT / "threshold_independent_metrics.csv",
    index=False
)

metric_columns = [
    "precision", "recall", "specificity",
    "false_positive_rate", "f1", "mcc",
    "balanced_accuracy", "accuracy"
]

macro = patient.groupby([
    "normalization_protocol", "threshold"
])[metric_columns].mean().reset_index()

macro.to_csv(
    OUT / "macro_threshold_sweep.csv",
    index=False
)

pooled = patient.groupby([
    "normalization_protocol", "threshold"
])[["tp", "fp", "fn", "tn"]].sum().reset_index()

pooled_metrics = calculate_metrics(
    pooled["tp"].to_numpy(),
    pooled["fp"].to_numpy(),
    pooled["fn"].to_numpy(),
    pooled["tn"].to_numpy()
)

for name, values in pooled_metrics.items():
    pooled[name] = values

pooled.to_csv(
    OUT / "pooled_threshold_sweep.csv",
    index=False
)

common_oracle = []

for name, table in [
    ("Patient_Macro", macro),
    ("Pooled", pooled)
]:

    for protocol, sub in table.groupby(
        "normalization_protocol"
    ):

        for metric in [
            "f1", "mcc", "balanced_accuracy"
        ]:

            best = sub.loc[
                sub[metric] == sub[metric].max()
            ].sort_values(
                "threshold", ascending=False
            ).iloc[0]

            common_oracle.append({
                "aggregation": name,
                "optimization_metric": metric,
                "evaluation_type": "Test_Label_Oracle_Grid",
                **best.to_dict()
            })

common_oracle = pd.DataFrame(common_oracle)

common_oracle.to_csv(
    OUT / "common_oracle_thresholds.csv",
    index=False
)

oracle_macro = oracle.groupby([
    "normalization_protocol",
    "optimization_metric"
])[metric_columns].mean().reset_index()

oracle_macro.to_csv(
    OUT / "patient_oracle_macro_summary.csv",
    index=False
)

# Exploratory operating points under FPR constraints.
operating_records = []

for protocol, sub in pooled.groupby(
    "normalization_protocol"
):

    for limit in [0.001, 0.01, 0.05, 0.10]:

        eligible = sub.loc[
            sub["false_positive_rate"] <= limit
        ]

        best = eligible.sort_values(
            ["recall", "false_positive_rate", "threshold"],
            ascending=[False, True, False]
        ).iloc[0]

        operating_records.append({
            "maximum_false_positive_rate": limit,
            "evaluation_type": "Test_Label_Oracle_Grid",
            **best.to_dict()
        })

operating = pd.DataFrame(operating_records)

operating.to_csv(
    OUT / "false_positive_constrained_operating_points.csv",
    index=False
)

print("\n========== COMMON THRESHOLD ORACLE ==========")

print(
    common_oracle.loc[
        (common_oracle["aggregation"] == "Patient_Macro")
        & (common_oracle["optimization_metric"] == "f1"),
        [
            "normalization_protocol",
            "threshold",
            "f1",
            "precision",
            "recall",
            "specificity",
            "mcc"
        ]
    ].round(8).to_string(index=False)
)

print("\n========== PATIENT-SPECIFIC ORACLE ==========")

print(
    oracle_macro.loc[
        oracle_macro["optimization_metric"] == "f1",
        [
            "normalization_protocol",
            "f1",
            "precision",
            "recall",
            "specificity",
            "mcc"
        ]
    ].round(6).to_string(index=False)
)

print("\n========== FPR CONSTRAINED RESULTS ==========")

print(
    operating[
        [
            "normalization_protocol",
            "maximum_false_positive_rate",
            "threshold",
            "recall",
            "precision",
            "false_positive_rate",
            "tp",
            "fp"
        ]
    ].round(8).to_string(index=False)
)

result = {
    "patients": 14,
    "protocols_including_full_recording": 7,
    "common_threshold_candidates": len(thresholds),
    "patient_threshold_records": len(patient),
    "baseline_records": len(baseline),
    "patient_oracle_records": len(oracle),
    "common_oracle_records": len(common_oracle),
    "operating_point_records": len(operating),
    "model_retraining": False,
    "model_inference_repeated": False,
    "test_labels_used_for_oracle_analysis": True,
    "deployment_threshold_selected": False,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS"
}

(OUT / "threshold_sensitivity_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(json.dumps(result, indent=2))

print("E02-D2d THRESHOLD SENSITIVITY COMPLETED")
