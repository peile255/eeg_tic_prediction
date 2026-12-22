from pathlib import Path
import gc
import json
import time
import traceback

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

ROOT = Path.home() / "eeg_tic_prediction"
MODEL_ROOT = ROOT / "models" / "legacy"
OUTPUT = ROOT / "results" / "E02_C6_oof_recovery"

OUTPUT.mkdir(parents=True, exist_ok=True)

recovery = json.loads(
    (
        ROOT / "results"
        / "E02_C5_model_recovery"
        / "recovery_summary.json"
    ).read_text()
)

assert recovery["status"] == "PASS"
assert recovery["passed_folds"] == 14
assert recovery["registered_model_records"] == 55

folds = sorted(
    MODEL_ROOT.glob("fold_p*"),
    key=lambda p: int(p.name.removeprefix("fold_p"))
)

assert len(folds) == 14

metric_records = []
audit_records = []
threshold_records = []

start = time.perf_counter()

print("=" * 70)
print("E02-C6 ALL-FOLD OOF RECOVERY")
print("=" * 70)


def evaluate(y, probability, threshold):

    predicted = (
        probability > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(
            y, predicted
        ),
        "precision": precision_score(
            y, predicted, zero_division=0
        ),
        "recall": recall_score(
            y, predicted, zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "f1": f1_score(
            y, predicted, zero_division=0
        ),
        "mcc": matthews_corrcoef(y, predicted),
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(
            y, probability
        ),
        "brier_score": brier_score_loss(
            y, probability
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def save_results():

    pd.DataFrame(metric_records).to_csv(
        OUTPUT / "all_model_oof_metrics.csv",
        index=False
    )

    pd.DataFrame(audit_records).to_csv(
        OUTPUT / "oof_recovery_audit.csv",
        index=False
    )

    pd.DataFrame(threshold_records).to_csv(
        OUTPUT / "best_model_threshold_audit.csv",
        index=False
    )


for fold_path in folds:

    fold = fold_path.name

    print("\n" + "=" * 70)
    print("Processing:", fold, flush=True)
    print("=" * 70)

    predictor = None
    X = None
    y = None

    try:

        predictor = TabularPredictor.load(
            str(fold_path),
            require_version_match=True,
            require_py_version_match=True
        )

        X, y = predictor.load_data_internal(
            data="train"
        )

        assert X.index.equals(y.index)
        assert y.index.is_unique
        assert set(y.unique()) == {0, 1}

        labels = y.to_numpy(dtype=int)

        best_model = predictor.model_best

        saved_threshold = float(
            predictor.decision_threshold
        )

        leaderboard = predictor.leaderboard(
            silent=True
        ).set_index("model")

        registered = predictor.model_names()

        for model in registered:

            audit = {
                "fold": fold,
                "model": model,
                "is_best_model": model == best_model,
                "status": "FAIL"
            }

            try:

                oof = predictor.predict_proba_oof(
                    model=model,
                    transformed=False
                )

                assert isinstance(oof, pd.DataFrame)
                assert oof.index.is_unique
                assert 1 in oof.columns
                assert len(oof) == len(y)

                assert y.index.difference(
                    oof.index
                ).empty

                assert oof.index.difference(
                    y.index
                ).empty

                probability = (
                    oof.reindex(y.index)[1]
                    .to_numpy(dtype=float)
                )

                assert np.isfinite(probability).all()

                assert (
                    (probability >= 0)
                    & (probability <= 1)
                ).all()

                historical_f1 = float(
                    leaderboard.loc[
                        model, "score_val"
                    ]
                )

                default_metrics = evaluate(
                    labels, probability, 0.5
                )

                saved_metrics = evaluate(
                    labels,
                    probability,
                    saved_threshold
                )

                f1_difference = abs(
                    default_metrics["f1"]
                    - historical_f1
                )

                for protocol, metrics in [
                    (
                        "Default_0.5",
                        default_metrics
                    ),
                    (
                        "Saved_Predictor_Threshold",
                        saved_metrics
                    )
                ]:

                    metric_records.append({
                        "fold": fold,
                        "model": model,
                        "is_best_model": (
                            model == best_model
                        ),
                        "threshold_protocol": protocol,
                        "n_samples": len(labels),
                        "n_positive": int(labels.sum()),
                        "positive_rate": float(
                            labels.mean()
                        ),
                        "historical_f1": historical_f1,
                        **metrics
                    })

                audit.update({
                    "n_samples": len(labels),
                    "historical_f1": historical_f1,
                    "recovered_f1_at_0.5": (
                        default_metrics["f1"]
                    ),
                    "absolute_f1_difference": (
                        f1_difference
                    ),
                    "roc_auc": (
                        default_metrics["roc_auc"]
                    ),
                    "average_precision": (
                        default_metrics[
                            "average_precision"
                        ]
                    ),
                    "status": (
                        "PASS"
                        if f1_difference <= 1e-8
                        else "REVIEW"
                    )
                })

                if model == best_model:

                    candidates = np.unique(
                        np.append(
                            np.linspace(
                                0.01, 0.99, 99
                            ),
                            saved_threshold
                        )
                    )

                    sweep = []

                    for threshold in candidates:

                        score = f1_score(
                            labels,
                            probability > threshold,
                            zero_division=0
                        )

                        sweep.append({
                            "fold": fold,
                            "model": model,
                            "threshold": float(
                                threshold
                            ),
                            "f1": float(score)
                        })

                    pd.DataFrame(sweep).to_csv(
                        OUTPUT
                        / f"{fold}_threshold_sweep.csv",
                        index=False
                    )

                    optimum = max(
                        sweep,
                        key=lambda row: (
                            row["f1"],
                            -abs(
                                row["threshold"]
                                - saved_threshold
                            )
                        )
                    )

                    threshold_records.append({
                        "fold": fold,
                        "best_model": best_model,
                        "saved_threshold": (
                            saved_threshold
                        ),
                        "grid_optimal_threshold": (
                            optimum["threshold"]
                        ),
                        "f1_default": (
                            default_metrics["f1"]
                        ),
                        "f1_saved": (
                            saved_metrics["f1"]
                        ),
                        "f1_grid_optimal": (
                            optimum["f1"]
                        ),
                        "f1_gain_saved_vs_default": (
                            saved_metrics["f1"]
                            - default_metrics["f1"]
                        ),
                        "f1_gap_to_grid_optimum": (
                            optimum["f1"]
                            - saved_metrics["f1"]
                        )
                    })

                print(
                    f"{model}: "
                    f"AUC={default_metrics['roc_auc']:.6f}, "
                    f"AP={default_metrics['average_precision']:.6f}, "
                    f"F1={default_metrics['f1']:.6f}, "
                    f"{audit['status']}",
                    flush=True
                )

            except Exception as exc:

                audit["error"] = str(exc)
                traceback.print_exc()

            audit_records.append(audit)

    except Exception as exc:

        audit_records.append({
            "fold": fold,
            "model": "__FOLD__",
            "status": "FAIL",
            "error": str(exc)
        })

        traceback.print_exc()

    finally:

        save_results()

        del predictor, X, y

        gc.collect()


audit_df = pd.DataFrame(audit_records)

metrics_df = pd.DataFrame(metric_records)

best_df = metrics_df.loc[
    metrics_df["is_best_model"] == True
].copy()

best_df.to_csv(
    OUTPUT / "best_model_oof_metrics.csv",
    index=False
)

metric_columns = [
    "roc_auc",
    "average_precision",
    "f1",
    "precision",
    "recall",
    "specificity",
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "brier_score"
]

aggregate = (
    best_df.groupby("threshold_protocol")[
        metric_columns
    ]
    .agg(["mean", "std", "median", "min", "max"])
)

aggregate.to_csv(
    OUTPUT / "best_model_oof_descriptive_summary.csv"
)

passed = int(
    (audit_df["status"] == "PASS").sum()
)

review = int(
    (audit_df["status"] == "REVIEW").sum()
)

failed = int(
    (audit_df["status"] == "FAIL").sum()
)

success = (
    passed == 55
    and review == 0
    and failed == 0
    and len(metric_records) == 110
    and len(threshold_records) == 14
)

summary = {
    "expected_folds": 14,
    "expected_models": 55,
    "audited_model_records": len(audit_records),
    "passed_models": passed,
    "review_models": review,
    "failed_models": failed,
    "metric_records": len(metric_records),
    "best_model_records": len(best_df),
    "threshold_audits": len(threshold_records),
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS" if success else "REVIEW"
}

(OUTPUT / "oof_recovery_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== BEST MODEL OOF SUMMARY ==========")

print(
    best_df[
        [
            "fold",
            "model",
            "threshold_protocol",
            "threshold",
            "roc_auc",
            "average_precision",
            "f1",
            "recall",
            "specificity"
        ]
    ].to_string(index=False)
)

print("\n========== AGGREGATE OOF METRICS ==========")
print(aggregate.to_string())

print("\n========== RECOVERY SUMMARY ==========")
print(json.dumps(summary, indent=2))

if not success:
    raise SystemExit(1)

print("ALL HISTORICAL OOF SCORES RECOVERED")
print("E02-C6 ALL-FOLD OOF RECOVERY COMPLETED")
