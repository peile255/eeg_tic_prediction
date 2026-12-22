from pathlib import Path
import gc
import json
import time
import traceback

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

ROOT = Path.home() / "eeg_tic_prediction"
MODEL_ROOT = ROOT / "models" / "legacy"
OUTPUT = ROOT / "results" / "E02_C5_model_recovery"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 20260810
SMOKE_TEST_SIZE = 32

integrity = json.loads(
    (ROOT / "audit" / "E02_C4_integrity_summary.json")
    .read_text()
)

assert integrity["status"] == "PASS"
assert integrity["passed_files"] == 1862
assert integrity["failed_files"] == 0

split_audit = pd.read_csv(
    ROOT / "audit" / "E02_C1_all_fold_verification.csv"
).set_index("fold")

folds = sorted(
    MODEL_ROOT.glob("fold_p*"),
    key=lambda p: int(p.name.removeprefix("fold_p"))
)

assert len(folds) == 14

fold_records = []
model_records = []
leaderboards = []
inference_records = []
model_details = []

experiment_start = time.perf_counter()

print("=" * 70)
print("E02-C5 ALL-FOLD MODEL RECOVERY")
print("=" * 70)
print("Expected folds:", len(folds))
print("Random seed:", SEED)


def save_results():

    pd.DataFrame(fold_records).to_csv(
        OUTPUT / "fold_recovery_summary.csv",
        index=False
    )

    pd.DataFrame(model_records).to_csv(
        OUTPUT / "registered_models.csv",
        index=False
    )

    pd.DataFrame(inference_records).to_csv(
        OUTPUT / "inference_status.csv",
        index=False
    )

    if leaderboards:

        pd.concat(
            leaderboards,
            ignore_index=True
        ).to_csv(
            OUTPUT / "historical_leaderboards.csv",
            index=False
        )

    (OUTPUT / "model_details.json").write_text(
        json.dumps(
            model_details,
            indent=2,
            default=str
        )
    )


for fold_path in folds:

    fold = fold_path.name
    fold_start = time.perf_counter()

    predictor = None
    X = None
    y = None
    sample = None

    record = {
        "fold": fold,
        "held_out_patient": fold.removeprefix("fold_"),
        "status": "FAIL"
    }

    print("\n" + "=" * 70)
    print("Recovering:", fold, flush=True)
    print("=" * 70)

    try:

        load_start = time.perf_counter()

        predictor = TabularPredictor.load(
            str(fold_path),
            require_version_match=True,
            require_py_version_match=True
        )

        record["load_seconds"] = (
            time.perf_counter() - load_start
        )

        registered = predictor.model_names()

        physical = sorted(
            p.name
            for p in (fold_path / "models").iterdir()
            if p.is_dir()
        )

        unregistered = sorted(
            set(physical) - set(registered)
        )

        best_model = predictor.model_best

        threshold = float(
            predictor.decision_threshold
        )

        record.update({
            "label": predictor.label,
            "problem_type": predictor.problem_type,
            "eval_metric": predictor.eval_metric.name,
            "best_model": best_model,
            "decision_threshold": threshold,
            "registered_models": len(registered),
            "physical_model_directories": len(physical),
            "unregistered_directories": len(unregistered)
        })

        assert best_model in registered
        assert 0 <= threshold <= 1

        leaderboard = predictor.leaderboard(
            silent=True
        ).copy()

        leaderboard.insert(0, "fold", fold)

        leaderboards.append(leaderboard)

        best_row = leaderboard.loc[
            leaderboard["model"] == best_model
        ]

        if not best_row.empty:

            record["best_internal_score"] = float(
                best_row.iloc[0]["score_val"]
            )

        X, y = predictor.load_data_internal(
            data="train"
        )

        assert X.index.equals(y.index)
        assert X.index.is_unique
        assert X.shape[1] == 130

        assert len(X) == int(
            split_audit.loc[fold, "training_samples"]
        )

        assert int((y == 1).sum()) == int(
            split_audit.loc[fold, "training_positive"]
        )

        record.update({
            "training_samples": len(X),
            "training_features": X.shape[1],
            "training_positive": int((y == 1).sum()),
            "training_negative": int((y == 0).sum()),
            "training_positive_rate": float(
                (y == 1).mean()
            ),
            "missing_feature_values": int(
                X.isna().sum().sum()
            )
        })

        sample = X.sample(
            n=min(SMOKE_TEST_SIZE, len(X)),
            random_state=SEED
        )

        info = predictor.info()

        info_models = info.get(
            "model_info", {}
        )

        inference_passed = 0

        for model_name in registered:

            model_info = info_models.get(
                model_name, {}
            )

            model_records.append({
                "fold": fold,
                "model": model_name,
                "is_best_model": (
                    model_name == best_model
                ),
                "model_type": model_info.get(
                    "model_type"
                ),
                "num_features": model_info.get(
                    "num_features"
                ),
                "fit_time": model_info.get(
                    "fit_time"
                ),
                "predict_time": model_info.get(
                    "predict_time"
                ),
                "val_score": model_info.get(
                    "val_score"
                )
            })

            model_details.append({
                "fold": fold,
                "model": model_name,
                "details": model_info
            })

            inference_start = time.perf_counter()

            inference = {
                "fold": fold,
                "model": model_name,
                "test_samples": len(sample),
                "status": "FAIL"
            }

            try:

                proba = predictor.predict_proba(
                    sample,
                    model=model_name
                )

                values = np.asarray(
                    proba,
                    dtype=float
                )

                assert values.shape == (
                    len(sample), 2
                )

                assert np.isfinite(values).all()

                assert (
                    (values >= -1e-8)
                    & (values <= 1 + 1e-8)
                ).all()

                assert np.allclose(
                    values.sum(axis=1),
                    1.0,
                    atol=1e-6
                )

                inference["status"] = "PASS"

                inference_passed += 1

            except Exception as exc:

                inference["error"] = str(exc)

            inference["elapsed_seconds"] = (
                time.perf_counter()
                - inference_start
            )

            inference_records.append(inference)

            print(
                model_name,
                inference["status"],
                flush=True
            )

        record["inference_passed"] = (
            inference_passed
        )

        record["inference_failed"] = (
            len(registered) - inference_passed
        )

        record["unregistered_names"] = (
            ";".join(unregistered)
        )

        record["status"] = (
            "PASS"
            if inference_passed == len(registered)
            else "REVIEW"
        )

    except Exception as exc:

        record["error"] = str(exc)

        traceback.print_exc()

    finally:

        record["elapsed_seconds"] = round(
            time.perf_counter() - fold_start,
            3
        )

        fold_records.append(record)

        print(
            json.dumps(
                record,
                indent=2,
                default=str
            ),
            flush=True
        )

        save_results()

        del predictor, X, y, sample

        gc.collect()


results = pd.DataFrame(fold_records)

passed = int(
    (results["status"] == "PASS").sum()
)

review = int(
    (results["status"] == "REVIEW").sum()
)

failed = int(
    (results["status"] == "FAIL").sum()
)

summary = {
    "expected_folds": 14,
    "audited_folds": len(results),
    "passed_folds": passed,
    "review_folds": review,
    "failed_folds": failed,
    "registered_model_records": len(model_records),
    "inference_tests": len(inference_records),
    "inference_passed": sum(
        r["status"] == "PASS"
        for r in inference_records
    ),
    "inference_failed": sum(
        r["status"] != "PASS"
        for r in inference_records
    ),
    "elapsed_seconds": round(
        time.perf_counter() - experiment_start,
        3
    ),
    "status": (
        "PASS"
        if passed == 14
        else "REVIEW"
    )
}

(OUTPUT / "recovery_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== ALL-FOLD RECOVERY SUMMARY ==========")

print(json.dumps(summary, indent=2))

if passed == 14:

    print("ALL HISTORICAL PREDICTORS RECOVERED")

else:

    print("ADDITIONAL REVIEW REQUIRED")

    raise SystemExit(1)

print("E02-C5 ALL-FOLD MODEL RECOVERY COMPLETED")
