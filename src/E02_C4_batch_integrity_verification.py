from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import time

ROOT = Path.home() / "eeg_tic_prediction"
MODEL_ROOT = ROOT / "models" / "legacy"
AUDIT = ROOT / "audit"

MANIFEST = AUDIT / "E02_C2_all_fold_manifest.csv"
OUTPUT = AUDIT / "E02_C4_all_fold_integrity.csv"
SUMMARY = AUDIT / "E02_C4_integrity_summary.json"

EXPECTED_FILES = 1862
EXPECTED_FOLDS = 14
EXPECTED_BYTES = 9292186203

start = time.perf_counter()

print("=" * 70)
print("E02-C4 BATCH SHA256 INTEGRITY VERIFICATION")
print("=" * 70)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


with MANIFEST.open(
    encoding="utf-8-sig", newline=""
) as handle:
    manifest = list(csv.DictReader(handle))

expected_paths = {
    row["relative_path"] for row in manifest
}

expected_folds = {
    row["fold"] for row in manifest
}

manifest_bytes = sum(
    int(row["size_bytes"]) for row in manifest
)

assert len(manifest) == EXPECTED_FILES
assert len(expected_paths) == EXPECTED_FILES
assert len(expected_folds) == EXPECTED_FOLDS
assert manifest_bytes == EXPECTED_BYTES

print("Manifest files:", len(manifest))
print("Manifest folds:", len(expected_folds))
print("Manifest bytes:", manifest_bytes)

records = []

for i, row in enumerate(manifest, start=1):

    relative_path = row["relative_path"]
    path = MODEL_ROOT / relative_path

    expected_size = int(row["size_bytes"])
    expected_hash = row["sha256"].lower()

    record = {
        "fold": row["fold"],
        "relative_path": relative_path,
        "expected_size_bytes": expected_size,
        "actual_size_bytes": "",
        "expected_sha256": expected_hash,
        "actual_sha256": "",
        "status": "",
        "error": ""
    }

    try:

        if not path.is_file():
            record["status"] = "MISSING"

        else:

            actual_size = path.stat().st_size
            record["actual_size_bytes"] = actual_size

            if actual_size != expected_size:
                record["status"] = "SIZE_MISMATCH"

            else:

                actual_hash = sha256_file(path)
                record["actual_sha256"] = actual_hash

                record["status"] = (
                    "PASS"
                    if actual_hash == expected_hash
                    else "HASH_MISMATCH"
                )

    except Exception as exc:

        record["status"] = "ERROR"
        record["error"] = str(exc)

    records.append(record)

    if i % 100 == 0 or i == len(manifest):

        print(
            f"Verified {i}/{len(manifest)} files",
            flush=True
        )

    if record["status"] != "PASS":

        print(
            record["status"],
            relative_path,
            flush=True
        )

actual_paths = {
    path.relative_to(MODEL_ROOT).as_posix()
    for path in MODEL_ROOT.rglob("*")
    if path.is_file()
}

extra_paths = sorted(
    actual_paths - expected_paths
)

with OUTPUT.open(
    "w", encoding="utf-8", newline=""
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)

print("\n========== FOLD SUMMARY ==========")

fold_results = []

for fold in sorted(
    expected_folds,
    key=lambda name: int(name.removeprefix("fold_p"))
):

    rows = [
        row for row in records
        if row["fold"] == fold
    ]

    passed = sum(
        row["status"] == "PASS"
        for row in rows
    )

    fold_results.append({
        "fold": fold,
        "expected_files": len(rows),
        "passed_files": passed,
        "failed_files": len(rows) - passed
    })

    print(
        f"{fold}: {passed}/{len(rows)} passed"
    )

counts = Counter(
    row["status"] for row in records
)

passed = counts["PASS"]
failed = len(records) - passed

verified_bytes = sum(
    row["expected_size_bytes"]
    for row in records
    if row["status"] == "PASS"
)

success = (
    passed == EXPECTED_FILES
    and failed == 0
    and len(extra_paths) == 0
    and verified_bytes == EXPECTED_BYTES
)

summary = {
    "expected_folds": EXPECTED_FOLDS,
    "expected_files": EXPECTED_FILES,
    "actual_files": len(actual_paths),
    "passed_files": passed,
    "failed_files": failed,
    "extra_files": len(extra_paths),
    "extra_paths": extra_paths,
    "verified_bytes": verified_bytes,
    "expected_bytes": EXPECTED_BYTES,
    "status_counts": dict(counts),
    "fold_results": fold_results,
    "elapsed_seconds": round(
        time.perf_counter() - start, 3
    ),
    "status": "PASS" if success else "FAIL"
}

SUMMARY.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n========== INTEGRITY SUMMARY ==========")
print("Expected files:", EXPECTED_FILES)
print("Actual files:", len(actual_paths))
print("Passed files:", passed)
print("Failed files:", failed)
print("Extra files:", len(extra_paths))
print("Verified bytes:", verified_bytes)
print("Elapsed seconds:", summary["elapsed_seconds"])

if success:
    print("ALL MODEL FILES PASSED SHA256 VERIFICATION")
else:
    print("INTEGRITY VERIFICATION FAILED")
    raise SystemExit(1)

print("E02-C4 BATCH INTEGRITY VERIFICATION COMPLETED")
