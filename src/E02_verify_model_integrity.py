from pathlib import Path
import csv
import hashlib

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "legacy" / "fold_p1"
MANIFEST = ROOT / "audit" / "E02_fold_p1_manifest.csv"
OUTPUT = ROOT / "audit" / "E02_fold_p1_integrity.csv"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

results = []
expected_paths = set()

for record in records:
    relative_path = record["relative_path"]
    expected_paths.add(relative_path)

    path = MODEL / relative_path
    expected_size = int(record["size_bytes"])
    expected_hash = record["sha256"]

    exists = path.is_file()
    actual_size = path.stat().st_size if exists else -1
    actual_hash = sha256_file(path) if exists else ""

    passed = (
        exists
        and actual_size == expected_size
        and actual_hash == expected_hash
    )

    results.append({
        "relative_path": relative_path,
        "expected_size": expected_size,
        "actual_size": actual_size,
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "status": "PASS" if passed else "FAIL"
    })

    print(f"{'PASS' if passed else 'FAIL'}: {relative_path}")

actual_paths = {
    p.relative_to(MODEL).as_posix()
    for p in MODEL.rglob("*")
    if p.is_file()
}

extra_files = actual_paths - expected_paths

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

passed_count = sum(r["status"] == "PASS" for r in results)
failed_count = len(results) - passed_count

print("\n========== INTEGRITY SUMMARY ==========")
print("Expected files:", len(records))
print("Actual files:", len(actual_paths))
print("Passed files:", passed_count)
print("Failed files:", failed_count)
print("Unexpected files:", len(extra_files))
print("Expected bytes:", sum(int(r["size_bytes"]) for r in records))
print("Actual bytes:", sum(p.stat().st_size for p in MODEL.rglob("*") if p.is_file()))

if failed_count == 0 and not extra_files:
    print("MODEL INTEGRITY VERIFICATION PASSED")
else:
    print("MODEL INTEGRITY VERIFICATION FAILED")
    raise SystemExit(1)
