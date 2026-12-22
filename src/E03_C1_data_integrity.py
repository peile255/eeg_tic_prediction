import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
from collections import Counter

ROOT = Path.home() / "eeg_tic_prediction"
INCOMING = ROOT / "incoming/transfer_batch_01"
OUT = ROOT / "results/E03_C1_data_integrity"
MANIFEST = INCOMING / "audit/E03_data_manifest.csv"

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.json").unlink(missing_ok=True)
start = time.time()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)


with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
    manifest = list(csv.DictReader(stream))

counts = Counter(row["extension"].lower() for row in manifest)

assert len(manifest) == 162, "Unexpected manifest size"
assert len({row["filename"] for row in manifest}) == 162
assert counts == {".npz": 98, ".fif": 63, ".pkl": 1}

records = []
verified = []

print("=" * 70, flush=True)
print("E03-C1 DATASET INTEGRITY VERIFICATION", flush=True)
print("=" * 70, flush=True)

for row in manifest:
    name = row["filename"]
    ext = row["extension"].lower()

    assert Path(name).name == name, "Invalid filename"

    expected_size = int(row["size_bytes"])
    expected_hash = row["sha256"].lower()

    if ext == ".npz":
        destination = ROOT / "data/features" / name
        source = INCOMING / "features" / name
    else:
        destination = ROOT / "data/original" / name
        source = INCOMING / "original" / name

    if ext == ".fif" and not destination.exists():
        records.append({
            "filename": name,
            "extension": ext,
            "expected_size": expected_size,
            "actual_size": "",
            "expected_sha256": expected_hash,
            "actual_sha256": "",
            "status": "DEFERRED"
        })
        continue

    path = destination if destination.exists() else source

    actual_size = ""
    actual_hash = ""

    if not path.is_file():
        status = "MISSING"
    else:
        actual_size = path.stat().st_size
        actual_hash = sha256(path)

        status = (
            "PASS"
            if actual_size == expected_size
            and actual_hash == expected_hash
            else "FAIL"
        )

    records.append({
        "filename": name,
        "extension": ext,
        "expected_size": expected_size,
        "actual_size": actual_size,
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "status": status
    })

    print(f"{status:8s} {name}", flush=True)

    if status == "PASS":
        verified.append((path, destination, expected_hash))

write_csv(OUT / "file_integrity.csv", records)

status_counts = Counter(row["status"] for row in records)

required = [
    row for row in records
    if row["extension"] in {".npz", ".pkl"}
]

if len(required) != 99 or any(
    row["status"] != "PASS" for row in required
):
    raise RuntimeError(
        "Required data verification failed. No promotion performed."
    )

print("\nPROMOTING VERIFIED FILES", flush=True)

promoted = 0

for source, destination, expected_hash in verified:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if source != destination:
        if destination.exists():
            raise RuntimeError(
                f"Destination already exists: {destination}"
            )

        temporary = destination.with_name(
            destination.name + ".partial"
        )

        shutil.copy2(source, temporary)
        temporary.chmod(0o600)

        if sha256(temporary) != expected_hash:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Post-copy verification failed")

        temporary.replace(destination)
        promoted += 1

    destination.chmod(0o600)

audit_destination = ROOT / "audit/transfer_batch_01"
audit_destination.mkdir(parents=True, exist_ok=True)
audit_destination.chmod(0o700)

audit_records = []

for source in sorted((INCOMING / "audit").iterdir()):
    if source.is_file():
        destination = audit_destination / source.name
        shutil.copy2(source, destination)
        destination.chmod(0o600)

        source_hash = sha256(source)
        destination_hash = sha256(destination)

        if source_hash != destination_hash:
            raise RuntimeError("Audit file copy verification failed")

        audit_records.append({
            "filename": source.name,
            "sha256": destination_hash,
            "status": "COPY_PASS"
        })

write_csv(OUT / "audit_copy_integrity.csv", audit_records)

summary = {
    "status": "PASS",
    "manifest_files": len(manifest),
    "required_data_files": len(required),
    "verified_npz_files": sum(
        row["extension"] == ".npz"
        and row["status"] == "PASS"
        for row in records
    ),
    "verified_pkl_files": sum(
        row["extension"] == ".pkl"
        and row["status"] == "PASS"
        for row in records
    ),
    "file_status_counts": dict(status_counts),
    "promoted_files": promoted,
    "audit_files_copied": len(audit_records),
    "fif_verification_complete": all(
        row["status"] == "PASS"
        for row in records
        if row["extension"] == ".fif"
    ),
    "elapsed_seconds": round(time.time() - start, 3)
}

temporary = OUT / "summary.json.tmp"
temporary.write_text(json.dumps(summary, indent=2))
temporary.replace(OUT / "summary.json")

print(json.dumps(summary, indent=2), flush=True)
print("E03-C1 COMPLETED", flush=True)
