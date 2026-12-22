from pathlib import Path
from collections import Counter
from importlib.metadata import version
import csv
import json
import re
import os
import shutil
import sys

root = Path.cwd()
out = root / "results/Batch07/preflight"
out.mkdir(parents=True, exist_ok=True)

print("========== PROJECT PATH ==========")
print("Logical path:", root)
print("Physical path:", root.resolve())
print("Python:", sys.version)
print("Executable:", sys.executable)

# 1. Verified FIF manifest
print("\n========== FIF INTEGRITY ==========")

audit = root / "audit/FIF_transfer_status.csv"

with audit.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

counts = Counter(r["status"] for r in rows)

print("Audit status:", dict(counts))

assert len(rows) == 63
assert counts["VERIFIED"] == 63
assert len({r["filename"] for r in rows}) == 63

fif_root = root / "incoming/fif"
fif_files = sorted(fif_root.glob("*.fif"))

assert len(fif_files) == 63
assert {p.name for p in fif_files} == {
    r["filename"] for r in rows
}

total_bytes = 0

for r in rows:
    path = fif_root / r["filename"]

    assert path.is_file(), path
    assert path.stat().st_size == int(
        r["expected_bytes"]
    ), path

    assert r["actual_sha256"] == r["expected_sha256"]

    total_bytes += path.stat().st_size

print("FIF files:", len(fif_files))
print("FIF logical GiB:", total_bytes / 2**30)
print("Manifest and file sizes: PASS")

# 2. Historical NPZ inventory
print("\n========== HISTORICAL FEATURES ==========")

npz_files = sorted(
    (root / "data/features").rglob("*.npz")
)

for p in npz_files:
    print(
        p.relative_to(root),
        "|",
        p.stat().st_size,
        "bytes"
    )

print("NPZ files:", len(npz_files))
assert len(npz_files) == 98

# 3. Existing audit tables
print("\n========== EXISTING AUDIT TABLES ==========")

audit_files = sorted(
    p for p in (root / "audit").rglob("*")
    if p.is_file()
    and p.suffix.lower() in {
        ".csv", ".json", ".md", ".txt"
    }
)

for p in audit_files:
    print(p.relative_to(root))

# 4. Source code discovery
print("\n========== SOURCE CODE INVENTORY ==========")

excluded = {
    ".venv", ".git", "cache", "models",
    "incoming", "results", "__pycache__",
    "data", "logs"
}

keywords = re.compile(
    r"welch|periodogram|psd_array|"
    r"bandpower|sample_entropy|"
    r"pywt|wavedec|"
    r"MARK.?ON|MARK.?OFF|"
    r"sliding_window|window_size|"
    r"prediction_horizon",
    re.IGNORECASE
)

source_files = []
candidate_files = []

for directory, dirs, files in os.walk(root):

    dirs[:] = [
        d for d in dirs
        if d not in excluded
    ]

    for name in files:

        p = Path(directory) / name

        if p.suffix.lower() not in {
            ".py", ".ipynb", ".m", ".r"
        }:
            continue

        relative = str(p.relative_to(root))
        source_files.append(relative)

        if p.stat().st_size > 5_000_000:
            continue

        content = p.read_text(
            encoding="utf-8",
            errors="replace"
        )

        matches = sorted({
            m.group(0).lower()
            for m in keywords.finditer(content)
        })

        if matches:
            candidate_files.append({
                "path": relative,
                "keywords": matches
            })

print("Source files:", len(source_files))

for item in candidate_files:
    print(
        item["path"],
        "|",
        ", ".join(item["keywords"])
    )

# 5. Software environment
print("\n========== SOFTWARE VERSIONS ==========")

packages = [
    "numpy", "pandas", "scipy",
    "mne", "mne-icalabel",
    "PyWavelets", "scikit-learn",
    "lightgbm", "xgboost", "catboost",
    "matplotlib", "statsmodels",
    "antropy"
]

versions = {}

for package in packages:
    try:
        versions[package] = version(package)
    except Exception:
        versions[package] = "NOT INSTALLED"

    print(package, versions[package])

# 6. Storage
print("\n========== STORAGE ==========")

disk = shutil.disk_usage(root)

print("Filesystem total GiB:", disk.total / 2**30)
print("Filesystem free GiB:", disk.free / 2**30)

# 7. Previous experiment status
print("\n========== PREVIOUS EXPERIMENTS ==========")

previous = {}

for batch in [
    "Batch03", "Batch04A", "Batch04B",
    "Batch05", "Batch06", "Batch06B"
]:
    path = root / "results" / batch / "summary.json"

    if path.exists():
        obj = json.loads(path.read_text())
        previous[batch] = obj.get("status", "UNKNOWN")
    else:
        previous[batch] = "MISSING"

    print(batch, previous[batch])

assert all(v == "PASS" for v in previous.values())

summary = {
    "status": "PASS",
    "fif_files": len(fif_files),
    "fif_verified": counts["VERIFIED"],
    "fif_logical_bytes": total_bytes,
    "npz_files": len(npz_files),
    "audit_files": len(audit_files),
    "source_files": len(source_files),
    "candidate_source_files": candidate_files,
    "software_versions": versions,
    "previous_batches": previous,
    "clinical_timestamp_verified": False,
    "feature_channel_mapping_verified": False,
    "raw_signal_modified": False,
    "new_model_fits": 0
}

(out / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== PREFLIGHT SUMMARY ==========")
print(json.dumps(summary, indent=2))
