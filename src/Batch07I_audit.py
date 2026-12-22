from pathlib import Path
from collections import Counter
from itertools import product
import csv
import json
import re
import sys
import time

import numpy as np
import pandas as pd
import mne

ROOT = Path.cwd()
OUT = ROOT / "results/Batch07I"
TASKS = OUT / "tasks"
FIF = ROOT / "incoming/fif"
FEATURES = ROOT / "data/features"

OUT.mkdir(parents=True, exist_ok=True)
TASKS.mkdir(parents=True, exist_ok=True)

mne.set_log_level("ERROR")

def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False)
    )
    tmp.replace(path)

def patient_id(path):
    return int(
        re.search(r"patient(\d+)", path.name).group(1)
    )

def decode_description(value):
    value = str(value)
    try:
        decoded = value.encode("latin1").decode("gbk")
        return decoded
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value

def marker_type(value):
    text = decode_description(value).upper()
    text = re.sub(r"[^A-Z]", "", text)

    if text == "MARKON":
        return "ON"
    if text == "MARKOFF":
        return "OFF"

    return "OTHER"

def prepare():

    audit = pd.read_csv(
        ROOT / "audit/FIF_transfer_status.csv"
    )

    assert len(audit) == 63
    assert audit.status.eq("VERIFIED").all()
    assert audit.filename.is_unique

    paths = sorted(
        FIF.glob("*.fif"),
        key=patient_id
    )

    assert len(paths) == 63

    expected = audit.set_index("filename")

    records = []

    for task, path in enumerate(paths):

        row = expected.loc[path.name]

        assert path.stat().st_size == int(
            row.expected_bytes
        )

        assert row.actual_sha256 == row.expected_sha256

        records.append({
            "task": task,
            "patient": patient_id(path),
            "filename": path.name,
            "bytes": path.stat().st_size
        })

    pd.DataFrame(records).to_csv(
        OUT / "patient_tasks.csv",
        index=False
    )

    print("PREP PASS:", len(records), "patients")

def load_labels(path):

    with np.load(path, allow_pickle=False) as obj:

        keys = [
            k for k in obj.files
            if k.lower() in {
                "label", "labels",
                "class_label", "class_labels",
                "y"
            }
        ]

        if len(keys) != 1:
            raise ValueError(
                f"Ambiguous label keys: {obj.files}"
            )

        y = np.asarray(obj[keys[0]]).reshape(-1)

        assert np.isin(y, [0, 1]).all()

        return y.astype(np.int8)

def run_patient(task):

    started = time.time()

    manifest = pd.read_csv(
        OUT / "patient_tasks.csv"
    )

    row = manifest.iloc[task]

    pid = int(row.patient)
    path = FIF / row.filename

    dest = TASKS / f"{task:03d}"
    dest.mkdir(parents=True, exist_ok=True)

    # Prevent stale success markers after a failed rerun.
    (dest / "summary.json").unlink(missing_ok=True)

    print("START PATIENT:", pid, flush=True)

    raw = mne.io.read_raw_fif(
        path,
        preload=False,
        verbose="ERROR"
    )

    sfreq = float(raw.info["sfreq"])
    n_samples = int(raw.n_times)
    duration = n_samples / sfreq

    channel_names = list(raw.ch_names)
    channel_types = raw.get_channel_types()

    assert len(channel_names) == len(set(channel_names))

    standard19 = {
        "FP1", "FP2", "F3", "F4",
        "C3", "C4", "P3", "P4",
        "O1", "O2", "F7", "F8",
        "T3", "T4", "T5", "T6",
        "FZ", "CZ", "PZ"
    }

    channels = []

    for idx, (name, kind) in enumerate(
        zip(channel_names, channel_types)
    ):

        upper = name.strip().upper()

        channels.append({
            "patient": pid,
            "index": idx,
            "channel": name,
            "mne_type": kind,
            "standard19": upper in standard19,
            "spo2_candidate": (
                "SPO2" in upper
                or "SAO2" in upper
            ),
            "marked_bad": name in raw.info["bads"]
        })

    pd.DataFrame(channels).to_csv(
        dest / "channels.csv",
        index=False
    )

    # B07D: annotation times in the recording frame.
    annotations = []

    for onset, length, desc in zip(
        raw.annotations.onset,
        raw.annotations.duration,
        raw.annotations.description
    ):

        relative = float(onset - raw.first_time)

        annotations.append({
            "onset_seconds": relative,
            "duration_seconds": float(length),
            "marker": marker_type(desc),
            "description": decode_description(desc)
        })

    annotations.sort(
        key=lambda x: x["onset_seconds"]
    )

    marker_counts = Counter(
        a["marker"] for a in annotations
    )

    description_counts = Counter(
        a["description"] for a in annotations
    )

    # Keep exact annotation times in the private project.
    pd.DataFrame(
        annotations,
        columns=[
            "onset_seconds", "duration_seconds",
            "marker", "description"
        ]
    ).to_csv(
        dest / "annotations_private.csv",
        index=False
    )

    # Candidate pairing, not clinically verified events.
    pending = None
    unmatched_on = 0
    unmatched_off = 0
    pairs = []

    for a in annotations:

        t = a["onset_seconds"]

        if a["marker"] == "ON":

            if pending is not None:
                unmatched_on += 1

            pending = t

        elif a["marker"] == "OFF":

            if pending is None:
                unmatched_off += 1

            elif t >= pending:

                pairs.append((pending, t))
                pending = None

            else:
                unmatched_off += 1

    if pending is not None:
        unmatched_on += 1

    valid_pairs = [
        (a, b) for a, b in pairs
        if 0 <= a <= b <= duration
    ]

    invalid_pairs = len(pairs) - len(valid_pairs)

    # Candidate time-axis reconstruction.
    # W=20s, step=1s, H=1s or 20s.
    alignment = []
    comparisons = []

    for horizon in [1, 20]:

        feature_path = (
            FEATURES /
            f"patient{pid}_20_1_{horizon}.npz"
        )

        if not feature_path.exists():
            continue

        y = load_labels(feature_path)
        n = len(y)

        expected_n = max(
            0,
            int(np.floor(duration - 20 - horizon)) + 1
        )

        alignment.append({
            "patient": pid,
            "horizon": horizon,
            "historical_windows": n,
            "candidate_windows": expected_n,
            "window_count_difference": n - expected_n,
            "historical_positive": int(y.sum()),
            "duration_seconds": duration
        })

        # Candidate feature-window origin offsets.
        # This is exploratory reconstruction, not
        # a validated historical timestamp mapping.
        offsets = sorted(set([
            0, 1, 5, 10, 20,
            max(0, expected_n - n)
        ]))

        starts = np.array(
            [a for a, b in valid_pairs],
            dtype=float
        )

        ends = np.array(
            [b for a, b in valid_pairs],
            dtype=float
        )

        for offset, rule in product(
            offsets,
            ["ONSET", "INTERVAL", "INTERVAL_POINT"]
        ):

            target_start = (
                np.arange(n, dtype=float)
                + offset + 20
            )

            target_end = target_start + horizon

            valid = target_end <= duration + 1e-9

            pred = np.zeros(n, dtype=bool)

            for a, b in zip(starts, ends):

                if rule == "ONSET":
                    hit = (
                        (target_start <= a)
                        & (a < target_end)
                    )

                elif rule == "INTERVAL":

                    if b <= a:
                        continue

                    hit = (
                        (a < target_end)
                        & (b > target_start)
                    )

                else:

                    if b == a:
                        hit = (
                            (target_start <= a)
                            & (a < target_end)
                        )
                    else:
                        hit = (
                            (a < target_end)
                            & (b > target_start)
                        )

                pred |= hit

            yy = y[valid].astype(bool)
            pp = pred[valid]

            tp = int((yy & pp).sum())
            fp = int((~yy & pp).sum())
            fn = int((yy & ~pp).sum())
            tn = int((~yy & ~pp).sum())

            denom = 2 * tp + fp + fn

            comparisons.append({
                "patient": pid,
                "horizon": horizon,
                "offset_seconds": offset,
                "rule": rule,
                "evaluated_windows": int(valid.sum()),
                "excluded_windows": int((~valid).sum()),
                "historical_positive": int(yy.sum()),
                "candidate_positive": int(pp.sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "agreement": (
                    (tp + tn) / len(yy)
                    if len(yy) else None
                ),
                "positive_f1": (
                    2 * tp / denom
                    if denom else None
                ),
                "exact_match": bool(
                    len(yy) == n
                    and np.array_equal(yy, pp)
                )
            })

    pd.DataFrame(
        alignment,
        columns=[
            "patient", "horizon",
            "historical_windows", "candidate_windows",
            "window_count_difference",
            "historical_positive", "duration_seconds"
        ]
    ).to_csv(
        dest / "window_alignment.csv",
        index=False
    )

    pd.DataFrame(
        comparisons,
        columns=[
            "patient", "horizon", "offset_seconds",
            "rule", "evaluated_windows",
            "excluded_windows", "historical_positive",
            "candidate_positive", "tp", "fp", "fn",
            "tn", "agreement", "positive_f1",
            "exact_match"
        ]
    ).to_csv(
        dest / "candidate_labels.csv",
        index=False
    )

    summary = {
        "status": "PASS",
        "task": task,
        "patient": pid,
        "sfreq": sfreq,
        "n_samples": n_samples,
        "duration_hours": duration / 3600,
        "first_sample": int(raw.first_samp),
        "first_time": float(raw.first_time),
        "channels": len(channel_names),
        "eeg_typed_channels": channel_types.count("eeg"),
        "standard19_present": sum(
            x["standard19"] for x in channels
        ),
        "spo2_candidates": sum(
            x["spo2_candidate"] for x in channels
        ),
        "channel_order": channel_names,
        "annotations": len(annotations),
        "annotation_types": len(description_counts),
        "marker_on": marker_counts["ON"],
        "marker_off": marker_counts["OFF"],
        "candidate_pairs": len(pairs),
        "zero_duration_pairs": sum(
            a == b for a, b in pairs
        ),
        "unmatched_on": unmatched_on,
        "unmatched_off": unmatched_off,
        "invalid_pairs": invalid_pairs,
        "out_of_bounds_annotations": sum(
            a["onset_seconds"] < -1e-9
            or a["onset_seconds"]
            + a["duration_seconds"] > duration + 1e-9
            for a in annotations
        ),
        "historical_label_files": len(alignment),
        "candidate_comparisons": len(comparisons),
        "clinical_timestamp_verified": False,
        "feature_channel_mapping_verified": False,
        "elapsed_seconds": time.time() - started
    }

    raw.close()

    save_json(dest / "summary.json", summary)

    print(
        "PASS PATIENT:", pid,
        "| channels:", summary["channels"],
        "| annotations:", summary["annotations"],
        "| candidate pairs:", summary["candidate_pairs"],
        "| label files:", len(alignment),
        flush=True
    )

def report():

    summaries = []

    for task in range(63):

        path = TASKS / f"{task:03d}" / "summary.json"

        obj = json.loads(path.read_text())

        assert obj["status"] == "PASS"
        assert obj["task"] == task

        summaries.append(obj)

    assert len({
        s["patient"] for s in summaries
    }) == 63

    meta = pd.DataFrame(summaries)

    meta.drop(
        columns=["channel_order"]
    ).to_csv(
        OUT / "patient_metadata.csv",
        index=False
    )

    for name in [
        "channels",
        "window_alignment",
        "candidate_labels"
    ]:

        frames = [
            pd.read_csv(
                TASKS / f"{task:03d}" / f"{name}.csv"
            )
            for task in range(63)
        ]

        combined = pd.concat(
            frames,
            ignore_index=True
        )

        combined.to_csv(
            OUT / f"all_{name}.csv",
            index=False
        )

    labels = pd.read_csv(
        OUT / "all_candidate_labels.csv"
    )

    alignment = pd.read_csv(
        OUT / "all_window_alignment.csv"
    )

    # Common candidate settings across patients.
    # Do not select a separate best offset per patient
    # and call it a validated reconstruction.
    grouped = (
        labels.groupby([
            "horizon", "offset_seconds", "rule"
        ])
        .agg(
            patients=("patient", "nunique"),
            macro_positive_f1=("positive_f1", "mean"),
            macro_agreement=("agreement", "mean"),
            exact_matches=("exact_match", "sum"),
            excluded_windows=("excluded_windows", "sum")
        )
        .reset_index()
    )

    grouped.to_csv(
        OUT / "candidate_protocol_summary.csv",
        index=False
    )

    order_counts = Counter(
        tuple(s["channel_order"])
        for s in summaries
    )

    save_json(
        OUT / "channel_order_summary.json",
        [
            {
                "patients": count,
                "channels": list(order)
            }
            for order, count in order_counts.items()
        ]
    )

    summary = {
        "status": "PASS",
        "patients": len(meta),
        "total_recording_hours": float(
            meta.duration_hours.sum()
        ),
        "sampling_rates": sorted(
            meta.sfreq.unique().tolist()
        ),
        "channel_counts": {
            str(k): int(v)
            for k, v in
            meta.channels.value_counts().items()
        },
        "unique_channel_orders": len(order_counts),
        "total_annotations": int(
            meta.annotations.sum()
        ),
        "candidate_marker_pairs": int(
            meta.candidate_pairs.sum()
        ),
        "zero_duration_pairs": int(
            meta.zero_duration_pairs.sum()
        ),
        "unmatched_on": int(meta.unmatched_on.sum()),
        "unmatched_off": int(meta.unmatched_off.sum()),
        "invalid_pairs": int(meta.invalid_pairs.sum()),
        "historical_label_files": len(alignment),
        "candidate_label_comparisons": len(labels),
        "exact_candidate_matches": int(
            labels.exact_match.sum()
        ),
        "clinical_timestamp_verified": False,
        "feature_channel_mapping_verified": False,
        "historical_feature_reconstruction": False,
        "raw_signal_modified": False,
        "new_model_fits": 0
    }

    save_json(OUT / "summary.json", summary)

    lines = [
        "# Batch07-I: Signal and Annotation Audit",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Candidate label reconstruction",
        "",
        grouped.to_string(index=False),
        "",
        "## Limitations",
        "",
        "- Marker semantics are not clinically verified.",
        "- Candidate offsets and interval rules are exploratory.",
        "- Agreement may be inflated by class imbalance.",
        "- Exact annotation times remain private.",
        "- Historical feature extraction is not reconstructed."
    ]

    (OUT / "B07I_report.md").write_text(
        "\n".join(lines)
    )

    print(json.dumps(summary, indent=2))
    print("\nCANDIDATE PROTOCOL SUMMARY")
    print(grouped.to_string(index=False))

if __name__ == "__main__":

    mode = sys.argv[1]

    if mode == "PREP":
        prepare()

    elif mode == "AUDIT":
        run_patient(int(sys.argv[2]))

    elif mode == "REPORT":
        report()

    else:
        raise ValueError(mode)
