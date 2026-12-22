from pathlib import Path
import sys
import json
import time
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch

ROOT = Path.cwd()
OLD = ROOT / "results/Batch07I"
OUT = ROOT / "results/Batch07II"
TASKS = OUT / "tasks"

WINDOWS = [5, 20, 60]
GAPS = [0, 5, 20]
HORIZONS = [1, 20]

STANDARD19 = [
    "FP1", "FP2", "F3", "F4",
    "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8",
    "T3", "T4", "T5", "T6",
    "FZ", "CZ", "PZ"
]

COMMON25 = STANDARD19 + [
    "PG1", "PG2", "A1", "A2", "T1", "T2"
]

CHANNELS = COMMON25 + ["SPO2"]

BANDS = [
    ("Delta", 0.5, 4),
    ("Theta", 4, 8),
    ("Alpha", 8, 13),
    ("Beta", 13, 30),
    ("Gamma", 30, 45)
]

mne.set_log_level("ERROR")


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False)
    )
    tmp.replace(path)


def prepare():
    audit = pd.read_csv(
        ROOT / "audit/FIF_transfer_status.csv"
    )

    assert len(audit) == 63
    assert audit.status.eq("VERIFIED").all()

    prior = json.loads(
        (ROOT / "results/Batch07I2/summary.json")
        .read_text()
    )

    assert prior["status"] == "PASS"
    assert prior["baseline_replay"] == "PASS"
    assert prior["selected_rule"] == [
        "FIRST", "FLOAT", "OPEN", False, 0
    ]

    manifest = pd.read_csv(
        OLD / "patient_tasks.csv"
    )

    assert len(manifest) == 63

    for r in manifest.itertuples(index=False):
        path = ROOT / "incoming/fif" / r.filename
        assert path.stat().st_size == r.bytes

    manifest.to_csv(
        OUT / "patient_tasks.csv",
        index=False
    )

    feature_names = [
        f"{ch}_{band}"
        for ch in CHANNELS
        for band, _, _ in BANDS
    ]

    save_json(
        OUT / "feature_schema.json",
        {
            "channels": CHANNELS,
            "feature_names": feature_names,
            "feature_order": "channel_major",
            "bands": BANDS,
            "standard19_indices": list(range(95)),
            "common25_indices": list(range(125)),
            "spo2_indices": list(range(125, 130)),
            "all_indices": list(range(130)),
            "windows_seconds": WINDOWS,
            "gaps_seconds": GAPS,
            "horizons_seconds": HORIZONS,
            "step_seconds": 1,
            "psd": "Welch",
            "welch_segment_seconds": 2,
            "welch_overlap_seconds": 1,
            "power_transform": "log10",
            "clinical_timestamp_verified": False,
            "historical_feature_equivalence": False
        }
    )

    print("PREP PASS: 63 patients")


def first_pairs(annotations, duration):
    pending = None
    pairs = []

    annotations = annotations.sort_values(
        "onset_seconds",
        kind="stable"
    )

    for a in annotations.itertuples(index=False):
        t = float(a.onset_seconds)

        if a.marker == "ON":
            if pending is None:
                pending = t

        elif a.marker == "OFF":
            if pending is not None:
                if 0 <= pending < t <= duration:
                    pairs.append((pending, t))
                pending = None

    return pairs


def make_labels(pairs, starts, horizon):
    ends = starts + horizon
    delta = np.zeros(len(starts)+1, dtype=np.int32)

    for a, b in pairs:
        lo = np.searchsorted(
            ends, a, side="right"
        )
        hi = np.searchsorted(
            starts, b, side="left"
        )

        if hi > lo:
            delta[lo] += 1
            delta[hi] -= 1

    return (np.cumsum(delta[:-1]) > 0).astype(
        np.int8
    )


def segment_bandpowers(signal, fs):
    # Two-second Hann-window periodograms.
    # Each segment starts one second apart.
    # Process in chunks to limit memory consumption.

    seg = 2 * fs
    step = fs
    count = (signal.shape[1] - seg) // step + 1

    assert count > 0

    output = np.empty(
        (count, len(CHANNELS), len(BANDS)),
        dtype=np.float64
    )

    for first in range(0, count, 128):
        last = min(first + 128, count)

        block = np.stack([
            signal[:, i*step:i*step+seg]
            for i in range(first, last)
        ])

        freq, power = welch(
            block,
            fs=fs,
            window="hann",
            nperseg=seg,
            noverlap=0,
            detrend="constant",
            scaling="density",
            axis=-1
        )

        df = freq[1] - freq[0]

        for j, (_, low, high) in enumerate(BANDS):
            mask = (freq >= low) & (freq < high)

            output[first:last, :, j] = (
                power[..., mask].sum(axis=-1) * df
            )

    assert np.isfinite(output).all()
    assert (output >= 0).all()

    return output


def run_patient(task):
    started = time.time()

    manifest = pd.read_csv(
        OUT / "patient_tasks.csv"
    )

    row = manifest.iloc[task]
    pid = int(row.patient)

    dest = TASKS / f"{task:03d}"
    dest.mkdir(parents=True, exist_ok=True)

    (dest / "summary.json").unlink(missing_ok=True)

    raw = mne.io.read_raw_fif(
        ROOT / "incoming/fif" / row.filename,
        preload=False,
        verbose="ERROR"
    )

    fs = int(round(raw.info["sfreq"]))
    assert fs == 1000

    duration = raw.n_times / fs

    lookup = {
        name.strip().upper(): name
        for name in raw.ch_names
    }

    assert len(lookup) == len(raw.ch_names)
    assert all(ch in lookup for ch in CHANNELS)

    picks = [lookup[ch] for ch in CHANNELS]

    bad_channels = [
        ch for ch in picks
        if ch in raw.info["bads"]
    ]

    # Read selected channels once.
    signal = raw.get_data(picks=picks)
    raw.close()

    assert signal.shape[0] == 26
    assert np.isfinite(signal).all()

    signal_std = signal.std(axis=1)
    flat_channels = [
        CHANNELS[i]
        for i in np.flatnonzero(signal_std == 0)
    ]

    annotations = pd.read_csv(
        OLD / "tasks" / f"{task:03d}"
        / "annotations_private.csv"
    )

    pairs = first_pairs(annotations, duration)

    powers = segment_bandpowers(signal, fs)

    del signal

    prefix = np.concatenate([
        np.zeros((1, 26, 5)),
        np.cumsum(powers, axis=0)
    ], axis=0)

    del powers

    records = []

    for w in WINDOWS:

        # A W-second window contains W-1
        # overlapping two-second PSD segments.
        k = w - 1

        mean_power = (
            prefix[k:] - prefix[:-k]
        ) / k

        mean_power = np.maximum(
            mean_power, 0
        )

        X = np.log10(
            np.maximum(mean_power, 1e-30)
        ).reshape(-1, 130).astype(np.float32)

        assert np.isfinite(X).all()

        starts = np.arange(
            len(X), dtype=np.int64
        )

        ends = starts + w

        arrays = {
            "features": X,
            "window_start_seconds": starts,
            "window_end_seconds": ends
        }

        for gap in GAPS:
            for h in HORIZONS:

                target_start = ends + gap

                valid = (
                    target_start + h
                    <= duration + 1e-9
                )

                y = make_labels(
                    pairs, target_start, h
                )

                # -1 means no complete future target.
                y[~valid] = -1

                key = f"g{gap}_h{h}"

                arrays[f"label_{key}"] = y

                records.append({
                    "patient": pid,
                    "window": w,
                    "gap": gap,
                    "horizon": h,
                    "windows": len(X),
                    "valid_windows": int(valid.sum()),
                    "positive": int((y == 1).sum()),
                    "negative": int((y == 0).sum()),
                    "excluded": int((y == -1).sum())
                })

        np.savez_compressed(
            dest / f"features_w{w}.npz",
            **arrays
        )

        print(
            "WINDOW PASS:",
            pid, w, X.shape,
            flush=True
        )

    pd.DataFrame(records).to_csv(
        dest / "dataset_inventory.csv",
        index=False
    )

    save_json(
        dest / "summary.json",
        {
            "status": "PASS",
            "patient": pid,
            "task": task,
            "sampling_rate": fs,
            "duration_hours": duration / 3600,
            "features": 130,
            "window_settings": len(WINDOWS),
            "label_settings": len(records),
            "candidate_pairs": len(pairs),
            "marked_bad_channels": bad_channels,
            "flat_channels": flat_channels,
            "elapsed_seconds": time.time()-started
        }
    )

    print("PATIENT PASS:", pid, flush=True)


def report():
    summaries = []
    inventories = []

    for task in range(63):
        dest = TASKS / f"{task:03d}"

        obj = json.loads(
            (dest / "summary.json").read_text()
        )

        assert obj["status"] == "PASS"
        assert obj["task"] == task

        summaries.append(obj)

        inventory = pd.read_csv(
            dest / "dataset_inventory.csv"
        )

        assert len(inventory) == 18

        for w in WINDOWS:
            path = dest / f"features_w{w}.npz"

            with np.load(
                path, allow_pickle=False
            ) as data:

                X = data["features"]

                assert X.shape[1] == 130
                assert np.isfinite(X).all()

                for gap in GAPS:
                    for h in HORIZONS:
                        y = data[
                            f"label_g{gap}_h{h}"
                        ]

                        assert len(y) == len(X)
                        assert np.isin(
                            y, [-1, 0, 1]
                        ).all()

        inventories.append(inventory)

    df = pd.concat(
        inventories, ignore_index=True
    )

    assert len(df) == 63 * 18

    assert (
        df.positive + df.negative
        == df.valid_windows
    ).all()

    grouped = df.groupby(
        ["window", "gap", "horizon"]
    ).agg(
        patients=("patient", "nunique"),
        valid_windows=("valid_windows", "sum"),
        positive=("positive", "sum"),
        negative=("negative", "sum"),
        excluded=("excluded", "sum")
    ).reset_index()

    grouped["prevalence"] = (
        grouped.positive / grouped.valid_windows
    )

    df.to_csv(
        OUT / "all_dataset_inventory.csv",
        index=False
    )

    grouped.to_csv(
        OUT / "dataset_summary.csv",
        index=False
    )

    pd.DataFrame(summaries).to_csv(
        OUT / "patient_quality.csv",
        index=False
    )

    summary = {
        "status": "PASS",
        "patients": len(summaries),
        "recording_hours": sum(
            s["duration_hours"] for s in summaries
        ),
        "feature_files": 63 * 3,
        "dataset_configurations": 18,
        "patient_dataset_records": len(df),
        "features": 130,
        "patients_with_flat_channels": sum(
            bool(s["flat_channels"])
            for s in summaries
        ),
        "patients_with_marked_bad_channels": sum(
            bool(s["marked_bad_channels"])
            for s in summaries
        ),
        "new_model_fits": 0,
        "clinical_timestamp_verified": False,
        "historical_feature_equivalence": False,
        "causal_original_preprocessing_verified": False
    }

    text = (
        json.dumps(summary, indent=2)
        + "\n\nDATASET SUMMARY\n"
        + grouped.to_string(index=False)
        + "\n\nLIMITATIONS\n"
        + "FIRST marker reconstruction is exploratory.\n"
        + "Historical PSD equivalence is unverified.\n"
        + "Original signal preprocessing causality "
        + "is unverified.\n"
        + "SpO2 spectral features are diagnostic controls.\n"
    )

    (OUT / "B07II_report.txt").write_text(text)

    save_json(OUT / "summary.json", summary)

    print(text)


if __name__ == "__main__":
    mode = sys.argv[1]

    if mode == "PREP":
        prepare()
    elif mode == "EXTRACT":
        run_patient(int(sys.argv[2]))
    elif mode == "REPORT":
        report()
    else:
        raise ValueError(mode)
