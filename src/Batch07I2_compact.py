from pathlib import Path
from collections import deque
from itertools import product
import json
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OLD = ROOT / "results/Batch07I"
OUT = ROOT / "results/Batch07I2"
OUT.mkdir(parents=True, exist_ok=True)

(OUT / "summary.json").unlink(missing_ok=True)

SEED = 20260810
rng = np.random.default_rng(SEED)

meta = pd.read_csv(OLD / "patient_metadata.csv")
align = pd.read_csv(OLD / "all_window_alignment.csv")
previous = pd.read_csv(OLD / "all_candidate_labels.csv")

assert len(meta) == 63
assert len(align) == 75
assert meta.status.eq("PASS").all()

# Patient-level internal development/validation split.
validation = set()

for _, group in align.groupby("patient"):
    assert group.horizon.is_unique

availability = align.groupby("patient").horizon.count()

for _, group in availability.groupby(availability):
    ids = rng.permutation(group.index.to_numpy())
    validation.update(ids[:max(1, round(len(ids)*0.3))])

def load_labels(pid, h):
    path = ROOT / "data/features" / f"patient{pid}_20_1_{h}.npz"
    with np.load(path, allow_pickle=False) as obj:
        keys = [
            k for k in obj.files
            if k.lower() in {
                "label", "labels", "class_label",
                "class_labels", "y"
            }
        ]
        assert len(keys) == 1
        y = np.asarray(obj[keys[0]]).reshape(-1)
    assert np.isin(y, [0, 1]).all()
    return y.astype(bool)

def pair_markers(annotations, mode, duration):
    pending = deque()
    pairs = []

    for a in annotations.itertuples(index=False):
        t = float(a.onset_seconds)

        if a.marker == "ON":
            if mode == "LATEST":
                pending.clear()
                pending.append(t)
            elif mode == "FIRST":
                if not pending:
                    pending.append(t)
            else:
                pending.append(t)

        elif a.marker == "OFF" and pending:
            start = pending.popleft()
            if 0 <= start <= t <= duration:
                pairs.append((start, t))

    return pairs

def predict(pairs, n, h, rounding, boundary, points, offset):
    # Integer-second target grid.
    # Efficient interval marking using difference arrays.
    start = np.arange(n + h - 1, dtype=float) + 20 + offset
    end = start + 1
    delta = np.zeros(len(start) + 1, dtype=np.int32)

    for a, b in pairs:
        if rounding == "SAMPLE":
            a, b = np.rint(np.array([a,b])*1000)/1000
        elif rounding == "FLOOR":
            a, b = np.floor([a,b])
        elif rounding == "ROUND":
            a, b = np.rint([a,b])

        if b == a:
            if not points:
                continue
            lo = np.searchsorted(end, a, side="right")
            hi = np.searchsorted(start, a, side="right")
        else:
            lo = np.searchsorted(
                end, a,
                side="right" if boundary == "OPEN" else "left"
            )
            hi = np.searchsorted(
                start, b,
                side="left" if boundary == "OPEN" else "right"
            )

        if hi > lo:
            delta[lo] += 1
            delta[hi] -= 1

    base = np.cumsum(delta[:-1]) > 0
    prefix = np.r_[0, np.cumsum(base, dtype=np.int64)]

    return (prefix[h:] - prefix[:-h]) > 0

def evaluate(y, p):
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    tn = int((~y & ~p).sum())

    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        errors=fp+fn,
        f1=2*tp/(2*tp+fp+fn)
            if 2*tp+fp+fn else np.nan,
        exact=int(fp+fn == 0)
    )

# Restricted one-factor candidate search.
baseline = ("LATEST", "FLOAT", "OPEN", False, 0)

rules = [baseline]

for mode in ["FIRST", "FIFO"]:
    rules.append((mode, "FLOAT", "OPEN", False, 0))

for rounding in ["SAMPLE", "FLOOR", "ROUND"]:
    rules.append(("LATEST", rounding, "OPEN", False, 0))

rules.extend([
    ("LATEST", "FLOAT", "CLOSED", False, 0),
    ("LATEST", "FLOAT", "OPEN", True, 0),
    ("LATEST", "FLOAT", "OPEN", False, -1),
    ("LATEST", "FLOAT", "OPEN", False, 1)
])

records = []

for m in meta.itertuples(index=False):
    pid = int(m.patient)
    files = align[align.patient == pid]

    if files.empty:
        continue

    task = OLD / "tasks" / f"{int(m.task):03d}"

    annotations = pd.read_csv(
        task / "annotations_private.csv"
    )

    duration = m.n_samples / m.sfreq

    pairs = {
        mode: pair_markers(annotations, mode, duration)
        for mode in ["LATEST", "FIRST", "FIFO"]
    }

    for f in files.itertuples(index=False):
        h = int(f.horizon)
        y = load_labels(pid, h)

        assert len(y) == f.historical_windows

        for rid, rule in enumerate(rules):
            mode, rounding, boundary, points, offset = rule

            p = predict(
                pairs[mode], len(y), h,
                rounding, boundary, points, offset
            )

            result = evaluate(y, p)

            records.append(dict(
                patient=pid,
                horizon=h,
                split="VALIDATION" if pid in validation
                      else "DEVELOPMENT",
                rule_id=rid,
                pairing=mode,
                rounding=rounding,
                boundary=boundary,
                points=points,
                offset=offset,
                **result
            ))

    print("PATIENT PASS:", pid, flush=True)

df = pd.DataFrame(records)

assert len(df) == 75 * len(rules)

# Confirm that the new baseline reproduces Batch07-I.
ref = previous[
    (previous.offset_seconds == 0)
    & (previous.rule == "INTERVAL")
]

check = df[df.rule_id == 0].merge(
    ref,
    on=["patient", "horizon"],
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

assert len(check) == 75

for key in ["tp", "fp", "fn", "tn"]:
    assert (
        check[f"{key}_new"] == check[f"{key}_old"]
    ).all(), f"Baseline mismatch: {key}"

# Fixed evaluation population for positive F1.
df["positive_patient"] = (df.tp + df.fn) > 0
df["selection_f1"] = df.f1.where(df.positive_patient)

# Equal patient weighting within each horizon.
ranking = (
    df[df.split == "DEVELOPMENT"]
    .groupby(["rule_id", "horizon"])
    .selection_f1.mean()
    .groupby("rule_id").mean()
    .sort_values(ascending=False, kind="stable")
)

winner = int(ranking.index[0])

report = (
    df[df.rule_id.isin([0, winner])]
    .groupby(["split", "horizon", "rule_id"])
    .agg(
        patients=("patient", "nunique"),
        macro_f1=("selection_f1", "mean"),
        errors=("errors", "sum"),
        exact_matches=("exact", "sum"),
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum")
    )
    .reset_index()
)

report["micro_f1"] = (
    2*report.tp /
    (2*report.tp + report.fp + report.fn)
)

df.to_csv(OUT / "all_candidates.csv", index=False)
ranking.to_csv(OUT / "development_ranking.csv")
report.to_csv(OUT / "final_comparison.csv", index=False)

summary = {
    "status": "PASS",
    "label_files": 75,
    "patients": int(df.patient.nunique()),
    "candidate_rules": len(rules),
    "comparisons": len(df),
    "development_patients": int(
        df[df.split == "DEVELOPMENT"].patient.nunique()
    ),
    "validation_patients": len(validation),
    "baseline_replay": "PASS",
    "selected_rule_id": winner,
    "selected_rule": list(rules[winner]),
    "clinical_timestamp_verified": False,
    "independent_external_validation": False,
    "new_model_fits": 0,
    "fif_signal_reads": 0
}

text = (
    json.dumps(summary, indent=2)
    + "\n\nFINAL COMPARISON\n"
    + report.to_string(index=False)
    + "\n\nLIMITATIONS\n"
    + "Exploratory reconstruction of historical labels.\n"
    + "Patient-level internal validation only.\n"
    + "Marker semantics remain clinically unverified.\n"
)

(OUT / "B07I2_report.txt").write_text(text)

tmp = OUT / "summary.tmp"
tmp.write_text(json.dumps(summary, indent=2))
tmp.replace(OUT / "summary.json")

print(text)
