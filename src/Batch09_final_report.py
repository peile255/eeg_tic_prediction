from pathlib import Path
import json
import hashlib
import platform
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

ROOT = Path.cwd()
R = ROOT / "results"
B8 = R / "Batch08"
OUT = R / "Batch09"

TABLE = OUT / "tables"
FIG = OUT / "figures"
MAN = OUT / "manuscript"
REP = OUT / "reproducibility"
PRIVATE = OUT / "private"

SEED = 20260810
rng = np.random.default_rng(SEED)

for path in [TABLE,FIG,MAN,REP,PRIVATE]:
    path.mkdir(parents=True,exist_ok=True)

(OUT / "summary.json").unlink(missing_ok=True)

plt.rcParams.update({
    "font.size":10,
    "axes.spines.top":False,
    "axes.spines.right":False,
    "pdf.fonttype":42,
    "savefig.dpi":300
})


def save_table(df,name,private=False):

    dest = PRIVATE if private else TABLE

    df.to_csv(
        dest / f"{name}.csv",
        index=False
    )

    return df


def save_figure(fig,name):

    fig.tight_layout()

    fig.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIG / f"{name}.png",
        bbox_inches="tight"
    )

    plt.close(fig)


def bootstrap(v):

    v = np.asarray(v,dtype=float)
    v = v[np.isfinite(v)]

    if len(v)==0:
        return np.nan,np.nan

    ids = rng.integers(
        0,len(v),size=(10000,len(v))
    )

    return tuple(
        np.quantile(
            v[ids].mean(axis=1),
            [0.025,0.975]
        )
    )


def holm(p):

    p = np.asarray(p,dtype=float)
    order = np.argsort(p)

    adj = np.maximum.accumulate(
        p[order]*np.arange(len(p),0,-1)
    )

    result = np.empty(len(p))
    result[order] = np.minimum(adj,1)

    return result


# =================================================
# 00. INPUT VALIDATION
# =================================================

previous = json.loads(
    (B8 / "summary.json").read_text()
)

assert previous["status"]=="PASS"
assert previous["completed_tasks"]==728

manifest = pd.read_csv(
    B8 / "task_manifest.csv"
)

metrics = pd.read_csv(
    B8 / "all_patient_metrics.csv"
)

macro = pd.read_csv(
    B8 / "patient_macro_metrics.csv"
)

ci = pd.read_csv(
    B8 / "bootstrap_ci.csv"
)

configs = pd.read_csv(
    B8 / "configurations.csv"
)

tasks = pd.read_csv(
    B8 / "task_summaries.csv"
)

assert len(manifest)==728
assert len(metrics)==2912
assert len(tasks)==728
assert tasks.status.eq("PASS").all()
assert manifest.patient.nunique()==52

cohort = sorted(
    manifest.patient.unique()
)

lookup = {
    (r.protocol,r.config,int(r.patient)):int(i)
    for i,r in manifest.iterrows()
}

assert len(lookup)==728


def prediction(protocol,config,pid):

    task = lookup[(protocol,config,pid)]

    dest = B8 / "tasks" / f"{task:04d}"

    with np.load(
        dest / "predictions.npz",
        allow_pickle=False
    ) as obj:

        t = obj["target"]
        y = obj["label"]
        p = obj["probability"]

    assert len(t)==len(y)==len(p)
    assert len(t)>0
    assert np.all(np.diff(t)>0)
    assert np.isin(y,[0,1]).all()
    assert np.isfinite(p).all()
    assert ((p>=0)&(p<=1)).all()

    return t,y,p


print("INPUT VALIDATION PASS",flush=True)


# =================================================
# A. SpO2 FEATURE AND PREDICTION AUDIT
# =================================================

spo2_rows = []
prediction_rows = []

for pid in cohort:

    with np.load(
        B8 / "datasets" / f"p{pid}.npz",
        allow_pickle=False
    ) as obj:

        X = obj["X_w20_g0"][:,125:130]

    for j in range(5):

        v = X[:,j].astype(float)

        spo2_rows.append({
            "patient":pid,
            "feature":125+j,
            "band":[
                "Delta","Theta","Alpha",
                "Beta","Gamma"
            ][j],
            "windows":len(v),
            "minimum":float(v.min()),
            "maximum":float(v.max()),
            "mean":float(v.mean()),
            "std":float(v.std()),
            "unique_values":len(np.unique(v)),
            "constant":bool(np.ptp(v)==0),
            "floor_fraction":float(
                np.mean(v<=-30)
            )
        })

    t1,y1,p1 = prediction(
        "LOSO","C01",pid
    )

    t2,y2,p2 = prediction(
        "LOSO","C03",pid
    )

    t3,y3,p3 = prediction(
        "LOSO","C02",pid
    )

    assert np.array_equal(t1,t2)
    assert np.array_equal(t1,t3)
    assert np.array_equal(y1,y2)
    assert np.array_equal(y1,y3)

    prediction_rows.append({
        "patient":pid,
        "common25_all26_exact":bool(
            np.array_equal(p1,p2)
        ),
        "maximum_probability_difference":float(
            np.max(np.abs(p1-p2))
        ),
        "spo2_probability_std":float(
            p3.std()
        ),
        "spo2_probability_unique":len(
            np.unique(p3)
        )
    })

spo2 = save_table(
    pd.DataFrame(spo2_rows),
    "B09A_spo2_features",
    private=True
)

spo2_pred = save_table(
    pd.DataFrame(prediction_rows),
    "B09A_prediction_equivalence",
    private=True
)

spo2_summary = save_table(
    spo2.groupby("band").agg(
        patients=("patient","nunique"),
        constant_patients=("constant","sum"),
        mean_std=("std","mean"),
        median_unique_values=(
            "unique_values","median"
        ),
        mean_floor_fraction=(
            "floor_fraction","mean"
        )
    ).reset_index(),
    "B09A_spo2_summary"
)

print("B09-A PASS",flush=True)


# =================================================
# B. TRAINING AND FORWARD VALIDATION AUDIT
# =================================================

quality = tasks.copy()

for split in ["train","validation","test"]:

    quality[f"{split}_no_positive"] = (
        quality[f"{split}_positive"]==0
    )

    quality[f"{split}_no_negative"] = (
        quality[f"{split}_positive"]
        ==quality[f"{split}_windows"]
    )

    quality[f"{split}_single_class"] = (
        quality[f"{split}_no_positive"]
        | quality[f"{split}_no_negative"]
    )

quality["constant_training_model"] = (
    quality.train_single_class
)

quality_summary = save_table(
    quality.groupby(
        ["protocol","config"]
    ).agg(
        patients=("patient","nunique"),
        single_class_training=(
            "train_single_class","sum"
        ),
        single_class_validation=(
            "validation_single_class","sum"
        ),
        single_class_test=(
            "test_single_class","sum"
        ),
        training_positive=(
            "train_positive","sum"
        ),
        test_positive=(
            "test_positive","sum"
        )
    ).reset_index(),
    "B09B_split_quality"
)

save_table(
    quality,
    "B09B_patient_split_quality",
    private=True
)

# Descriptive sensitivity analysis.
# Restrict to tasks with both classes in
# training and testing; no model refitting.

valid = quality[
    ~quality.train_single_class
    & ~quality.test_single_class
][["task"]]

valid_metrics = metrics.merge(
    valid,on="task",how="inner"
)

forward_sensitivity = save_table(
    valid_metrics[
        (valid_metrics.protocol=="FORWARD")
        & (
            valid_metrics.threshold_type
            =="Fixed050"
        )
    ].groupby(
        ["protocol","config"]
    ).agg(
        patients=("patient","nunique"),
        auc=("auc","mean"),
        ap=("ap","mean"),
        normalized_ap=("normalized_ap","mean"),
        recall=("recall","mean")
    ).reset_index(),
    "B09B_forward_sensitivity"
)

print("B09-B PASS",flush=True)


# =================================================
# C-D. CANDIDATE ONSET ALARM EVALUATION
# =================================================
#
# Only C11 is used for onset alarms.
#
# Decision time = target_start - 5 seconds.
# Candidate onset horizon = [target, target+20).
#
# A fixed 20-second refractory period is used.
# Alarm policies are not optimized on test data.
#
# Eligible events must have at least one
# eligible decision window in the saved test grid.
#
# Event timestamps remain private.
# =================================================

REFRACTORY = 20
GAP = 5
HORIZON = 20

event_rows = []

for protocol in ["LOSO","FORWARD"]:

    for pid in cohort:

        t,y,p = prediction(
            protocol,"C11",pid
        )

        task = lookup[
            (protocol,"C11",pid)
        ]

        task_summary = json.loads(
            (
                B8 / "tasks"
                / f"{task:04d}"
                / "summary.json"
            ).read_text()
        )

        with np.load(
            B8 / "datasets" / f"p{pid}.npz",
            allow_pickle=False
        ) as obj:

            starts = np.unique(
                obj["event_starts"]
            )

        # Build eligible event set.
        eligible = []

        for onset in starts:

            left = np.searchsorted(
                t,onset-HORIZON,
                side="right"
            )

            right = np.searchsorted(
                t,onset,
                side="right"
            )

            if right>left:
                eligible.append(onset)

        eligible = np.asarray(
            eligible,dtype=float
        )

        decisions = t-GAP

        # Each saved eligible decision represents
        # one second of evaluated exposure.
        eligible_hours = len(t)/3600

        # Wall-clock span includes gaps in
        # the eligible decision grid.
        span_hours = (
            decisions[-1]-decisions[0]+1
        )/3600

        for threshold_name,threshold in (
            task_summary["thresholds"].items()
        ):

            active = np.flatnonzero(
                p>float(threshold)
            )

            alarms = []
            last = -np.inf

            for idx in active:

                now = decisions[idx]

                if now-last>=REFRACTORY:

                    alarms.append(idx)
                    last = now

            detected = set()
            earliest_lead = {}

            false_alarms = 0
            true_alarms = 0
            duplicate_true_alarms = 0

            for idx in alarms:

                start = t[idx]
                end = start+HORIZON

                left = np.searchsorted(
                    eligible,start,
                    side="left"
                )

                right = np.searchsorted(
                    eligible,end,
                    side="left"
                )

                hits = np.arange(left,right)

                if len(hits)==0:

                    false_alarms += 1
                    continue

                true_alarms += 1

                if all(
                    int(k) in detected
                    for k in hits
                ):
                    duplicate_true_alarms += 1

                for k in hits:

                    k = int(k)

                    lead = (
                        eligible[k]-decisions[idx]
                    )

                    detected.add(k)

                    earliest_lead[k] = max(
                        earliest_lead.get(
                            k,-np.inf
                        ),
                        lead
                    )

            leads = np.asarray(
                list(earliest_lead.values()),
                dtype=float
            )

            n_events = len(eligible)

            event_rows.append({
                "protocol":protocol,
                "patient":pid,
                "threshold_type":threshold_name,
                "threshold":threshold,
                "refractory_seconds":REFRACTORY,
                "eligible_events":n_events,
                "detected_events":len(detected),
                "event_sensitivity":(
                    len(detected)/n_events
                    if n_events else np.nan
                ),
                "alarms":len(alarms),
                "true_alarms":true_alarms,
                "false_alarms":false_alarms,
                "duplicate_true_alarms":
                    duplicate_true_alarms,
                "eligible_hours":eligible_hours,
                "evaluated_span_hours":span_hours,
                "false_alarms_per_eligible_hour":
                    false_alarms/eligible_hours,
                "false_alarms_per_span_hour":
                    false_alarms/span_hours,
                "median_first_warning_lead":
                    float(np.median(leads))
                    if len(leads) else np.nan,
                "mean_first_warning_lead":
                    float(leads.mean())
                    if len(leads) else np.nan
            })

events = save_table(
    pd.DataFrame(event_rows),
    "B09CD_patient_event_metrics",
    private=True
)

assert len(events)==52*2*4

event_summary = []

for key,g in events.groupby([
    "protocol","threshold_type"
]):

    protocol,threshold = key

    total_events = int(
        g.eligible_events.sum()
    )

    detected = int(
        g.detected_events.sum()
    )

    false_alarms = int(
        g.false_alarms.sum()
    )

    hours = g.eligible_hours.sum()

    lo,hi = bootstrap(
        g.event_sensitivity
    )

    event_summary.append({
        "protocol":protocol,
        "threshold_type":threshold,
        "patients":len(g),
        "patients_with_eligible_events":int(
            (g.eligible_events>0).sum()
        ),
        "eligible_events":total_events,
        "detected_events":detected,
        "macro_event_sensitivity":
            g.event_sensitivity.mean(),
        "macro_event_ci_low":lo,
        "macro_event_ci_high":hi,
        "pooled_event_sensitivity":
            detected/total_events
            if total_events else np.nan,
        "false_alarms":false_alarms,
        "eligible_hours":hours,
        "pooled_false_alarms_per_eligible_hour":
            false_alarms/hours,
        "pooled_false_alarms_per_span_hour":
            false_alarms/
            g.evaluated_span_hours.sum(),
        "mean_patient_median_lead_seconds":
            g.median_first_warning_lead.mean()
    })

event_summary = save_table(
    pd.DataFrame(event_summary),
    "B09CD_event_summary"
)

print("B09-C/D PASS",flush=True)


# =================================================
# E. CHANCE AND TRAINING-PREVALENCE REFERENCES
# =================================================

baseline_rows = []

for r in manifest.itertuples(index=False):

    task = lookup[
        (r.protocol,r.config,int(r.patient))
    ]

    t,y,p = prediction(
        r.protocol,r.config,int(r.patient)
    )

    info = json.loads(
        (
            B8 / "tasks" / f"{task:04d}"
            / "summary.json"
        ).read_text()
    )

    train_prev = (
        info["train_positive"]
        / info["train_windows"]
    )

    test_prev = float(y.mean())

    ref = np.full(
        len(y),train_prev
    )

    both = len(np.unique(y))==2

    auc = (
        roc_auc_score(y,p)
        if both else np.nan
    )

    ap = (
        average_precision_score(y,p)
        if both else np.nan
    )

    brier = brier_score_loss(y,p)
    ref_brier = brier_score_loss(y,ref)

    baseline_rows.append({
        "task":task,
        "protocol":r.protocol,
        "config":r.config,
        "patient":int(r.patient),
        "auc_gain":auc-0.5,
        "ap_gain":ap-test_prev,
        "normalized_ap":(
            (ap-test_prev)/(1-test_prev)
            if both else np.nan
        ),
        "model_brier":brier,
        "reference_brier":ref_brier,
        "brier_improvement":
            ref_brier-brier
    })

baseline = save_table(
    pd.DataFrame(baseline_rows),
    "B09E_patient_baselines",
    private=True
)

reference_summary = []
reference_tests = []

for key,g in baseline.groupby([
    "protocol","config"
]):

    protocol,config = key

    model_brier = g.model_brier.mean()
    ref_brier = g.reference_brier.mean()

    reference_summary.append({
        "protocol":protocol,
        "config":config,
        "patients":len(g),
        "auc_gain":g.auc_gain.mean(),
        "ap_gain":g.ap_gain.mean(),
        "normalized_ap":
            g.normalized_ap.mean(),
        "model_brier":model_brier,
        "reference_brier":ref_brier,
        "macro_brier_skill":(
            1-model_brier/ref_brier
            if ref_brier>0 else np.nan
        )
    })

    for metric in [
        "auc_gain","ap_gain",
        "normalized_ap","brier_improvement"
    ]:

        v = g[metric].dropna().to_numpy()

        if len(v)==0:
            continue

        pvalue = (
            float(wilcoxon(v).pvalue)
            if np.any(v!=0)
            else 1.0
        )

        lo,hi = bootstrap(v)

        reference_tests.append({
            "protocol":protocol,
            "config":config,
            "metric":metric,
            "n":len(v),
            "mean":float(v.mean()),
            "ci_low":lo,
            "ci_high":hi,
            "p_raw":pvalue
        })

reference_summary = save_table(
    pd.DataFrame(reference_summary),
    "B09E_reference_summary"
)

reference_tests = pd.DataFrame(
    reference_tests
)

reference_tests["p_holm"] = holm(
    reference_tests.p_raw
)

save_table(
    reference_tests,
    "B09E_reference_tests"
)

print("B09-E PASS",flush=True)


# =================================================
# F. REPLAY ALL SAVED WINDOW METRICS
# =================================================

replay = []

for r in manifest.itertuples(index=False):

    task = lookup[
        (r.protocol,r.config,int(r.patient))
    ]

    t,y,p = prediction(
        r.protocol,r.config,int(r.patient)
    )

    info = json.loads(
        (
            B8 / "tasks" / f"{task:04d}"
            / "summary.json"
        ).read_text()
    )

    saved = metrics[
        metrics.task==task
    ]

    assert len(saved)==4

    both = len(np.unique(y))==2

    auc = (
        roc_auc_score(y,p)
        if both else np.nan
    )

    ap = (
        average_precision_score(y,p)
        if both else np.nan
    )

    brier = brier_score_loss(y,p)

    for s in saved.itertuples(index=False):

        threshold = info["thresholds"][
            s.threshold_type
        ]

        pred = p>threshold

        tp = int(((y==1)&pred).sum())
        fp = int(((y==0)&pred).sum())
        fn = int(((y==1)&~pred).sum())
        tn = int(((y==0)&~pred).sum())

        assert (tp,fp,fn,tn)==(
            s.tp,s.fp,s.fn,s.tn
        )

        assert np.allclose(
            [auc,ap,brier],
            [s.auc,s.ap,s.brier],
            equal_nan=True,
            atol=1e-10,
            rtol=1e-8
        )

        replay.append({
            "task":task,
            "threshold_type":
                s.threshold_type,
            "status":"PASS"
        })

assert len(replay)==2912

save_table(
    pd.DataFrame(replay),
    "B09F_metric_replay",
    private=True
)

inventory = []

for name in [
    "Batch03","Batch04A","Batch04B",
    "Batch05","Batch06","Batch06B",
    "Batch07I","Batch07I2",
    "Batch07II","Batch08"
]:

    path = R / name / "summary.json"

    assert path.exists(),str(path)

    obj = json.loads(path.read_text())

    assert obj["status"]=="PASS",name

    inventory.append({
        "batch":name,
        "status":obj["status"],
        "summary_path":str(
            path.relative_to(ROOT)
        ),
        "sha256":hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    })

save_table(
    pd.DataFrame(inventory),
    "B09F_evidence_inventory"
)

print("B09-F PASS",flush=True)


# =================================================
# G. PUBLICATION FIGURES
# =================================================

fixed = macro[
    (macro.protocol=="LOSO")
    & (macro.threshold_type=="Fixed050")
].merge(configs,on="config")

fixed = fixed.sort_values("config")

names = [
    "Standard19","Common25","SpO2",
    "All26","Window 5 s","Window 60 s",
    "Gap 5 s","Gap 20 s","Horizon 1 s",
    "Logistic","Balanced","Onset"
]

fig,ax = plt.subplots(figsize=(9,5))

v = fixed.auc.to_numpy()

ax.barh(
    np.arange(len(v)),v,
    color="#4878A8"
)

ax.set_yticks(
    np.arange(len(v)),names
)

ax.axvline(
    0.5,color="black",ls="--",lw=1
)

ax.set_xlim(0,1)
ax.set_xlabel("Patient-macro ROC-AUC")
ax.invert_yaxis()

save_figure(fig,"Figure_01_final_auc")


fig,ax = plt.subplots(figsize=(9,5))

ax.barh(
    np.arange(len(v)),
    fixed.normalized_ap,
    color="#4878A8"
)

ax.set_yticks(
    np.arange(len(v)),names
)

ax.axvline(0,color="black",lw=1)
ax.set_xlabel("Normalized average precision")
ax.invert_yaxis()

save_figure(fig,"Figure_02_normalized_ap")


fig,ax = plt.subplots(figsize=(6,4))

for config,label in [
    ("C00","Standard19"),
    ("C10","Balanced LightGBM"),
    ("C11","Onset")
]:

    d = macro[
        (macro.protocol=="LOSO")
        & (macro.config==config)
    ]

    ax.scatter(
        1-d.specificity,
        d.recall,
        label=label
    )

    for r in d.itertuples(index=False):

        ax.annotate(
            r.threshold_type,
            (1-r.specificity,r.recall),
            fontsize=7,
            xytext=(3,3),
            textcoords="offset points"
        )

ax.set_xlabel("False-positive proportion")
ax.set_ylabel("Window recall")
ax.legend(fontsize=8)

save_figure(fig,"Figure_03_operating_points")


fig,ax = plt.subplots(figsize=(6,4))

for protocol in ["LOSO","FORWARD"]:

    d = event_summary[
        event_summary.protocol==protocol
    ]

    ax.scatter(
        d.pooled_false_alarms_per_eligible_hour,
        d.macro_event_sensitivity,
        label=protocol
    )

    for r in d.itertuples(index=False):

        ax.annotate(
            r.threshold_type,
            (
                r.pooled_false_alarms_per_eligible_hour,
                r.macro_event_sensitivity
            ),
            fontsize=7,
            xytext=(3,3),
            textcoords="offset points"
        )

ax.set_xlabel(
    "False alarms per eligible decision hour"
)

ax.set_ylabel(
    "Macro candidate-event sensitivity"
)

ax.set_ylim(0,1.05)
ax.legend()

save_figure(fig,"Figure_04_event_alarm_tradeoff")


fig,ax = plt.subplots(figsize=(6,4))

for config,label in [
    ("C00","Interval"),
    ("C11","Onset")
]:

    d = macro[
        (macro.config==config)
        & (
            macro.threshold_type
            =="Fixed050"
        )
    ].set_index("protocol")

    ax.plot(
        ["LOSO","FORWARD"],
        d.loc[
            ["LOSO","FORWARD"],"auc"
        ],
        marker="o",
        label=label
    )

ax.axhline(
    0.5,color="black",ls="--",lw=1
)

ax.set_ylim(0,1)
ax.set_ylabel("Patient-macro ROC-AUC")
ax.legend()

save_figure(fig,"Figure_05_validation_comparison")


fig,ax = plt.subplots(figsize=(7,4))

ax.bar(
    spo2_summary.band,
    spo2_summary.constant_patients,
    color="#4878A8"
)

ax.set_ylim(0,52)
ax.set_ylabel("Patients with constant feature")
ax.set_xlabel("SpO2 spectral band")

save_figure(fig,"Figure_06_spo2_audit")


# Historical evaluation results are loaded
# from existing aggregate tables where
# their schema is available.
historical = pd.DataFrame([
    {
        "dataset":"Historical PSD, 14 patients",
        "protocol":"Random",
        "auc":0.992302
    },
    {
        "dataset":"Historical PSD, 14 patients",
        "protocol":"LOSO",
        "auc":0.558842
    },
    {
        "dataset":"Historical extended, 52 patients",
        "protocol":"Random",
        "auc":0.918253
    },
    {
        "dataset":"Historical extended, 52 patients",
        "protocol":"Purge60",
        "auc":0.565995
    },
    {
        "dataset":"Historical extended, 52 patients",
        "protocol":"LOSO",
        "auc":0.585921
    },
    {
        "dataset":"Reconstructed EEG, 52 patients",
        "protocol":"LOSO",
        "auc":float(
            fixed.loc[
                fixed.config=="C00","auc"
            ].iloc[0]
        )
    }
])

# Historical values are transcribed from
# previous reports, not independently
# replayed in this batch.
historical["historical_values_transcribed"] = (
    ~historical.dataset.str.startswith(
        "Reconstructed"
    )
)

save_table(
    historical,
    "B09G_cross_batch_context"
)

fig,ax = plt.subplots(figsize=(8,4.5))

labels = (
    historical.dataset
    + " / "
    + historical.protocol
)

ax.barh(
    np.arange(len(historical)),
    historical.auc,
    color="#4878A8"
)

ax.set_yticks(
    np.arange(len(historical)),
    labels,fontsize=8
)

ax.set_xlim(0,1)
ax.axvline(
    0.5,color="black",ls="--",lw=1
)

ax.set_xlabel("Patient-macro ROC-AUC")
ax.invert_yaxis()

save_figure(fig,"Figure_07_historical_context")

print("B09-G PASS",flush=True)


# =================================================
# H. LATEX TABLES AND RESULTS DRAFT
# =================================================

def latex_table(df,name,caption):

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        text = df.to_latex(
            index=False,
            float_format=lambda x:f"{x:.4f}",
            na_rep="--",
            escape=True,
            caption=caption,
            label=f"tab:{name}"
        )

    (MAN / f"{name}.tex").write_text(text)


latex_table(
    fixed[[
        "config","window","gap","horizon",
        "channels","model","auc","ap",
        "normalized_ap","f1","recall",
        "specificity"
    ]],
    "Table_01_final_models",
    "Patient-macro results under "
    "held-out-patient evaluation."
)

latex_table(
    event_summary[[
        "protocol","threshold_type",
        "eligible_events","detected_events",
        "macro_event_sensitivity",
        "pooled_false_alarms_per_eligible_hour",
        "mean_patient_median_lead_seconds"
    ]],
    "Table_02_event_evaluation",
    "Exploratory candidate-event alarm "
    "evaluation with a fixed 20-second "
    "refractory period."
)

latex_table(
    reference_summary[[
        "protocol","config","auc_gain",
        "ap_gain","normalized_ap",
        "macro_brier_skill"
    ]],
    "Table_03_reference_comparison",
    "Performance relative to chance and "
    "training-prevalence references."
)

latex_table(
    quality_summary,
    "Table_04_split_quality",
    "Class coverage across evaluation splits."
)

stats = pd.read_csv(
    B8 / "paired_statistics.csv"
)

latex_table(
    stats[
        stats.p_holm<0.05
    ][[
        "config","metric","n",
        "mean_difference",
        "ci_low","ci_high","p_holm"
    ]],
    "Table_05_significant_comparisons",
    "Significant paired comparisons "
    "after Holm correction."
)

c00 = fixed[
    fixed.config=="C00"
].iloc[0]

c11 = fixed[
    fixed.config=="C11"
].iloc[0]

e = event_summary[
    (event_summary.protocol=="LOSO")
    & (
        event_summary.threshold_type
        =="Spec95"
    )
].iloc[0]

draft = f"""# Final Evaluation Results

## Held-out-patient performance

The reconstructed EEG dataset was evaluated
using 52 patients with historical label coverage.
For each held-out patient, 41 other patients
were used for model fitting and 10 for
operating-threshold validation.

The Standard19 reference configuration achieved
a patient-macro ROC-AUC of {c00.auc:.4f},
average precision of {c00.ap:.4f}, and
normalized average precision of
{c00.normalized_ap:.4f}.

The findings indicate limited discrimination
under the evaluated patient-independent
protocol. They do not establish clinical
prediction effectiveness.

## Candidate-event prediction

The onset-oriented configuration achieved
a patient-macro ROC-AUC of {c11.auc:.4f}
and average precision of {c11.ap:.4f}.

Under the validation-derived Spec95 threshold
and a fixed 20-second refractory policy,
{int(e.detected_events)} of
{int(e.eligible_events)} eligible candidate
onsets were associated with at least one
preceding alarm.

The macro candidate-event sensitivity was
{e.macro_event_sensitivity:.4f}, and the
pooled false-alarm rate was
{e.pooled_false_alarms_per_eligible_hour:.4f}
per eligible decision hour.

These results are exploratory because the
marker semantics and original preprocessing
causality remain unverified.

## Interpretation

The reconstructed feature experiments
complement the historical evaluation-bias
analyses. However, historical and reconstructed
datasets differ in label definitions, sample
support, and model-fitting cohorts.

Cross-dataset numerical differences must not
be interpreted as controlled improvements.

## Limitations

- Candidate marker intervals are not clinically
  verified tic events.
- Original preprocessing may contain future
  information.
- The cohort is not an independent external
  validation dataset.
- Alarm evaluation is conditional on the
  retrospectively eligible decision grid.
- The eligibility mask assumes access to
  candidate event state.
- The alarm policy was fixed for this analysis,
  but not prospectively registered.
- Patient bootstrap intervals are descriptive
  under overlapping training cohorts.
- Historical cross-batch values require final
  source-table verification.
"""

(MAN / "Results_draft.md").write_text(draft)

print("B09-H PASS",flush=True)


# =================================================
# I. REPRODUCIBILITY MANIFEST
# =================================================

environment = {
    "python":sys.version,
    "platform":platform.platform(),
    "seed":SEED,
    "bootstrap_repetitions":10000,
    "alarm_refractory_seconds":REFRACTORY,
    "alarm_gap_seconds":GAP,
    "alarm_horizon_seconds":HORIZON,
    "test_threshold_optimization":False,
    "new_model_fits":0
}

(REP / "environment.json").write_text(
    json.dumps(environment,indent=2)
)

with open(
    REP / "pip_freeze.txt","w"
) as f:

    subprocess.run(
        [sys.executable,"-m","pip","freeze"],
        stdout=f,
        check=True
    )

source_manifest = []

for folder in [
    ROOT / "src",
    ROOT / "slurm",
    ROOT / "pipeline",
    ROOT / "configs"
]:

    for path in sorted(folder.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix not in {
            ".py",".sh",".slurm",
            ".yml",".yaml",".txt"
        }:
            continue

        source_manifest.append({
            "path":str(
                path.relative_to(ROOT)
            ),
            "bytes":path.stat().st_size,
            "sha256":hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        })

pd.DataFrame(source_manifest).to_csv(
    REP / "source_sha256_manifest.csv",
    index=False
)

# No raw EEG, annotations, patient-level
# predictions, model binaries, or private
# patient tables are exported in the archive.

print("B09-I PASS",flush=True)


# =================================================
# J. FINAL REPORT
# =================================================

summary = {
    "status":"PASS",
    "patients":52,
    "model_tasks_replayed":728,
    "metric_records_replayed":2912,
    "event_metric_records":len(events),
    "event_configurations":len(event_summary),
    "baseline_statistical_tests":
        len(reference_tests),
    "baseline_holm_significant":int(
        (reference_tests.p_holm<0.05).sum()
    ),
    "spo2_constant_feature_records":int(
        spo2.constant.sum()
    ),
    "common25_all26_exact_patients":int(
        spo2_pred.common25_all26_exact.sum()
    ),
    "source_files_hashed":
        len(source_manifest),
    "previous_batches_verified":
        len(inventory),
    "publication_figures":len(
        list(FIG.glob("*.pdf"))
    ),
    "latex_tables":len(
        list(MAN.glob("*.tex"))
    ),
    "new_model_fits":0,
    "new_fif_reads":0,
    "candidate_event_evaluation_complete":True,
    "clinical_event_validation_complete":False,
    "clinical_timestamp_verified":False,
    "causal_preprocessing_verified":False,
    "independent_external_validation":False,
    "test_threshold_optimization":False,
    "historical_context_values_transcribed":True,
    "raw_patient_data_exported":False
}

report = (
    json.dumps(summary,indent=2)
    + "\n\nSPO2 FEATURE AUDIT\n"
    + spo2_summary.to_string(index=False)
    + "\n\nSPLIT QUALITY\n"
    + quality_summary.to_string(index=False)
    + "\n\nFORWARD SENSITIVITY ANALYSIS\n"
    + forward_sensitivity.to_string(index=False)
    + "\n\nCANDIDATE EVENT EVALUATION\n"
    + event_summary.to_string(index=False)
    + "\n\nREFERENCE COMPARISON\n"
    + reference_summary.to_string(index=False)
    + "\n\nREFERENCE STATISTICAL TESTS\n"
    + reference_tests.to_string(index=False)
    + "\n\nFINAL LIMITATIONS\n"
    + "Candidate events are not clinically verified.\n"
    + "Alarm evaluation is conditional on the "
    + "eligible decision grid.\n"
    + "Original preprocessing causality "
    + "remains unknown.\n"
    + "Historical context values require "
    + "source-table verification.\n"
    + "No independent external validation.\n"
)

(OUT / "B09_final_report.txt").write_text(
    report
)

# Aggregate research package only.
# Keep private patient-level tables excluded.

import tarfile

archive = OUT / "B09_research_package.tar.gz"

with tarfile.open(
    archive,"w:gz"
) as tar:

    for folder in [TABLE,FIG,MAN,REP]:

        tar.add(
            folder,
            arcname=folder.name
        )

    tar.add(
        OUT / "B09_final_report.txt",
        arcname="B09_final_report.txt"
    )

    info = json.dumps(
        summary,indent=2
    ).encode()

    import io

    member = tarfile.TarInfo("summary.json")
    member.size = len(info)
    member.mode = 0o600

    tar.addfile(
        member,io.BytesIO(info)
    )

tmp = OUT / "summary.tmp"

tmp.write_text(
    json.dumps(summary,indent=2)
)

tmp.replace(
    OUT / "summary.json"
)

print(report,flush=True)

print(
    "\nRESEARCH PACKAGE:",
    archive,
    flush=True
)

print("========== BATCH09 ALL PASS ==========")
