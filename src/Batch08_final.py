from pathlib import Path
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)
from scipy.stats import wilcoxon

ROOT = Path.cwd()
OLD = ROOT / "results/Batch07I"
FEATURES = ROOT / "results/Batch07II"
OUT = ROOT / "results/Batch08"

SEED = 20260810

CONFIGS = [
    ("C00",20,0,20,"Standard19","LGBM","Interval"),
    ("C01",20,0,20,"Common25","LGBM","Interval"),
    ("C02",20,0,20,"SpO2","LGBM","Interval"),
    ("C03",20,0,20,"All26","LGBM","Interval"),
    ("C04",5,0,20,"Standard19","LGBM","Interval"),
    ("C05",60,0,20,"Standard19","LGBM","Interval"),
    ("C06",20,5,20,"Standard19","LGBM","Interval"),
    ("C07",20,20,20,"Standard19","LGBM","Interval"),
    ("C08",20,0,1,"Standard19","LGBM","Interval"),
    ("C09",20,0,20,"Standard19","Logistic","Interval"),
    ("C10",20,0,20,"Standard19","Balanced","Interval"),
    ("C11",20,5,20,"Standard19","LGBM","Onset")
]

COLS = {
    "Standard19": np.arange(95),
    "Common25": np.arange(125),
    "SpO2": np.arange(125,130),
    "All26": np.arange(130)
}

METRICS = [
    "auc", "ap", "ap_gain", "normalized_ap",
    "f1", "recall", "specificity", "brier"
]


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def marker_pairs(task, duration):

    df = pd.read_csv(
        OLD / "tasks" / f"{task:03d}"
        / "annotations_private.csv"
    )

    df = df.sort_values(
        "onset_seconds", kind="stable"
    )

    pending = None
    pairs = []

    # Exact FIRST strategy selected in Batch07-I2.
    for a in df.itertuples(index=False):
        t = float(a.onset_seconds)

        if a.marker == "ON":
            if pending is None:
                pending = t

        elif a.marker == "OFF":
            if pending is not None:
                if 0 <= pending < t <= duration:
                    pairs.append((pending,t))
                pending = None

    return pairs


def labels(pairs, target, horizon, onset=False):

    delta = np.zeros(
        len(target)+1, dtype=np.int32
    )

    ends = target + horizon

    for a,b in pairs:

        lo = np.searchsorted(
            ends, a, side="right"
        )

        hi = np.searchsorted(
            target, a if onset else b,
            side="right" if onset else "left"
        )

        if hi > lo:
            delta[lo] += 1
            delta[hi] -= 1

    return (np.cumsum(delta[:-1]) > 0).astype(
        np.int8
    )


def load_legacy_labels(pid,h):

    path = (
        ROOT / "data/features"
        / f"patient{pid}_20_1_{h}.npz"
    )

    with np.load(path, allow_pickle=False) as obj:

        keys = [
            k for k in obj.files
            if k.lower() in {
                "label","labels","class_label",
                "class_labels","y"
            }
        ]

        assert len(keys) == 1

        return np.asarray(
            obj[keys[0]]
        ).reshape(-1).astype(np.int8)


def prepare():

    for path in [
        FEATURES / "summary.json",
        ROOT / "results/Batch07I2/summary.json"
    ]:
        assert json.loads(
            path.read_text()
        )["status"] == "PASS"

    align = pd.read_csv(
        OLD / "all_window_alignment.csv"
    )

    cohort = sorted(
        align.loc[
            align.horizon == 20, "patient"
        ].astype(int).unique()
    )

    assert len(cohort) == 52

    meta = pd.read_csv(
        OLD / "patient_metadata.csv"
    ).set_index("patient")

    previous = pd.read_csv(
        ROOT / "results/Batch07I2/all_candidates.csv"
    )

    previous = previous[
        previous.rule_id == 1
    ].set_index(["patient","horizon"])

    audit = []
    inventory = []

    for pid in cohort:

        m = meta.loc[pid]
        task = int(m.task)
        duration = m.n_samples / m.sfreq

        pairs = marker_pairs(task,duration)

        # Reproduce historical reconstruction results.
        for h in [1,20]:

            path = (
                ROOT / "data/features"
                / f"patient{pid}_20_1_{h}.npz"
            )

            if not path.exists():
                continue

            y = load_legacy_labels(pid,h)

            p = labels(
                pairs,
                np.arange(len(y))+20,
                h
            )

            tp = int(((y==1)&(p==1)).sum())
            fp = int(((y==0)&(p==1)).sum())
            fn = int(((y==1)&(p==0)).sum())
            tn = int(((y==0)&(p==0)).sum())

            ref = previous.loc[(pid,h)]

            assert (
                tp,fp,fn,tn
            ) == tuple(
                int(ref[k])
                for k in ["tp","fp","fn","tn"]
            ), f"FIRST replay failed: {pid}, {h}"

        # Shared target-time grid across configurations.
        target = np.arange(
            80,
            int(np.floor(duration))-20+1,
            dtype=np.int64
        )

        assert len(target) > 100

        y20 = labels(pairs,target,20)
        y1 = labels(pairs,target,1)
        yonset = labels(
            pairs,target,20,onset=True
        )

        # Exclude ongoing or intervening events
        # for the onset-specific configuration.
        at_risk = np.ones(
            len(target), dtype=bool
        )

        for a,b in pairs:

            decision = target-5

            at_risk &= ~(
                (a < target) & (b > decision)
            )

        arrays = {
            "target": target,
            "y20": y20,
            "y1": y1,
            "yonset": yonset,
            "onset_at_risk": at_risk,
            "event_starts": np.asarray(
                [a for a,b in pairs],
                dtype=float
            )
        }

        for w in [5,20,60]:

            with np.load(
                FEATURES / "tasks"
                / f"{task:03d}"
                / f"features_w{w}.npz",
                allow_pickle=False
            ) as obj:

                X = obj["features"]

                assert X.shape[1] == 130
                assert np.isfinite(X).all()

                for gap in [0,5,20]:

                    idx = target-w-gap

                    assert idx.min() >= 0
                    assert idx.max() < len(X)

                    arrays[f"X_w{w}_g{gap}"] = (
                        X[idx]
                    )

                    for h in [1,20]:

                        old = obj[
                            f"label_g{gap}_h{h}"
                        ][idx]

                        new = y1 if h==1 else y20

                        assert (old >= 0).all()

                        audit.append({
                            "patient":pid,
                            "window":w,
                            "gap":gap,
                            "horizon":h,
                            "windows":len(new),
                            "changed_labels":int(
                                (old!=new).sum()
                            )
                        })

        np.savez_compressed(
            OUT / "datasets" / f"p{pid}.npz",
            **arrays
        )

        inventory.append({
            "patient":pid,
            "windows":len(target),
            "positive_h1":int(y1.sum()),
            "positive_h20":int(y20.sum()),
            "positive_onset":int(
                yonset[at_risk].sum()
            ),
            "onset_eligible":int(at_risk.sum()),
            "candidate_events":len(pairs)
        })

        print("PREP PASS:",pid,flush=True)

    pd.DataFrame(audit).to_csv(
        OUT / "label_consistency_audit.csv",
        index=False
    )

    pd.DataFrame(inventory).to_csv(
        OUT / "cohort_inventory.csv",
        index=False
    )

    tasks = []

    for config in CONFIGS:

        for pid in cohort:
            tasks.append({
                "config":config[0],
                "patient":pid,
                "protocol":"LOSO"
            })

    for config in ["C00","C11"]:

        for pid in cohort:
            tasks.append({
                "config":config,
                "patient":pid,
                "protocol":"FORWARD"
            })

    pd.DataFrame(tasks).to_csv(
        OUT / "task_manifest.csv",
        index=False
    )

    pd.DataFrame(
        CONFIGS,
        columns=[
            "config","window","gap","horizon",
            "channels","model","target_type"
        ]
    ).to_csv(
        OUT / "configurations.csv",
        index=False
    )

    save_json(
        OUT / "prep_summary.json",
        {
            "status":"PASS",
            "patients":52,
            "tasks":len(tasks),
            "first_rule_replay":"PASS",
            "changed_labels":int(
                pd.DataFrame(audit)
                .changed_labels.sum()
            ),
            "clinical_timestamp_verified":False
        }
    )


def load_data(pid,config):

    _,w,g,h,ch,model,kind = config

    with np.load(
        OUT / "datasets" / f"p{pid}.npz",
        allow_pickle=False
    ) as obj:

        X = obj[
            f"X_w{w}_g{g}"
        ][:,COLS[ch]]

        t = obj["target"]

        if kind == "Onset":
            y = obj["yonset"]
            mask = obj["onset_at_risk"]
        else:
            y = obj[f"y{h}"]
            mask = np.ones(len(y),dtype=bool)

        return X[mask],y[mask],t[mask]


def make_model(kind):

    if kind == "Logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1,
                max_iter=1000,
                random_state=SEED
            )
        )

    return LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        class_weight=(
            "balanced"
            if kind=="Balanced"
            else None
        ),
        random_state=SEED,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1
    )


def predict(model,X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        return model.predict_proba(X)[:,1]


def fit_predict(kind,X,y,test):

    if len(np.unique(y)) < 2:
        return np.full(
            len(test),float(y.mean())
        )

    model = make_model(kind)
    model.fit(X,y)

    return predict(model,test)


def metric_row(y,p,threshold):

    pred = p > threshold

    tp = int(((y==1)&pred).sum())
    fp = int(((y==0)&pred).sum())
    fn = int(((y==1)&~pred).sum())
    tn = int(((y==0)&~pred).sum())

    prev = float(y.mean())

    ap = (
        average_precision_score(y,p)
        if 0 < prev < 1 else np.nan
    )

    return {
        "windows":len(y),
        "positive":int(y.sum()),
        "prevalence":prev,
        "auc":(
            roc_auc_score(y,p)
            if 0 < prev < 1 else np.nan
        ),
        "ap":ap,
        "ap_gain":ap-prev,
        "normalized_ap":(
            (ap-prev)/(1-prev)
            if prev<1 else np.nan
        ),
        "f1":(
            2*tp/(2*tp+fp+fn)
            if tp+fn else np.nan
        ),
        "recall":(
            tp/(tp+fn)
            if tp+fn else np.nan
        ),
        "specificity":(
            tn/(tn+fp)
            if tn+fp else np.nan
        ),
        "precision":(
            tp/(tp+fp)
            if tp+fp else 0
        ),
        "brier":brier_score_loss(y,p),
        "tp":tp,"fp":fp,"fn":fn,"tn":tn
    }


def run_task(task):

    started = time.time()

    manifest = pd.read_csv(
        OUT / "task_manifest.csv"
    )

    row = manifest.iloc[task]

    config = next(
        c for c in CONFIGS
        if c[0]==row.config
    )

    pid = int(row.patient)
    kind = config[5]

    dest = OUT / "tasks" / f"{task:04d}"
    dest.mkdir(parents=True,exist_ok=True)

    (dest / "summary.json").unlink(
        missing_ok=True
    )

    cohort = pd.read_csv(
        OUT / "cohort_inventory.csv"
    ).patient.astype(int).tolist()

    Xtest,ytest,ttest = load_data(pid,config)

    if row.protocol == "LOSO":

        others = [p for p in cohort if p!=pid]

        # Patient-disjoint threshold validation.
        rng = np.random.default_rng(SEED+pid)

        val_ids = set(
            rng.permutation(others)[:10]
        )

        trX,trY,vaX,vaY = [],[],[],[]

        for p in others:

            X,y,t = load_data(p,config)

            if p in val_ids:
                vaX.append(X)
                vaY.append(y)
            else:
                trX.append(X)
                trY.append(y)

        Xtr = np.concatenate(trX)
        ytr = np.concatenate(trY)

        Xval = np.concatenate(vaX)
        yval = np.concatenate(vaY)

        del trX,trY,vaX,vaY

        # Keep model fixed after threshold selection.
        # No test patient is used in either operation.

    else:

        # Same-patient forward validation.
        # 60% training, 20% validation, 20% testing.
        # Purge 120 seconds around split boundaries.

        t0 = int(ttest.min())
        t1 = int(ttest.max())+1

        cut1 = t0 + int((t1-t0)*0.6)
        cut2 = t0 + int((t1-t0)*0.8)

        train = ttest < cut1-120

        val = (
            (ttest>=cut1)
            & (ttest<cut2-120)
        )

        test = ttest>=cut2

        Xtr,ytr = Xtest[train],ytest[train]
        Xval,yval = Xtest[val],ytest[val]

        Xtest,ytest,ttest = (
            Xtest[test],ytest[test],ttest[test]
        )

        assert len(ytr)>0
        assert len(yval)>0
        assert len(ytest)>0

    combined = np.concatenate(
        [Xval,Xtest],axis=0
    )

    p = fit_predict(
        kind,Xtr,ytr,combined
    )

    pval = p[:len(yval)]
    ptest = p[len(yval):]

    assert np.isfinite(ptest).all()

    thresholds = {"Fixed050":0.5}

    neg = pval[yval==0]

    if len(neg):

        for spec in [90,95,99]:

            thresholds[f"Spec{spec}"] = float(
                np.quantile(
                    neg,spec/100,
                    method="higher"
                )
            )

    else:

        for spec in [90,95,99]:
            thresholds[f"Spec{spec}"] = 1.0

    rows = []

    for name,threshold in thresholds.items():

        rows.append({
            "task":task,
            "config":row.config,
            "protocol":row.protocol,
            "patient":pid,
            "threshold_type":name,
            "threshold":threshold,
            **metric_row(
                ytest,ptest,threshold
            )
        })

    pd.DataFrame(rows).to_csv(
        dest / "metrics.csv",
        index=False
    )

    np.savez_compressed(
        dest / "predictions.npz",
        target=ttest,
        label=ytest,
        probability=ptest
    )

    save_json(
        dest / "summary.json",
        {
            "status":"PASS",
            "task":task,
            "patient":pid,
            "config":row.config,
            "protocol":row.protocol,
            "train_windows":len(ytr),
            "validation_windows":len(yval),
            "test_windows":len(ytest),
            "train_positive":int(ytr.sum()),
            "validation_positive":int(yval.sum()),
            "test_positive":int(ytest.sum()),
            "thresholds":thresholds,
            "elapsed_seconds":time.time()-started
        }
    )

    print(
        "TASK PASS:",
        task,row.config,pid,row.protocol,
        flush=True
    )


def bootstrap(values,rng):

    v = np.asarray(values,dtype=float)
    v = v[np.isfinite(v)]

    if not len(v):
        return np.nan,np.nan

    idx = rng.integers(
        0,len(v),size=(10000,len(v))
    )

    return tuple(
        np.quantile(
            v[idx].mean(axis=1),
            [0.025,0.975]
        )
    )


def holm(p):

    p = np.asarray(p,dtype=float)
    order = np.argsort(p)

    adjusted = np.maximum.accumulate(
        p[order] *
        np.arange(len(p),0,-1)
    )

    out = np.empty(len(p))
    out[order] = np.minimum(adjusted,1)

    return out


def report():

    manifest = pd.read_csv(
        OUT / "task_manifest.csv"
    )

    frames = []
    summaries = []

    for task in range(len(manifest)):

        dest = OUT / "tasks" / f"{task:04d}"

        obj = json.loads(
            (dest / "summary.json").read_text()
        )

        assert obj["status"]=="PASS"
        assert obj["task"]==task

        expected = manifest.iloc[task]

        assert obj["patient"]==expected.patient
        assert obj["config"]==expected.config
        assert obj["protocol"]==expected.protocol

        summaries.append(obj)

        frame = pd.read_csv(
            dest / "metrics.csv"
        )

        assert len(frame)==4

        frames.append(frame)

    df = pd.concat(
        frames,ignore_index=True
    )

    df.to_csv(
        OUT / "all_patient_metrics.csv",
        index=False
    )

    pd.DataFrame(summaries).to_csv(
        OUT / "task_summaries.csv",
        index=False
    )

    rng = np.random.default_rng(SEED)

    macro = []
    ci = []

    for key,g in df.groupby([
        "protocol","config","threshold_type"
    ]):

        protocol,config,threshold = key

        macro.append({
            "protocol":protocol,
            "config":config,
            "threshold_type":threshold,
            "patients":len(g),
            **{
                m:g[m].mean()
                for m in METRICS
            }
        })

        for metric in METRICS:

            lo,hi = bootstrap(g[metric],rng)

            ci.append({
                "protocol":protocol,
                "config":config,
                "threshold_type":threshold,
                "metric":metric,
                "n":int(g[metric].notna().sum()),
                "mean":g[metric].mean(),
                "ci_low":lo,
                "ci_high":hi
            })

    macro = pd.DataFrame(macro)

    macro.to_csv(
        OUT / "patient_macro_metrics.csv",
        index=False
    )

    pd.DataFrame(ci).to_csv(
        OUT / "bootstrap_ci.csv",
        index=False
    )

    # Fixed-threshold, paired LOSO comparisons.
    base = df[
        (df.protocol=="LOSO")
        & (df.threshold_type=="Fixed050")
    ]

    reference = base[
        base.config=="C00"
    ].set_index("patient")

    tests = []

    # C08 and C11 change the target definition;
    # report descriptively rather than treating
    # them as equivalent classification tasks.
    for config in [
        "C01","C02","C03","C04","C05",
        "C06","C07","C09","C10"
    ]:

        other = base[
            base.config==config
        ].set_index("patient")

        for metric in METRICS:

            d = (
                other[metric]-reference[metric]
            ).dropna().to_numpy()

            if not len(d):
                continue

            p = (
                float(wilcoxon(d).pvalue)
                if np.any(d!=0)
                else 1.0
            )

            lo,hi = bootstrap(d,rng)

            tests.append({
                "config":config,
                "reference":"C00",
                "metric":metric,
                "n":len(d),
                "mean_difference":float(d.mean()),
                "ci_low":lo,
                "ci_high":hi,
                "p_raw":p
            })

    tests = pd.DataFrame(tests)

    tests["p_holm"] = holm(tests.p_raw)

    tests.to_csv(
        OUT / "paired_statistics.csv",
        index=False
    )

    main = macro[
        macro.threshold_type=="Fixed050"
    ]

    operating = macro[
        (macro.threshold_type=="Spec95")
        & macro.config.isin(["C00","C11"])
    ]

    summary = {
        "status":"PASS",
        "patients":52,
        "configurations":12,
        "loso_tasks":624,
        "forward_tasks":104,
        "completed_tasks":len(manifest),
        "patient_metric_records":len(df),
        "statistical_tests":len(tests),
        "holm_significant":int(
            (tests.p_holm<0.05).sum()
        ),
        "bootstrap_repetitions":10000,
        "test_threshold_optimization":False,
        "common_target_grid":True,
        "clinical_timestamp_verified":False,
        "causal_preprocessing_verified":False,
        "independent_external_validation":False,
        "event_level_evaluation_complete":False
    }

    text = (
        json.dumps(summary,indent=2)
        + "\n\nMAIN RESULTS\n"
        + main.to_string(index=False)
        + "\n\nOPERATING POINTS\n"
        + operating.to_string(index=False)
        + "\n\nSIGNIFICANT COMPARISONS\n"
        + tests[
            tests.p_holm<0.05
        ].to_string(index=False)
        + "\n\nLIMITATIONS\n"
        + "Candidate marker labels are not "
        + "clinically verified.\n"
        + "LOSO threshold validation uses "
        + "10 additional training patients.\n"
        + "Forward validation is personalized, "
        + "not unseen-patient evaluation.\n"
        + "Patient bootstrap intervals are "
        + "descriptive under shared training sets.\n"
        + "Event-level evaluation remains pending.\n"
    )

    (OUT / "B08_report.txt").write_text(text)

    save_json(
        OUT / "summary.json",summary
    )

    print(text)


if __name__=="__main__":

    mode = sys.argv[1]

    if mode=="PREP":
        prepare()
    elif mode=="TRAIN":
        run_task(int(sys.argv[2]))
    elif mode=="REPORT":
        report()
    else:
        raise ValueError(mode)
