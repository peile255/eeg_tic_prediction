from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from autogluon.tabular import TabularPredictor

ROOT = Path.home() / "eeg_tic_prediction"

X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    random_state=42
)

df = pd.DataFrame(
    X,
    columns=[f"feature_{i}" for i in range(20)]
)
df["label"] = y

train, test = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

predictor = TabularPredictor(
    label="label",
    problem_type="binary",
    eval_metric="roc_auc",
    path=str(ROOT / "results/E00_test_model")
)

predictor.fit(
    train_data=train,
    hyperparameters={
        "GBM": {},
        "RF": {},
        "XGB": {},
        "CAT": {}
    },
    num_cpus=4,
    num_gpus=0,
    time_limit=120
)

predictor = TabularPredictor.load(
    str(ROOT / "results/E00_test_model")
)

prob = predictor.predict_proba(
    test.drop(columns="label")
)[1]

auc = roc_auc_score(test["label"], prob)

leaderboard = predictor.leaderboard(
    test,
    silent=True
)

leaderboard.to_csv(
    ROOT / "results/E00_leaderboard.csv",
    index=False
)

print(leaderboard.to_string(index=False))
print("Test ROC-AUC:", auc)
print("Best model:", predictor.model_best)
print("E00 SMOKE TEST PASSED")
