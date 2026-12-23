"""Baseline: random forest on the 59 hand-made features.

Fabs like a simple, explainable baseline before a neural network. If the CNN
cannot clearly beat this, the CNN is not worth its complexity.
"""
import time

from sklearn.ensemble import RandomForestClassifier

from wafer import config
from wafer.metrics import score


def train_and_test(d):
    train = d["split"] == "train"
    test = d["split"] == "test"
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   min_samples_leaf=2, n_jobs=-1, random_state=config.SEED)
    start = time.time()
    model.fit(d["features"][train], d["y"][train])
    pred = model.predict(d["features"][test])
    result = score(d["y"][test], pred)
    result["train_seconds"] = time.time() - start
    result["pred"] = pred
    return model, result
