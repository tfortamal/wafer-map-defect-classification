"""Load WM-811K, resize every wafer map to one size, and split by lot.

In the raw file each wafer map is a small grid:
    0 = outside the wafer, 1 = good die, 2 = defective die.
Maps come in hundreds of sizes (different die sizes), so they are resized to
SIZE x SIZE before a model can use them.

    python -m wafer.data      # builds data/wafers_48.npz (about 1 minute)
"""
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from wafer import config
from wafer.features import extract_features


def load_raw(path=config.DATA_FILE):
    """Read the 2015 pickle. It was saved with an old pandas, whose module names moved."""
    import pandas.core.indexes as indexes
    import pandas.core.indexes.base as base
    sys.modules.setdefault("pandas.indexes", indexes)
    sys.modules.setdefault("pandas.indexes.base", base)
    return pd.read_pickle(path)


def first_label(cell):
    """Labels are stored as [['Center']] or as an empty array for unlabelled wafers."""
    return cell[0][0] if len(cell) else None


def resize_map(wafer_map, size=config.SIZE):
    """Resize a 0/1/2 map to size x size without losing thin defects.

    Plain nearest-neighbour resizing drops one-die-wide scratches when a large
    map is shrunk. Instead, resize two masks with area averaging:
    - wafer: a cell is on the wafer if at least half of it was wafer;
    - defect: a cell is defective if at least 20% of it was defective dies.
    """
    wafer = (wafer_map > 0).astype(np.float32)
    defect = (wafer_map == 2).astype(np.float32)
    wafer_small = cv2.resize(wafer, (size, size), interpolation=cv2.INTER_AREA)
    defect_small = cv2.resize(defect, (size, size), interpolation=cv2.INTER_AREA)
    out = (wafer_small >= 0.5).astype(np.uint8)
    out[(defect_small >= 0.2) & (out == 1)] = 2
    return out


def split_by_lot(labels, lots, seed=config.SEED):
    """70/10/20 train/validation/test split where all wafers of one lot stay together.

    Wafers in one lot went through the line together and often share a pattern.
    If a lot sat in both train and test, the test score would be too optimistic.
    """
    y = np.asarray(labels)
    groups = np.asarray(lots)
    split = np.empty(len(y), dtype="<U5")
    # 5 folds -> one fold (20%) is the test set
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest, test = next(outer.split(np.zeros(len(y)), y, groups))
    split[test] = "test"
    # 8 folds of the rest -> one fold (12.5% of 80% = 10%) is validation
    inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    train_i, val_i = next(inner.split(np.zeros(len(rest)), y[rest], groups[rest]))
    split[rest[train_i]] = "train"
    split[rest[val_i]] = "val"
    return split


def prepare():
    print(f"Reading {config.DATA_FILE} ...")
    df = load_raw()
    print(f"  {len(df):,} wafers in the file")
    df["label"] = df["failureType"].apply(first_label)
    df = df[df["label"].notna()].reset_index(drop=True)
    print(f"  {len(df):,} have a label; the rest are unlabelled and not used")

    maps = np.stack([resize_map(m) for m in df["waferMap"]])
    print(f"  resized to {maps.shape}")
    feats = np.stack([extract_features(m) for m in maps])
    print(f"  {feats.shape[1]} hand-made features per wafer")

    y = df["label"].map({c: i for i, c in enumerate(config.CLASSES)}).to_numpy()
    lots = np.asarray(df["lotName"].astype(str), dtype=str)   # plain text, so it loads without pickle
    split = split_by_lot(y, lots)
    for name in ("train", "val", "test"):
        print(f"  {name}: {np.sum(split == name):,} wafers")

    config.CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.CACHE, maps=maps, features=feats, y=y, lots=lots,
                        split=split, die_count=df["waferMap"].apply(lambda m: int((m > 0).sum())).to_numpy())
    print(f"Saved {config.CACHE}")


def load_prepared():
    if not config.CACHE.exists():
        prepare()
    d = np.load(config.CACHE)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    prepare()
