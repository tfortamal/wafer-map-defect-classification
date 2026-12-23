"""Run everything and write report/REPORT.md with tables and charts.

    python -m wafer.report      # about 15-25 minutes on an Apple M1
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from wafer import baseline, cnn, config
from wafer.data import load_prepared
from wafer.gradcam import gradcam
from wafer.metrics import score

OUT = config.REPORT_DIR
WAFER_CMAP = ListedColormap(["#ffffff", "#9ecae1", "#d62728"])   # outside, good die, defect
log_lines = []


def log(msg):
    print(msg)
    log_lines.append(msg)


def lot_sharing(d):
    """For each pattern: share of its wafers whose lot holds another wafer with the same pattern."""
    out = {}
    for c, name in enumerate(config.CLASSES[1:], start=1):
        lots = d["lots"][d["y"] == c]
        _, inverse, counts = np.unique(lots, return_inverse=True, return_counts=True)
        out[name] = float(np.mean(counts[inverse] >= 2))
    return out


def random_split_check(d):
    """Same random forest, but wafers split at random instead of by lot."""
    rng = np.random.default_rng(config.SEED)
    fake = d.copy()
    fake["split"] = np.where(rng.random(len(d["y"])) < 0.2, "test", "train")
    _, res = baseline.train_and_test(fake)
    return res["macro_f1"]


def plot_examples(d):
    fig, axes = plt.subplots(2, 9, figsize=(16, 4))
    rng = np.random.default_rng(1)
    for c, name in enumerate(config.CLASSES):
        idx = rng.choice(np.flatnonzero(d["y"] == c), 2, replace=False)
        for r in range(2):
            axes[r, c].imshow(d["maps"][idx[r]], cmap=WAFER_CMAP, vmin=0, vmax=2)
            axes[r, c].axis("off")
        axes[0, c].set_title(name, fontsize=11)
    fig.suptitle("WM-811K wafer maps after resizing to 48 x 48 (red = defective die)")
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=110)
    plt.close(fig)


def plot_recall(results):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    names = list(results)
    width = 0.8 / len(names)
    x = np.arange(len(config.CLASSES))
    colors = ["#9e9e9e", "#6baed6", "#08519c"]
    for i, n in enumerate(names):
        vals = [results[n]["recall"][c] for c in config.CLASSES]
        ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width, label=n, color=colors[i])
    ax.set_xticks(x, config.CLASSES)
    ax.set_ylabel("Recall on test wafers")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Per-class recall: how many wafers of each pattern were found")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "recall_by_class.png", dpi=110)
    plt.close(fig)


def plot_confusion(cm, title, path):
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(9), config.CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(9), config.CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(9):
        for j in range(9):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_gradcam(model, d, pred):
    te = np.flatnonzero(d["split"] == "test")
    y = d["y"][te]
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for c, name in enumerate(config.CLASSES[1:], start=1):
        hits = np.flatnonzero((y == c) & (pred == c))
        if not len(hits):
            continue
        i = te[hits[0]]
        cam = gradcam(model, d["maps"][i], c)
        axes[0, c - 1].imshow(d["maps"][i], cmap=WAFER_CMAP, vmin=0, vmax=2)
        axes[0, c - 1].set_title(name, fontsize=11)
        axes[1, c - 1].imshow(d["maps"][i] > 0, cmap="gray", vmin=0, vmax=1.6)
        axes[1, c - 1].imshow(cam, cmap="jet", alpha=0.55)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("Grad-CAM on correctly classified test wafers: top = wafer map, bottom = where the CNN looked")
    fig.tight_layout()
    fig.savefig(OUT / "gradcam.png", dpi=110)
    plt.close(fig)


def table(results):
    names = list(results)
    rows = ["| Pattern | Test wafers | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names)]
    for c in config.CLASSES:
        n = int(results[names[0]]["confusion"][config.CLASSES.index(c)].sum())
        rows.append(f"| {c} | {n:,} | " + " | ".join(f"{results[k]['recall'][c]:.2f}" for k in names) + " |")
    rows.append("| **Macro F1** | | " + " | ".join(f"**{results[k]['macro_f1']:.3f}**" for k in names) + " |")
    rows.append("| Accuracy | | " + " | ".join(f"{results[k]['accuracy']:.3f}" for k in names) + " |")
    return "\n".join(rows)


def main():
    OUT.mkdir(exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    d = load_prepared()
    counts = np.bincount(d["y"], minlength=9)
    log(f"{len(d['y']):,} labelled wafers; split: " +
        ", ".join(f"{s} {np.sum(d['split'] == s):,}" for s in ("train", "val", "test")))
    overlap = set(d["lots"][d["split"] == "train"]) & set(d["lots"][d["split"] == "test"])
    log(f"Lots in both train and test: {len(overlap)}")
    plot_examples(d)

    log("Random forest on hand-made features ...")
    _, rf = baseline.train_and_test(d)
    log(f"  macro F1 {rf['macro_f1']:.3f} ({rf['train_seconds']:.0f} s)")
    rf_random = random_split_check(d)
    log(f"  same model, random wafer split instead of lot split: macro F1 {rf_random:.3f}")

    results = {"Random forest (features)": rf}
    models = {}
    for weighted in (False, True):
        name = "CNN, class-weighted" if weighted else "CNN, plain"
        log(f"{name} ...")
        model, info = cnn.train(d, weighted=weighted, log=log)
        res = cnn.test(model, d)
        res.update(info)
        log(f"  test macro F1 {res['macro_f1']:.3f} (best validation {info['best_val_f1']:.3f}, "
            f"{info['train_seconds'] / 60:.1f} min on {cnn.DEVICE})")
        results[name] = res
        models[name] = model
        torch.save(model.state_dict(), config.MODEL_DIR / f"{'weighted' if weighted else 'plain'}.pt")

    best_name = max(["CNN, plain", "CNN, class-weighted"], key=lambda k: results[k]["best_val_f1"])
    best = results[best_name]
    plot_recall(results)
    plot_confusion(best["confusion"], f"{best_name}: confusion matrix on test wafers (row-normalised)",
                   OUT / "confusion_cnn.png")
    plot_confusion(rf["confusion"], "Random forest: confusion matrix on test wafers (row-normalised)",
                   OUT / "confusion_rf.png")
    plot_gradcam(models[best_name], d, best["pred"])
    sharing = lot_sharing(d)

    summary = {k: {"macro_f1": v["macro_f1"], "accuracy": v["accuracy"], "recall": v["recall"],
                   "confusion": v["confusion"].tolist()} for k, v in results.items()}
    summary["rf_random_split_macro_f1"] = rf_random
    summary["best_cnn"] = best_name
    summary["lot_sharing"] = sharing
    summary["class_counts"] = dict(zip(config.CLASSES, counts.tolist()))
    (OUT / "results.json").write_text(json.dumps(summary, indent=2, default=float))

    rare = ["Donut", "Near-full", "Scratch"]
    md = f"""# Results

Generated by `python -m wafer.report`. Every number below comes from `report/results.json`.

## Data

{len(d['y']):,} labelled wafer maps from WM-811K, split by lot: train {np.sum(d['split'] == 'train'):,}, validation {np.sum(d['split'] == 'val'):,}, test {np.sum(d['split'] == 'test'):,}. Lots in both train and test: {len(overlap)}.

| Pattern | Wafers |
|---|---|
""" + "\n".join(f"| {c} | {n:,} |" for c, n in zip(config.CLASSES, counts)) + f"""

![Examples](examples.png)

## Test results (recall per pattern, macro F1)

{table(results)}

The CNN chosen by validation score is **{best_name}**.

![Recall by class](recall_by_class.png)

Rare patterns, recall (plain CNN -> class-weighted CNN): """ + ", ".join(
        f"{c} {results['CNN, plain']['recall'][c]:.2f} -> {results['CNN, class-weighted']['recall'][c]:.2f}" for c in rare) + f"""

![Confusion matrix, CNN](confusion_cnn.png)
![Confusion matrix, random forest](confusion_rf.png)

## Why the split is by lot

Share of each pattern's wafers that share their lot with another wafer of the same pattern:

| Pattern | Share |
|---|---|
""" + "\n".join(f"| {k} | {v:.0%} |" for k, v in sharing.items()) + f"""

Splitting wafers at random instead of by lot gives the random forest a macro F1 of {rf_random:.3f}, against {rf['macro_f1']:.3f} with the lot split.

## Grad-CAM

![Grad-CAM](gradcam.png)

## Training log

```
""" + "\n".join(log_lines) + "\n```\n"
    (OUT / "REPORT.md").write_text(md)
    print(f"Wrote {OUT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
