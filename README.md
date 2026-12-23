# Wafer Map Defect Classification (WM-811K)

Classifies **real semiconductor wafer maps** into the 9 failure patterns that fab engineers use to find the cause of yield loss (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none). Data: 172,950 labelled wafer maps from real production (WM-811K, Wu et al. 2015).

The project compares an explainable baseline with a CNN, handles extreme class imbalance, and evaluates the way a fab would need it: **split by lot**, with **recall for every pattern**.

![Examples](report/examples.png)

## Results (34,932 test wafers from lots never seen in training)

| Pattern | Test wafers | Random forest (59 features) | CNN, plain | CNN, class-weighted |
|---|---|---|---|---|
| none | 29,852 | 0.99 | 1.00 | 0.98 |
| Center | 815 | 0.81 | 0.90 | 0.92 |
| Donut | 102 | 0.74 | 0.76 | 0.88 |
| Edge-Loc | 1,021 | 0.57 | 0.75 | 0.80 |
| Edge-Ring | 1,990 | 0.95 | 0.97 | 0.97 |
| Loc | 766 | 0.41 | 0.66 | 0.75 |
| Near-full | 30 | 0.93 | 0.87 | 0.90 |
| Random | 128 | 0.91 | 0.95 | 0.93 |
| Scratch | 228 | 0.39 | 0.61 | 0.77 |
| **Macro F1** | | **0.788** | **0.861** | **0.840** |
| Accuracy | | 0.956 | 0.974 | 0.968 |

Numbers are recall unless marked. Full report with confusion matrices: [report/REPORT.md](report/REPORT.md).

What the numbers say:

1. **The CNN clearly beats the feature baseline** (macro F1 0.861 vs 0.788). The biggest gains are on the patterns hand-made features describe badly: Scratch (0.39 to 0.61) and Loc (0.41 to 0.66).
2. **Class weighting is a trade-off, not a free win.** Weighting rare classes raised recall on Scratch (0.61 to 0.77), Donut (0.76 to 0.88) and Loc (0.66 to 0.75), but more normal wafers were flagged (recall on "none" 1.00 to 0.98, 391 extra false alarms on 29,852 wafers (514 vs 123)), so overall macro F1 fell from 0.861 to 0.840. Which model to use depends on the cost of a missed scratch versus an extra review.
3. **Honest model selection.** The weighted CNN had the better validation score (0.827 vs 0.825), so it is the one the pipeline selects, although the plain CNN scored higher on test. Choosing by test score would have been cheating; the gap is within run-to-run noise.
4. **Accuracy hides the problem.** 85% of wafers are "none", so a model can be 95% accurate and still miss most scratches (the random forest: 95.6% accuracy, 39% Scratch recall). That is why the table reports recall per pattern.

![Recall by class](report/recall_by_class.png)

## Why the split is by lot

Wafers of one lot go through the same tools, so patterns repeat within a lot: 95% of Edge-Ring wafers and 77% of Center wafers share their lot with another wafer of the same pattern. The split keeps every lot entirely in train, validation or test (0 lots shared). With a random wafer split the random forest scores macro F1 0.801 instead of 0.788, a small but real optimistic bias.

## Does the CNN look at the defect?

Grad-CAM on correctly classified test wafers: the heat sits on the scratch line, the local cluster, the edge arc and the donut ring, not on empty wafer area.

![Grad-CAM](report/gradcam.png)

## What each pattern usually means in a fab

See [docs/defect-patterns.md](docs/defect-patterns.md) (with sources): for example Edge-Ring with etching problems, Scratch with wafer handling, Center with deposition problems.

## How it works

```
LSWMD.pkl (811,457 wafers, 2 GB)
 -> wafer/data.py      keep the 172,950 labelled maps; resize each to 48x48 without losing thin scratches;
                       70/10/20 split by lot (StratifiedGroupKFold)
 -> wafer/features.py  59 features: 13 region densities, 40 Radon-transform values, 6 geometry values
 -> wafer/baseline.py  random forest (balanced class weights)
 -> wafer/cnn.py       3-block CNN, 2 input channels (wafer, defect); rotation/flip augmentation
                       (physically valid for wafers); plain vs 1/sqrt(frequency) class weights;
                       best epoch chosen on validation
 -> wafer/gradcam.py   Grad-CAM
 -> wafer/report.py    tables, charts, report/REPORT.md, report/results.json
```

Resizing note: maps come in hundreds of sizes. Nearest-neighbour shrinking deletes one-die-wide scratches, so the wafer and defect masks are resized separately with area averaging and a cell counts as defective if at least 20% of it was defective (tested in `tests/test_wafer.py`).

## Run it

```bash
pip install -r requirements.txt
# download LSWMD.pkl from https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map
export WM811K_PATH=/path/to/LSWMD.pkl
python -m wafer.data      # prepare maps, features and split (about 6 minutes)
python -m wafer.report    # train all models and write the report (about 60 minutes on an Apple M1)
python -m pytest -q       # 8 unit tests
```

## What I would do next

- Repeat the CNN training with several seeds to put error bars on the plain vs weighted comparison.
- Set a per-pattern decision threshold from a stated cost of misses versus false alarms, as in a real yield review.
- Mixed-type patterns (MixedWM38) and export to ONNX for the [C++ inference service](https://github.com/tfortamal/pcb-inference-cpp).

## Data and licence

WM-811K: Wu, Jang and Chen, *Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets*, IEEE Transactions on Semiconductor Manufacturing 28(1), 2015. The data is not included in this repository.

Built with AI-assisted development (Claude Code). Code: MIT licence.
