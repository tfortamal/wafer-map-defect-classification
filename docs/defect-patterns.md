# What each wafer-map pattern usually points to

A wafer map comes from **wafer test** (probe), after the front-end steps (oxidation, lithography, etch, deposition, implantation). Every die is marked good or bad. When the bad dies form a shape, the shape is a clue to which process step or tool caused it, so engineers classify the pattern before they start a root-cause investigation.

The table below only says what the published literature associates with each pattern. In a real fab the link is confirmed with the lot's process history (which tools and chambers each wafer went through), not from the map alone.

| Pattern | What it looks like | Usually associated with | Source |
|---|---|---|---|
| Center | Bad dies clustered in the middle | Thin-film deposition problems; particle contamination | [2], [1] |
| Donut | A ring of bad dies part-way out from the centre | Poor uniformity from an etching step | [1] |
| Edge-Ring | Bad dies all around the wafer edge | Problems in the etching step | [2] |
| Edge-Loc | A cluster of bad dies at one part of the edge | Particles (foreign material such as dust) during processing | [1] |
| Loc | A cluster of bad dies somewhere inside the wafer | Particles during processing | [1] |
| Scratch | A thin line or arc of bad dies | Machine handling of the wafer | [2], citing Wang and Bensmail (2006) |
| Random | Bad dies scattered with no shape | Can come from early process steps; no single local cause | [1] |
| Near-full | Almost every die is bad | Can come from early process steps; a wafer-level failure | [1] |
| none | No pattern | Normal variation | |

## Why the shape matters more than the count

Two wafers with the same yield can need completely different actions. Twenty bad dies in a line (Scratch) send an engineer to the wafer handling robot; twenty bad dies around the edge (Edge-Ring) send them to an etch chamber. That is why this project reports **recall for every pattern**, not just overall accuracy: a model that is 95% accurate by calling almost everything "none" would miss the wafers that matter.

## Why the same pattern repeats within a lot

Wafers in one lot travel through the line together and usually see the same tools. A tool problem therefore tends to mark several wafers of the same lot with the same pattern. The project measures this (see `report/REPORT.md`, "Why the split is by lot") and, for the same reason, never lets one lot appear in both the training and the test data.

## Sources

1. Shin E., Yoo C. D. (2023). *Efficient Convolutional Neural Networks for Semiconductor Wafer Bin Map Classification.* Sensors 23(4):1926. doi:10.3390/s23041926
2. Chen Y., Zhao M., Xu Z., Li K., Ji J. (2023). *Wafer defect recognition method based on multi-scale feature fusion.* Frontiers in Neuroscience 17:1202985. doi:10.3389/fnins.2023.1202985
3. Wu M.-J., Jang J.-S. R., Chen J.-L. (2015). *Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets.* IEEE Transactions on Semiconductor Manufacturing 28(1):1-12. (The WM-811K dataset and the feature set used by the baseline.)
