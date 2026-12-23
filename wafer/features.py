"""Hand-made features for the baseline, after Wu, Jang and Chen (2015).

Three groups, 59 numbers per wafer:
- density (13): share of defective dies in 13 regions (9 inner cells + 4 edge bands);
- radon (40): the Radon transform projects the defect mask along 18 angles;
  a line (scratch) gives a sharp peak at one angle, a ring or blob does not;
- geometry (6): size, shape and position of the largest defect cluster.
"""
import numpy as np
from skimage.measure import label, regionprops
from skimage.transform import radon

ANGLES = np.arange(0, 180, 10)


def density_features(wafer_map):
    """13 region densities: the map is cut into a 5x5 grid.
    The 9 inner cells are kept separately; the 16 outer cells form 4 edge bands."""
    n = wafer_map.shape[0]
    edges = np.linspace(0, n, 6).astype(int)
    on_wafer = wafer_map > 0
    defect = wafer_map == 2

    def density(rows, cols):
        w = on_wafer[rows][:, cols].sum()
        return defect[rows][:, cols].sum() / w if w else 0.0

    r = [slice(edges[i], edges[i + 1]) for i in range(5)]   # the 5 row/column bands
    out = []
    for i in range(1, 4):            # 9 inner cells
        for j in range(1, 4):
            out.append(density(r[i], r[j]))
    full = slice(0, n)
    out.append(density(r[0], full))                       # top band
    out.append(density(r[4], full))                       # bottom band
    out.append(density(slice(edges[1], edges[4]), r[0]))  # left band
    out.append(density(slice(edges[1], edges[4]), r[4]))  # right band
    return np.array(out, dtype=np.float32)


def radon_features(wafer_map, points=20):
    """Mean and spread of the Radon transform at each angle, resampled to 20 points each."""
    defect = (wafer_map == 2).astype(float)
    if defect.sum() == 0:
        return np.zeros(2 * points, dtype=np.float32)
    sinogram = radon(defect, theta=ANGLES, circle=False)
    mean = sinogram.mean(axis=0)
    std = sinogram.std(axis=0)
    x_new = np.linspace(0, len(ANGLES) - 1, points)
    x_old = np.arange(len(ANGLES))
    return np.concatenate([np.interp(x_new, x_old, mean),
                           np.interp(x_new, x_old, std)]).astype(np.float32)


def geometry_features(wafer_map):
    """Area, perimeter, axis lengths, eccentricity and distance from centre
    of the largest connected group of defective dies (all relative to the wafer)."""
    defect = wafer_map == 2
    if not defect.any():
        return np.zeros(6, dtype=np.float32)
    regions = regionprops(label(defect, connectivity=2))
    big = max(regions, key=lambda r: r.area)
    n = wafer_map.shape[0]
    wafer_area = max((wafer_map > 0).sum(), 1)
    cy, cx = big.centroid
    centre_dist = np.hypot(cy - n / 2, cx - n / 2) / (n / 2)
    return np.array([big.area / wafer_area, big.perimeter / n,
                     big.axis_major_length / n, big.axis_minor_length / n,
                     big.eccentricity, centre_dist], dtype=np.float32)


def extract_features(wafer_map):
    return np.concatenate([density_features(wafer_map),
                           radon_features(wafer_map),
                           geometry_features(wafer_map)])
