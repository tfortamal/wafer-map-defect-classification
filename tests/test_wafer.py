import numpy as np
import torch

from wafer.cnn import WaferCNN, augment, class_weights, to_tensor
from wafer.data import resize_map, split_by_lot
from wafer.features import density_features, extract_features, geometry_features
from wafer.gradcam import gradcam


def blank(n=60):
    """A round wafer of good dies."""
    yy, xx = np.mgrid[:n, :n]
    return ((yy - n / 2) ** 2 + (xx - n / 2) ** 2 < (n / 2 - 1) ** 2).astype(np.uint8)


def test_resize_keeps_a_one_die_scratch_when_shrinking():
    m = blank(150)
    m[75, 30:120] = 2                  # a thin horizontal scratch
    small = resize_map(m, 48)
    assert small.shape == (48, 48)
    assert (small == 2).sum() >= 20     # the scratch survives the 3x shrink


def test_resize_values_stay_0_1_2():
    small = resize_map(blank(33), 48)
    assert set(np.unique(small)) <= {0, 1, 2}


def test_split_never_puts_one_lot_in_two_sets():
    rng = np.random.default_rng(0)
    lots = np.repeat([f"lot{i}" for i in range(300)], 10)
    y = rng.integers(0, 3, len(lots))
    split = split_by_lot(y, lots)
    for lot in np.unique(lots):
        assert len(set(split[lots == lot])) == 1
    assert abs(np.mean(split == "test") - 0.2) < 0.05


def test_density_finds_a_center_defect():
    m = blank(48)
    m[20:28, 20:28] = 2
    dens = density_features(m)
    assert dens[4] > 0.5               # the middle of the 9 inner cells
    assert dens[9:].max() == 0         # nothing in the edge bands


def test_geometry_is_zero_without_defects_and_features_have_fixed_length():
    assert not geometry_features(blank(48)).any()
    assert len(extract_features(blank(48))) == 59


def test_augment_keeps_the_number_of_defective_dies():
    m = blank(48)
    m[10, 5:30] = 2
    x = to_tensor(m[None])
    for _ in range(10):
        assert augment(x)[0, 1].sum() == x[0, 1].sum()


def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([0] * 900 + [1] * 100), n_classes=2)
    assert w[1] > w[0]


def test_cnn_and_gradcam_shapes():
    model = WaferCNN().to("cpu")
    import wafer.cnn as c
    c.DEVICE, old = "cpu", c.DEVICE
    import wafer.gradcam as g
    g.DEVICE = "cpu"
    try:
        assert model(to_tensor(np.stack([blank(48)] * 4))).shape == (4, 9)
        m = blank(48)
        m[20:28, 20:28] = 2
        cam = gradcam(model, m, 1)
        assert cam.shape == (48, 48)
    finally:
        c.DEVICE = old
        g.DEVICE = old
    torch.manual_seed(0)
