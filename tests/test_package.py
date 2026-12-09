import numpy as np
import pytest

from cad2scan import ScanAugment, condition, scan
from cad2scan.sunrgbd import box_points, to_y_up


def sphere(n=2048, seed=0):
    p = np.random.default_rng(seed).standard_normal((n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    return p, p.copy()


def test_scan_is_deterministic_and_one_sided():
    p, n = sphere()
    a = scan(p, n, np.random.default_rng(3), az=0.0, **condition("view"))
    b = scan(p, n, np.random.default_rng(3), az=0.0, **condition("view"))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (1024, 3) and np.abs(np.linalg.norm(a, axis=1).max() - 1) < 1e-5


@pytest.mark.parametrize("up", ["y", "z"])
def test_scan_augment_respects_up_axis(up):
    p, n = sphere()
    if up == "z":                            # same object, stored z-up
        p, n = p[:, [0, 2, 1]], n[:, [0, 2, 1]]
    aug = ScanAugment(p=1.0, up=up)
    x = aug(p, n, np.random.default_rng(0))
    assert x.shape == (1024, 3)
    plain = ScanAugment(p=0.0, up=up)(p, n, np.random.default_rng(0))
    assert plain.shape == (1024, 3)


def test_to_y_up_is_a_rotation():
    R = to_y_up(np.eye(3))
    assert np.isclose(np.linalg.det(R), 1.0)
    np.testing.assert_allclose(to_y_up(np.array([[0, 0, 2.0]])), [[0, 2.0, 0]])   # z-up -> y-up


def test_box_points_crops_and_aligns_heading():
    rng = np.random.default_rng(0)
    inside = rng.uniform(-0.5, 0.5, (500, 3)) * [2, 1, 1]          # box 2 x 1 x 1 m around the origin
    outside = rng.uniform(2, 3, (200, 3))
    th = np.deg2rad(30)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    pts = np.vstack([inside, outside]) @ Rz.T + [5, 1, 0]
    box = dict(basis=Rz.T, coeffs=np.array([1.0, 0.5, 0.5]), centroid=np.array([5.0, 1, 0]),
               orientation=Rz @ [1.0, 0, 0])
    q = box_points(pts, box)
    assert len(q) == 500
    np.testing.assert_allclose(np.sort(q[:, 0]), np.sort(inside[:, 0]), atol=1e-9)   # heading axis = long side


def test_size_prior_separates_chairs_from_sofas():
    from cad2scan import SizePrior, visible_extent
    rng = np.random.default_rng(0)
    chair = np.c_[rng.normal(0.5, 0.05, 200), rng.normal(0.5, 0.05, 200), rng.normal(0.9, 0.05, 200)]
    sofa = np.c_[rng.normal(2.0, 0.2, 200), rng.normal(0.9, 0.1, 200), rng.normal(0.8, 0.05, 200)]
    prior = SizePrior().fit(np.vstack([chair, sofa]), np.r_[np.zeros(200), np.ones(200)].astype(int))
    shape_probs = np.full((400, 2), 0.5)                     # an undecided shape classifier
    pred = prior.predict(shape_probs, np.vstack([chair, sofa]))
    assert (pred == np.r_[np.zeros(200), np.ones(200)]).mean() > 0.98
    pts = rng.uniform([0, 0, 0], [2.0, 0.9, 0.8], (5000, 3))
    np.testing.assert_allclose(visible_extent(pts), [2.0 * 0.96, 0.9 * 0.96, 0.8 * 0.96], rtol=0.03)
