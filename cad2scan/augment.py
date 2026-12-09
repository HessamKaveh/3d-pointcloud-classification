"""Training-time augmentation: replace CAD clouds with random simulated depth scans."""
import numpy as np

from .camera import normalise, random_scan

_AXES = {"x": 0, "y": 1, "z": 2}


class ScanAugment:
    """Callable for a dataset's __getitem__:

        aug = ScanAugment(p=0.8, up="y")            # ModelNet40 HDF5 clouds are y-up
        x = aug(points, normals, rng)               # (n_out, 3) float32, unit sphere

    With probability `p` the full CAD cloud becomes a random single-view scan (random elevation, and each of
    depth noise / flying pixels / holes switched on with probability 0.5 at a random strength); otherwise a
    random subset of the CAD cloud is returned. `up` names the vertical axis of your data.
    """

    def __init__(self, p=0.8, up="y", factors=("noise", "flying", "holes"), n_out=1024):
        self.p, self.factors, self.n_out = p, tuple(factors), n_out
        u = _AXES[up]
        # permutation that moves `up` to y (index 1) and back
        order = [0, 1, 2]
        order[1], order[u] = order[u], order[1]
        self.to_y, self.back = np.array(order), np.argsort(order)

    def __call__(self, points, normals, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        p, n = np.asarray(points)[:, self.to_y], np.asarray(normals)[:, self.to_y]
        if rng.random() < self.p:
            x = random_scan(p, n, rng, factors=self.factors, p_view=1.0, n_out=self.n_out)
        else:
            x = normalise(p[rng.choice(len(p), self.n_out, replace=len(p) < self.n_out)]).astype(np.float32)
        return x[:, self.back]
