"""A metric size prior for point-cloud classifiers.

Unit-sphere normalisation, standard for ModelNet-style classifiers, throws away the object's size, which a depth
camera measures directly. `SizePrior` fits one diagonal Gaussian per class over log(height, longer side, shorter
side) on a few labelled objects from the target camera and combines it with any classifier's probabilities:

    prior = SizePrior().fit(extents_m, labels, n_classes)      # extents: (n, 3) = (side a, side b, height), m
    pred = prior.predict(probs, extents_m)                       # argmax log p(class | shape) + log p(size | class)

`visible_extent(points_m)` measures the extent of a segmented, gravity-aligned (z-up) cloud.
"""
import numpy as np


def visible_extent(points_m, lo=2, hi=98):
    """2-98 % extent along x, y, z of a z-up cloud in metres (robust to a few stray points)."""
    p = np.asarray(points_m, float)
    return np.percentile(p, hi, axis=0) - np.percentile(p, lo, axis=0)


def _features(extents):
    e = np.asarray(extents, float).reshape(-1, 3)
    hz = np.sort(e[:, :2], 1)[:, ::-1]
    return np.log(np.c_[e[:, 2], hz] + 1e-3)


class SizePrior:
    def __init__(self, min_sd=0.05):
        self.min_sd = min_sd

    def fit(self, extents, labels, n_classes=None):
        f, y = _features(extents), np.asarray(labels)
        n_classes = int(y.max()) + 1 if n_classes is None else n_classes
        self.mu = np.zeros((n_classes, 3)); self.sd = np.ones((n_classes, 3))
        for c in range(n_classes):
            g = f[y == c]
            if len(g):
                self.mu[c], self.sd[c] = g.mean(0), g.std(0) + self.min_sd
        return self

    def log_likelihood(self, extents):
        f = _features(extents)[:, None, :]
        return (-0.5 * ((f - self.mu) / self.sd) ** 2).sum(-1) - np.log(self.sd).sum(-1)

    def predict(self, probs, extents):
        return np.argmax(np.log(np.asarray(probs) + 1e-9) + self.log_likelihood(extents), 1)
