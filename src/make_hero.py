"""README figure: for four classes, the benchmark CAD input, a cad2scan simulated scan and a real SUN RGB-D scan.

    python src/make_hero.py      # -> results/figures/cad_sim_real.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data
from cad2scan import condition, normalise, scan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["chair", "table", "sofa", "bed"]


def main():
    P, N, L = data.load("test")
    names = data.class_names()
    z = np.load(os.path.join(ROOT, "cache", "sunrgbd_objects.npz"))
    real_cls = list(z["classes"])
    rng = np.random.default_rng(4)
    fig = plt.figure(figsize=(9, 2.3 * len(CLASSES)))
    for r, c in enumerate(CLASSES):
        i = np.nonzero(L == names.index(c))[0][3]
        cad = normalise(P[i][rng.choice(2048, 1024, replace=False)])
        sim = scan(P[i], N[i], np.random.default_rng(0), az=200.0, **condition("realistic"))
        cand = np.nonzero((z["labels"] == real_cls.index(c)) & (z["n_raw"] > 3000))[0]
        real = z["points"][rng.choice(cand)].astype(np.float32)
        for k, (title, q) in enumerate((("ModelNet40 CAD (benchmark)", cad), ("cad2scan: simulated scan", sim),
                                        ("SUN RGB-D: real scan", real))):
            a = fig.add_subplot(len(CLASSES), 3, 3 * r + k + 1, projection="3d")
            a.scatter(q[:, 0], q[:, 2], q[:, 1], s=1.2, c=q[:, 1], cmap="viridis")
            a.view_init(18, -60); a.set_axis_off()
            a.set_xlim(-0.8, 0.8); a.set_ylim(-0.8, 0.8); a.set_zlim(-0.8, 0.8)
            if r == 0:
                a.set_title(title, fontsize=10)
            if k == 0:
                a.text2D(-0.05, 0.5, c, transform=a.transAxes, fontsize=11, rotation=90, va="center")
    fig.tight_layout(); fig.subplots_adjust(wspace=0, hspace=0)
    out = os.path.join(ROOT, "results", "figures", "cad_sim_real.png")
    fig.savefig(out, dpi=120); print(out)


if __name__ == "__main__":
    main()
