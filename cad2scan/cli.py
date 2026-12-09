"""Command line: `cad2scan sunrgbd` (cut real object scans out of SUN RGB-D) and `cad2scan preview`."""
import argparse

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cad2scan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sunrgbd", help="extract real single-view object scans from SUN RGB-D")
    s.add_argument("--root", required=True, help="folder with SUNRGBD/ and SUNRGBDtoolbox/")
    s.add_argument("--out", required=True, help="output .npz")
    s.add_argument("--classes", nargs="+", default=["bathtub", "bed", "bookshelf", "chair", "desk", "dresser",
                                                     "monitor", "night_stand", "sofa", "table", "toilet"])
    s.add_argument("--min-points", type=int, default=200)
    p = sub.add_parser("preview", help="render a CAD cloud (.npy / .txt, N x 3 or N x 6 with normals) as scans")
    p.add_argument("cloud")
    p.add_argument("--out", default="cad2scan_preview.png")
    p.add_argument("--up", default="y", choices=["x", "y", "z"])
    a = ap.parse_args(argv)
    if a.cmd == "sunrgbd":
        from .sunrgbd import extract
        extract(a.root, a.out, a.classes, min_points=a.min_points)
        return
    x = np.load(a.cloud) if a.cloud.endswith(".npy") else np.loadtxt(a.cloud, delimiter="," if a.cloud.endswith(".csv") else None)
    pts = x[:, :3]
    if x.shape[1] >= 6:
        nrm = x[:, 3:6]
    else:                                   # estimate normals from the 16 nearest neighbours (PCA)
        from scipy.spatial import cKDTree
        _, idx = cKDTree(pts).query(pts, 16)
        nb = pts[idx] - pts[idx].mean(1, keepdims=True)
        nrm = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))[1][:, :, 0]
    preview(pts, nrm, a.out, a.up)
    print("wrote", a.out)


def preview(points, normals, out, up="y"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .camera import condition, normalise, scan
    ax_ = {"x": 0, "y": 1, "z": 2}[up]
    order = [0, 1, 2]; order[1], order[ax_] = order[ax_], order[1]
    p, n = normalise(points[:, order]), normals[:, order]
    rng = np.random.default_rng(0)
    panels = [("CAD", normalise(p[rng.choice(len(p), min(1024, len(p)), replace=False)]))]
    for name in ("view", "noise_s2", "flying_s2", "holes_s2", "plane_s2", "realistic"):
        panels.append((name, scan(p, n, np.random.default_rng(1), az=40.0, **condition(name))))
    fig = plt.figure(figsize=(2.6 * len(panels), 2.8))
    for i, (name, q) in enumerate(panels):
        a = fig.add_subplot(1, len(panels), i + 1, projection="3d")
        a.scatter(q[:, 0], q[:, 2], q[:, 1], s=1, c=q[:, 1], cmap="viridis")
        a.set_title(name, fontsize=9); a.set_axis_off(); a.view_init(20, 40)
        lim = 0.9; a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_zlim(-lim, lim)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
