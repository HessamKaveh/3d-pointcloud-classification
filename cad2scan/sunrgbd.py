"""Real single-view object scans from SUN RGB-D (Song, Lichtenberg & Xiao, CVPR 2015).

SUN RGB-D has 10,335 RGB-D frames from four real sensors (Kinect v1, Kinect v2, RealSense, Xtion) with
gravity-aligned 3D boxes around objects. For every box of a requested class this module cuts out the depth
points inside the box, which gives a real counterpart of `cad2scan.scan`: one side of the object, real sensor
noise, real flying pixels, real occlusion and whatever floor or wall falls inside the box.

    from cad2scan.sunrgbd import extract
    extract("~/datasets/sunrgbd", "objects.npz", ["chair", "table", "sofa", "bed"])

Needs SUNRGBD.zip (unzipped) and SUNRGBDtoolbox/Metadata/SUNRGBDMeta.mat from https://rgbd.cs.princeton.edu.
Also stored: `size_m` (annotated box: heading-axis length, side length, height) and `extent_m` (2-98 % extent of
the visible points along the same axes, i.e. what the camera itself measured). Output points are in the object's box frame, **y-up** like ModelNet40, centred and scaled to the unit sphere,
re-sampled to `n_out` points. Yaw is the annotated box heading; its convention relative to a CAD dataset's
canonical front is not defined, so test all 4 / 8 offsets on a calibration split (see src/real_study.py).
"""
import os
from multiprocessing import Pool

import numpy as np

from .camera import normalise


def depth_to_points(depth_png, K, Rtilt):
    """Official SUN RGB-D conversion (read3dPoints.m): rotate the 16 bits right by 3, mm -> m, cap at 8 m,
    back-project with 1-based pixel coordinates, then tilt-correct. Returns (n, 3) z-up points (m)."""
    import cv2
    d = cv2.imread(depth_png, cv2.IMREAD_UNCHANGED).astype(np.uint16)
    d = ((d >> 3) | (d << 13)).astype(np.float32) / 1000.0
    d[d > 8] = 8
    h, w = d.shape
    u, v = np.meshgrid(np.arange(1, w + 1), np.arange(1, h + 1))
    ok = d > 0
    z = d[ok]
    x = (u[ok] - K[0, 2]) * z / K[0, 0]
    y = (v[ok] - K[1, 2]) * z / K[1, 1]
    p = np.stack([x, z, -y], 1)
    return p @ np.asarray(Rtilt).T


def box_points(p, box):
    """Points inside a SUN RGB-D 3D box (dict: basis, coeffs, centroid, orientation), in box coordinates:
    (heading, left, up) with z-up."""
    basis = np.atleast_2d(box["basis"])
    c = np.asarray(box["centroid"], float)
    coeffs = np.abs(np.asarray(box["coeffs"], float))
    loc = (p - c) @ basis.T
    inside = np.all(np.abs(loc) <= coeffs, axis=1)
    q = p[inside] - c
    o = np.asarray(box["orientation"], float).copy(); o[2] = 0
    o /= np.linalg.norm(o) + 1e-12
    left = np.cross([0, 0, 1.0], o)
    return np.stack([q @ o, q @ left, q[:, 2]], 1)


def to_y_up(q):
    """z-up (a, b, up) -> y-up right-handed (a, up, -b): a proper rotation, not a mirror."""
    return np.stack([q[:, 0], q[:, 2], -q[:, 1]], 1)


def _frame(args):
    i, entry, root, classes, n_out, min_points, seed = args
    keep = [b for b in entry["boxes"] if b["classname"] in classes]
    if not keep:
        return []
    path = os.path.join(root, entry["depthpath"].split("/data/", 1)[-1])
    if not os.path.exists(path):
        return []
    p = depth_to_points(path, entry["K"], entry["Rtilt"])
    out = []
    rng = np.random.default_rng(seed + i)
    for b in keep:
        q = box_points(p, b)
        n_raw = len(q)
        if n_raw < min_points:
            continue
        extent = np.percentile(q, 98, axis=0) - np.percentile(q, 2, axis=0)   # what the camera measured (m)
        q = to_y_up(q)
        q = q[rng.choice(len(q), n_out, replace=len(q) < n_out)]
        out.append(dict(points=normalise(q).astype(np.float16), label=classes.index(b["classname"]), scene=i,
                        sensor=entry["sensor"], n_raw=n_raw, range_m=float(np.linalg.norm(b["centroid"][:2])),
                        size_m=2 * np.abs(np.asarray(b["coeffs"], float)), extent_m=extent))
    return out


def extract(root, out_path, classes, n_out=1024, min_points=200, workers=12, seed=0):
    """Cut every box of `classes` out of SUN RGB-D and save points / labels / metadata to `out_path` (.npz)."""
    import scipy.io as sio
    root = os.path.expanduser(root)
    meta = sio.loadmat(os.path.join(root, "SUNRGBDtoolbox", "Metadata", "SUNRGBDMeta.mat"), squeeze_me=True,
                       struct_as_record=False)["SUNRGBDMeta"]
    jobs = []
    for i, m in enumerate(meta):
        g = np.atleast_1d(m.groundtruth3DBB)
        boxes = [dict(classname=b.classname, basis=np.asarray(b.basis, float), coeffs=np.asarray(b.coeffs, float),
                      centroid=np.asarray(b.centroid, float), orientation=np.asarray(b.orientation, float))
                 for b in g if hasattr(b, "classname") and b.classname in classes]
        if not boxes:
            continue
        entry = dict(boxes=boxes, depthpath=m.depthpath, K=np.asarray(m.K, float), Rtilt=np.asarray(m.Rtilt, float),
                     sensor=m.sensorType)
        jobs.append((i, entry, root, list(classes), n_out, min_points, seed))
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_frame, jobs, chunksize=16):
            rows.extend(r)
    rows.sort(key=lambda r: (r["scene"], r["label"]))
    np.savez_compressed(out_path, points=np.stack([r["points"] for r in rows]),
                        labels=np.array([r["label"] for r in rows]), scene=np.array([r["scene"] for r in rows]),
                        sensor=np.array([r["sensor"] for r in rows]), range_m=np.array([r["range_m"] for r in rows]),
                        size_m=np.stack([r["size_m"] for r in rows]), extent_m=np.stack([r["extent_m"] for r in rows]),
                        n_raw=np.array([r["n_raw"] for r in rows]),
                        classes=np.array(classes))
    print(f"{len(rows)} objects from {len({r['scene'] for r in rows})} frames -> {out_path}")
    return out_path
