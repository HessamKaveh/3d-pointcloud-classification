"""Part 2: does the simulator predict a *real* depth camera? SUN RGB-D object scans vs simulated scans.

SUN RGB-D (Song et al., CVPR 2015) has 10,335 real single-view RGB-D frames (Kinect v1/v2, RealSense, Xtion)
with 3D boxes around objects. Its main classes are exactly ModelNet10 (+ bookshelf), all of which are ModelNet40
classes, so the ModelNet40 models from part 1 are tested on real scans *without retraining*: logits are
restricted to the shared classes, both on real scans and on the same classes of the simulated ModelNet40 test.

    python src/real_study.py sim        # ModelNet40 test objects of the shared classes, all 21 conditions
    python src/real_study.py extract    # SUN RGB-D -> cache/sunrgbd_objects.npz (cad2scan.sunrgbd)
    python src/real_study.py real       # every checkpoint on the real scans (box-aligned yaws + 8 unknown yaws)
    python src/real_study.py analyze    # results/real/real.json + figures
"""
import glob
import json
import os
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import data
import scan
from model import build
from outlier_filter import sor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE, OUT = os.path.join(ROOT, "cache"), os.path.join(ROOT, "results", "real")
SUN_ROOT = os.environ.get("SUNRGBD_ROOT", os.path.expanduser("~/datasets/sunrgbd"))
CLASSES = ["bathtub", "bed", "bookshelf", "chair", "desk", "dresser", "monitor", "night_stand", "sofa", "table",
           "toilet"]
VIEWS = 4
YAWS = 4                         # box conventions differ by multiples of 90 deg; unknown yaw = average over the 4
CAP = 3000                       # at most this many objects per class (only chair and table are capped)
MODELS = {"pointnet_cad": "PointNet", "dgcnn_cad": "DGCNN", "pointnet_scan": "PointNet + sim-scan",
          "dgcnn_scan": "DGCNN + sim-scan"}
COLORS = {"pointnet_cad": "#8da0cb", "dgcnn_cad": "#1f4e9c", "pointnet_scan": "#fc8d62", "dgcnn_scan": "#c0392b"}
BOOT = 1000


def class_idx():
    names = data.class_names()
    return np.array([names.index(c) for c in CLASSES])


def checkpoints():
    return sorted(glob.glob(os.path.join(CACHE, "*_s[0-9].pt")))


@torch.no_grad()
def logits(model, X, dev, bs=64):
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(torch.from_numpy(np.asarray(X[i:i + bs], np.float32)).to(dev)).float().cpu())
    return torch.cat(out).numpy()


def load_model(ck, dev):
    tag = os.path.basename(ck)[:-3]
    m = build(tag.split("_")[0]).to(dev)
    m.load_state_dict(torch.load(ck, map_location=dev)); m.eval()
    return tag, m


# ------------------------------------------------------------------------------------------------ simulated
def run_sim():
    P, N, L = data.load("test")
    ci = class_idx()
    keep = np.isin(L, ci)
    P, N, L = P[keep], N[keep], L[keep]
    os.makedirs(os.path.join(CACHE, "real"), exist_ok=True)
    path = os.path.join(CACHE, "real", "sim_inputs.npz")
    if not os.path.exists(path):
        X = {}
        for c in scan.ALL_CONDITIONS:
            Xc = np.zeros((len(L) * VIEWS, 1024, 3), np.float16); k = 0
            for x, _, _ in DataLoader(data.Test(P, N, L, c, VIEWS), batch_size=256, num_workers=16):
                Xc[k:k + len(x)] = x.numpy(); k += len(x)
            X[c] = Xc
            print("sim inputs", c, flush=True)
        np.savez(path, labels=L, **X)
    X = np.load(path)
    dev = torch.device("cuda")
    for ck in checkpoints():
        tag, m = load_model(ck, dev)
        out = os.path.join(CACHE, "real", f"sim_logits_{tag}.npz")
        if not os.path.exists(out):
            np.savez_compressed(out, **{c: logits(m, X[c], dev) for c in scan.ALL_CONDITIONS})
            print("sim logits", tag, flush=True)


# ------------------------------------------------------------------------------------------------ real
def rot_y(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)


def subset():
    """Seeded cap of CAP objects per class (SUN RGB-D is 59 % chairs); class-balanced metrics are unaffected."""
    y = np.load(os.path.join(CACHE, "sunrgbd_objects.npz"))["labels"]
    rng = np.random.default_rng(0)
    keep = np.concatenate([rng.permutation(np.nonzero(y == c)[0])[:CAP] for c in np.unique(y)])
    return np.sort(keep)


def run_real():
    from cad2scan.sunrgbd import extract
    path = os.path.join(CACHE, "sunrgbd_objects.npz")
    if not os.path.exists(path):
        extract(SUN_ROOT, path, CLASSES)
    X = np.load(path)["points"][subset()].astype(np.float32)   # (n, 1024, 3), y-up, box frame, unit sphere
    Xf = np.stack([sor(x, rng=np.random.default_rng(zlib.crc32(str(i).encode())))[0] for i, x in enumerate(X)])
    dev = torch.device("cuda")
    for ck in checkpoints():
        tag, m = load_model(ck, dev)
        out = os.path.join(CACHE, "real", f"real_logits_{tag}.npz")
        if os.path.exists(out):
            continue
        res = {}
        for name, src in (("raw", X), ("sor", Xf)):
            res[name] = np.stack([logits(m, src @ rot_y(360 * k / YAWS).T, dev) for k in range(YAWS)], 1)
        np.savez_compressed(out, **res)                  # (n, YAWS, 40) per input variant
        print("real logits", tag, flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def restrict(z):
    return softmax(z[..., class_idx()])


def boot(v, rng, y=None):
    """Mean of per-object correctness v with a 2.5-97.5 % bootstrap interval over objects. With labels y, the
    statistic is class-balanced accuracy (mean of per-class accuracies), the main metric on SUN RGB-D, where
    59 % of the objects are chairs."""
    def stat(idx):
        if y is None:
            return v[idx].mean()
        yy, vv = y[idx], v[idx]
        return np.mean([vv[yy == c].mean() for c in np.unique(y) if (yy == c).any()])
    b = [stat(rng.integers(0, len(v), len(v))) for _ in range(BOOT)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def summ(v, rng, y=None):
    point = v.mean() if y is None else np.mean([v[y == c].mean() for c in np.unique(y)])
    return [float(point)] + boot(v, rng, y)


def lac(p_cal, y_cal, p_test, y_test, alpha=0.1):
    s = 1 - p_cal[np.arange(len(y_cal)), y_cal]
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    q = np.sort(s)[min(k, n) - 1]
    sets = p_test >= 1 - q
    return float(sets[np.arange(len(y_test)), y_test].mean()), float(sets.sum(1).mean())


def size_features(size_m):
    """log of (height, longer horizontal side, shorter horizontal side) of the object's box, in metres."""
    hz = np.sort(size_m[:, :2], 1)[:, ::-1]
    return np.log(np.c_[size_m[:, 2], hz] + 1e-3)


def size_loglik(f_cal, y_cal, f, n_classes):
    """Per-class diagonal Gaussian over log-size, fitted on the calibration scenes -> (n, C) log-likelihoods."""
    ll = np.zeros((len(f), n_classes))
    for c in range(n_classes):
        g = f_cal[y_cal == c]
        mu, sd = g.mean(0), g.std(0) + 0.05
        ll[:, c] = -0.5 * (((f - mu) / sd) ** 2).sum(1) - np.log(sd).sum()
    return ll


def analyze():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    z = np.load(os.path.join(CACHE, "sunrgbd_objects.npz"))
    sel = subset()
    y_real, scene = z["labels"][sel], z["scene"][sel]
    fsizes = {"measured": size_features(z["extent_m"][sel].astype(float)),        # from the visible points
              "annotated_box": size_features(z["size_m"][sel].astype(float))}  # oracle box (upper bound)
    sim_lab = np.load(os.path.join(CACHE, "real", "sim_inputs.npz"))["labels"]
    y_sim = np.array([list(class_idx()).index(v) for v in sim_lab])
    # calibration split by scene (20 %) to choose the yaw-convention offset and to calibrate conformal sets
    scenes = np.unique(scene)
    cal_scenes = np.random.default_rng(1).permutation(scenes)[: len(scenes) // 5]
    cal = np.isin(scene, cal_scenes); test = ~cal

    R = {"classes": CLASSES, "n_real_extracted": int(len(z["labels"])),
         "n_real_extracted_per_class": {c: int((z["labels"] == i).sum()) for i, c in enumerate(CLASSES)},
         "n_real": int(len(y_real)), "cap_per_class": CAP, "n_real_test": int(test.sum()),
         "n_real_per_class": {c: int((y_real == i).sum()) for i, c in enumerate(CLASSES)},
         "n_sim_objects": int(len(y_sim)), "models": {}}
    for m in MODELS:
        fs_r = sorted(glob.glob(os.path.join(CACHE, "real", f"real_logits_{m}_s*.npz")))
        fs_s = sorted(glob.glob(os.path.join(CACHE, "real", f"sim_logits_{m}_s*.npz")))
        if not fs_r:
            continue
        real = [np.load(f) for f in fs_r]
        sim = [np.load(f) for f in fs_s]
        e = {"seeds": len(fs_r), "sim": {}, "real": {}}
        # simulated accuracy (shared classes), averaged over seeds and views
        for c in scan.ALL_CONDITIONS:
            acc = np.mean([(restrict(s_[c]).reshape(-1, VIEWS, len(CLASSES)).argmax(2) == y_sim[:, None]).mean(1)
                           for s_ in sim], 0)
            e["sim"][c] = summ(acc, rng, y_sim)
        for var in ("raw", "sor"):
            P = np.mean([restrict(r[var]) for r in real], 0)          # (n, YAWS, C), seed-averaged
            # box-aligned: one global yaw offset (annotation convention), chosen on the calibration scenes
            acc_k = [np.mean([(P[cal, k].argmax(1) == y_real[cal])[y_real[cal] == c].mean()
                              for c in np.unique(y_real[cal])]) for k in range(YAWS)]
            k_best = int(np.argmax(acc_k))
            a_box = (P[test, k_best].argmax(1) == y_real[test]).astype(float)
            a_unk = (P[test].mean(1).argmax(1) == y_real[test]).astype(float)
            a_rand = (P[test].argmax(2) == y_real[test, None]).mean(1)    # one random yaw = mean over yaws
            yt = y_real[test]
            e["real"][var] = {"box_aligned": summ(a_box, rng, yt), "yaw_offset_deg": 360 * k_best / YAWS,
                              "unknown_yaw_tta4": summ(a_unk, rng, yt), "random_yaw": summ(a_rand, rng, yt),
                              "box_aligned_plain_accuracy": float(a_box.mean()),
                              "majority_class_plain_accuracy": float((yt == np.bincount(y_real[cal]).argmax()).mean()),
                              "per_class_box_aligned": {c: float(a_box[y_real[test] == i].mean())
                                                        for i, c in enumerate(CLASSES) if (y_real[test] == i).any()}}
            # metric size prior: a depth camera measures size, unit-sphere normalisation throws it away
            for src_name, fsize in fsizes.items():
                ll = size_loglik(fsize[cal], y_real[cal], fsize[test], len(CLASSES))
                post = lambda pr: np.argmax(np.log(pr + 1e-9) + ll, 1)  # noqa: E731
                a_box_s = (post(P[test, k_best]) == yt).astype(float)
                a_unk_s = (post(P[test].mean(1)) == yt).astype(float)
                a_size = (ll.argmax(1) == yt).astype(float)
                e["real"][var][f"size_{src_name}"] = {
                    "box_aligned_plus_size": summ(a_box_s, rng, yt), "unknown_yaw_tta4_plus_size": summ(a_unk_s, rng, yt),
                    "size_only": summ(a_size, rng, yt),
                    "per_class_unknown_yaw_plus_size": {c: float(a_unk_s[yt == i].mean())
                                                        for i, c in enumerate(CLASSES) if (yt == i).any()}}
            if var == "raw":
                # conformal sets: calibrated on simulated realistic scans vs on real calibration scenes
                ps = np.mean([restrict(s_["realistic"]) for s_ in sim], 0)
                pc = np.mean([restrict(s_["cad"]) for s_ in sim], 0)
                yv = np.repeat(y_sim, VIEWS)
                pt, yt = P[test, k_best], y_real[test]
                e["conformal_90"] = {
                    "cal_cad_sim": lac(pc, yv, pt, yt), "cal_realistic_sim": lac(ps, yv, pt, yt),
                    "cal_real": lac(P[cal, k_best], y_real[cal], pt, yt)}
                e["confusion_box_aligned"] = np.bincount(yt * len(CLASSES) + pt.argmax(1),
                                                         minlength=len(CLASSES) ** 2).reshape(len(CLASSES), -1).tolist()
        R["models"][m] = e
    # which simulated condition predicts the real ranking? (rank correlation across models)
    ms = [m for m in MODELS if m in R["models"]]
    real_acc = np.array([R["models"][m]["real"]["raw"]["box_aligned"][0] for m in ms])
    R["sim_vs_real"] = {}
    for c in scan.ALL_CONDITIONS:
        s = np.array([R["models"][m]["sim"][c][0] for m in ms])
        R["sim_vs_real"][c] = {"abs_gap_pts": float(np.mean(np.abs(100 * (s - real_acc)))),
                               "spearman": float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(real_acc)))[0, 1])}
    with open(os.path.join(OUT, "real.json"), "w") as f:
        json.dump(R, f, indent=1)
    figures(R)
    report(R)


def figures(R):
    ms = [m for m in MODELS if m in R["models"]]
    conds = [("cad", "CAD\n(benchmark)"), ("view", "sim: single\nview"), ("realistic", "sim:\nrealistic")]
    real = [(lambda r: r["box_aligned"], "REAL:\nbox-aligned"), (lambda r: r["unknown_yaw_tta4"], "REAL:\nunknown yaw"),
            (lambda r: r["size_measured"]["unknown_yaw_tta4_plus_size"], "REAL: + size\nmeasured\nby camera")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.8 / len(ms)
    labels = [l for _, l in conds] + [l for _, l in real]
    for i, m in enumerate(ms):
        e = R["models"][m]
        vals = [e["sim"][c] for c, _ in conds] + [g(e["real"]["raw"]) for g, _ in real]
        y = np.array([v[0] for v in vals]) * 100
        err = np.array([[v[0] - v[1], v[2] - v[0]] for v in vals]).T * 100
        ax.bar(np.arange(len(vals)) + (i - (len(ms) - 1) / 2) * w, y, w, yerr=err, capsize=2, color=COLORS[m],
               label=MODELS[m])
    size_only = R["models"][ms[0]]["real"]["raw"]["size_measured"]["size_only"][0] * 100
    ax.hlines(size_only, len(conds) - 0.45, len(labels) - 0.55, colors="k", linestyles="--", lw=1)
    ax.text(len(conds) - 0.4, size_only + 1.2, f"measured size alone, no shape: {size_only:.0f} %", fontsize=8)
    ax.axvline(len(conds) - 0.5, color="k", lw=0.8)
    ax.axhline(100 / len(CLASSES), color="gray", ls=":", lw=1)
    ax.text(len(labels) - 0.5, 100 / len(CLASSES) + 1, "chance", fontsize=8, color="gray", ha="right")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(f"class-balanced accuracy, {len(CLASSES)} classes (%)"); ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Same models, same 11 classes: simulated scans of ModelNet40 (left) vs real SUN RGB-D scans (right)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sim_vs_real.png"), dpi=130); plt.close(fig)


def report(R):
    print("real objects", R["n_real"], R["n_real_per_class"])
    for m, e in R["models"].items():
        f = lambda v: f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"  # noqa: E731
        print(f"\n{MODELS[m]} (seeds {e['seeds']})")
        print("  sim  cad", f(e["sim"]["cad"]), "view", f(e["sim"]["view"]), "realistic", f(e["sim"]["realistic"]),
              "plane_s2", f(e["sim"]["plane_s2"]))
        for var in ("raw", "sor"):
            r = e["real"][var]
            print(f"  real {var}: box {f(r['box_aligned'])} (offset {r['yaw_offset_deg']:.0f}) unknown-yaw "
                  f"{f(r['unknown_yaw_tta4'])} random-yaw {f(r['random_yaw'])} | plain acc {r['box_aligned_plain_accuracy']:.3f} "
                  f"majority {r['majority_class_plain_accuracy']:.3f}")
            for sn in ("measured", "annotated_box"):
                q = r[f"size_{sn}"]
                print(f"     + {sn} size: box {f(q['box_aligned_plus_size'])} unknown-yaw {f(q['unknown_yaw_tta4_plus_size'])}"
                      f" | size alone {f(q['size_only'])}")
        print("  conformal 90 % (coverage, size):", {k: (round(a, 3), round(b, 2)) for k, (a, b) in e["conformal_90"].items()})
        print("  per class:", {k: round(v, 2) for k, v in e["real"]["raw"]["per_class_box_aligned"].items()})
    print("\nsim condition -> real: ", sorted(((round(v["abs_gap_pts"], 1), round(v["spearman"], 2), c)
                                            for c, v in R["sim_vs_real"].items()))[:8])


if __name__ == "__main__":
    {"sim": run_sim, "real": run_real, "analyze": analyze}[sys.argv[1]]()
