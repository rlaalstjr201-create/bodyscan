"""Pictures of the dressing snapshots (sim_blender.py SNAP=..): one arm from above and from the front, cloth over body.
Usage: python drape/snap_view.py <out_dir> <body run> <name>      -> <out_dir>/snaps.png
Sleeve front panel red, back panel blue, torso grey, body black. Only frames before the arms move show the right body."""
import sys, os, glob, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
out, run, name = sys.argv[1:4]
BV = np.load(os.path.join(run, "fitted.npz"))["V"]; G = np.load(os.path.join(out, "box_mesh.npz") if os.path.exists(os.path.join(out, "box_mesh.npz")) else os.path.join(HERE, name + "_box_mesh.npz"))
names = list(json.load(open(os.path.join(HERE, name + ".json")))["panels"]); pid = G["pid"]
fs = sorted(glob.glob(os.path.join(out, "snap_*.npy"))); B = BV[BV[:, 0] > 0.1]
fig, ax = plt.subplots(2, len(fs), figsize=(6 * len(fs), 11), squeeze=False)
for c, f in enumerate(fs):
    P = np.load(f)
    for r, (i, j) in enumerate(((0, 1), (0, 2))):
        a = ax[r, c]; a.scatter(B[:, i], B[:, j], s=1, c="k")
        for k, n in enumerate(names):
            m = (pid == k) & (P[:, 0] > 0.1)
            a.scatter(P[m, i], P[m, j], s=2, c=("r" if n.endswith("_f") else "b") if "sleeve" in n else "0.75", alpha=0.6)
        a.set_aspect("equal"); a.set_title(os.path.basename(f) + (" top (x, y)" if r == 0 else " front (x, z)"))
        if r == 0: a.set_ylim(-0.45, 0.25)
        else: a.set_ylim(0.95, 1.5)
        a.set_xlim(0.1, 0.9)
plt.tight_layout(); plt.savefig(os.path.join(out, "snaps.png"), dpi=60); print("wrote", os.path.join(out, "snaps.png"))
