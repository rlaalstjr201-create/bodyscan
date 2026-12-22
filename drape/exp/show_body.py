"""The body as it is shown: the garment was computed on <run>_down; here its fingers hang half bent and it wears plain dark
trousers, as a shop's model does. Neither touches a tee, and neither goes into the cloth's computation.
  python show_body.py <run> <out run> [the roll given to pose_set.py]      e.g. runs/model182b runs/model182b_show"""
import json
import os
import subprocess
import sys

import anny
import numpy as np
import roma
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS, ROLLED = sys.argv[1:3], (sys.argv[3] if len(sys.argv) > 3 else "0")
sys.argv = ["", ARGS[0], "", "1", ROLLED]
src = open(os.path.join(HERE, "pose_set.py"), encoding="utf-8").read().split("\nfor t, tail in")[0]
exec(src)      # its pose, with the same model and turns
run, out = ARGS


def posed(extra):
    M = torch.eye(4).repeat(1, len(B), 1, 1)
    turns = {b: (0, a, 0) for b, a in SHARE.items()} | {"lowerarm01": ELBOW, "clavicle": (0, SHARE["clavicle"], ROLL)} | extra
    for b, v in turns.items():
        for s, g in (("L", 1), ("R", -1)):
            r = np.radians([v[0], g * v[1], g * v[2]])
            M[0, B.index(f"{b}.{s}"), :3, :3] = roma.rotvec_to_rotmat(torch.tensor(r[None], dtype=torch.float32))[0]
    with torch.no_grad():
        o = m(pose_parameters=M, phenotype_kwargs=ph, local_changes_kwargs=torch.zeros(1, len(m.local_change_labels)))
    return o["vertices"][0].numpy().astype(float), o["bone_poses"][0].numpy()[:, :3, 3].astype(float)


ELBOW = elbow(1.0)
at = lambda X, b: X[B.index(b + ".L")]
bend = {}
for f, turn, to in [(k, (18, 28, 18), "wrist") for k in "2345"] + [("1", (12, 10, 10), "finger2-1")]:
    best = None
    for ax in range(3):
        for sg in (1, -1):
            v = {f"finger{f}-{j + 1}": tuple(sg * a * (np.arange(3) == ax)) for j, a in enumerate(turn)}
            X = posed(v)[1]
            d_ = np.linalg.norm(at(X, f"finger{f}-3") - at(X, to))
            if best is None or d_ < best[0]:
                best = (d_, v)
    bend |= best[1]
V = posed(bend)[0]
V -= np.r_[V[lab == 0, :2].mean(0), V[:, 2].min()]
old = np.load(run + "_down/fitted.npz")["V"]
far = np.linalg.norm(V - old, axis=1)
print("moved points:", int((far > 1e-3).sum()), "highest at", V[far > 1e-3, 2].max().round(2), "m")
os.makedirs(out, exist_ok=True)
np.savez(out + "/fitted.npz", V=V, F=F, lab=lab)
subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "smooth_body.py"), out], check=True)
S = dict(np.load(out + "_s/fitted.npz"))
P = S["V"]
H = P[:, 2].max()
legs = P[~np.isin(S["lab"], [2, 3]) & (P[:, 2] < 0.62 * H)]
h = 0.007
lo, hi = np.r_[legs[:, :2].min(0) - 0.12, 0.0], np.r_[legs[:, :2].max(0) + 0.12, 0.62 * H]
n = np.ceil((hi - lo) / h).astype(int)
g = np.stack(np.meshgrid(*[lo[i] + h * np.arange(n[i]) for i in range(3)], indexing="ij"), -1)
solid = []
import trimesh
tm = trimesh.Trimesh(P, S["F"], process=False)
near, k = cKDTree(P).query(g.reshape(-1, 3))
inside = ((g.reshape(-1, 3) - P[k]) * np.array(tm.vertex_normals)[k]).sum(1) < 0
arm = np.isin(S["lab"][k], [2, 3])
d_ = np.where(inside, -near, near)
d_[arm] = np.maximum(near[arm], 0.03)
z = g[..., 2]
# wide legs; under the tee, whose hem hangs a little above the crotch, the trousers stay inside the skin, or they came through it
HEM = 0.46 * H      # 2 cm under the lowest hem: at 0.475 the loose legs began above it and came 2 mm through the tee at the hips (code review, 2026-12-22)
loose = np.interp(z, [0.03, 0.30, 0.42 * H, HEM, HEM + 0.025, H], [0.032, 0.026, 0.014, 0.005, -0.006, -0.006])
field = gaussian_filter(d_.reshape(z.shape) - loose, (1.2, 1.2, 1.2))
field[z < 0.035] = 1
field[z > 0.60 * H] = 1
Vp, Fp, _, _ = marching_cubes(field, 0, spacing=(h, h, h))
Vp += lo
if trimesh.Trimesh(Vp, Fp, process=False).volume < 0:      # faces outwards
    Fp = Fp[:, ::-1]
# above the hem the grid (7 mm) is coarser than the room under the tee (1 mm): there the trousers are the skin itself, 0.3 mm out
keep = ~np.isin(S["lab"], [2, 3]) & (P[:, 2] > HEM - 0.02) & (P[:, 2] < 0.56 * H)
Fs = S["F"][keep[S["F"]].all(1)]
Vp, Fp = np.r_[Vp, P + 0.0003 * np.array(tm.vertex_normals)], np.r_[Fp, Fs + len(Vp)]
S["show_V"], S["show_F"] = Vp, Fp
np.savez_compressed(out + "_s/fitted.npz", **S)
print("trousers", len(Vp), "points, volume", round(trimesh.Trimesh(Vp, S["show_F"], process=False).volume, 3), "(above 0: faces outwards)")
