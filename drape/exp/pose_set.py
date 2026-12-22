"""The three poses a garment is put on in, for a made-up body: the arm's turn is shared by collarbone, shoulder and upper
arm, and the model's own skin is taken as it is. (pose_body.py turns one joint and blends the skin by distance: at 38 deg
the shoulder stood out like a ball, seen by the user 2026-12-22.)  Elbows bent 15 deg.
  python pose_set.py <run dir with fit_params2.json> <out run> [scale of the turn, 1 = arms hanging] [shoulders
rolled forward, deg at the collarbone]"""
import json
import os
import shutil
import sys

import anny
import numpy as np
import roma
import torch

run, out = sys.argv[1:3]
DOWN = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
ROLL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
SHARE = dict(clavicle=5, shoulder01=10, upperarm01=16, upperarm02=8)      # deg
d = np.load(f"{run}/fitted.npz")
F, lab = d["F"], d["lab"]
m = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
B = list(m.bone_labels)
P = json.load(open(f"{run}/fit_params2.json"))["phenotypes"]
ph = torch.tensor([[P.get(k, 0.0) for k in m.phenotype_labels]])


def pose(t, elbow=(0, 0, 0)):
    M = torch.eye(4).repeat(1, len(B), 1, 1)
    turns = {b: (0, t * a, 0) for b, a in SHARE.items()} | {"lowerarm01": elbow}
    turns["clavicle"] = (0, t * SHARE["clavicle"], ROLL)
    for b, v in turns.items():
        for s, g in (("L", 1), ("R", -1)):      # mirrored: x stays, y and z change sign
            r = np.radians([v[0], g * v[1], g * v[2]])
            M[0, B.index(f"{b}.{s}"), :3, :3] = roma.rotvec_to_rotmat(torch.tensor(r[None], dtype=torch.float32))[0]
    with torch.no_grad():
        o = m(pose_parameters=M, phenotype_kwargs=ph, local_changes_kwargs=torch.zeros(1, len(m.local_change_labels)))
    at = o["bone_poses"][0].numpy()[:, :3, 3].astype(float)
    bend = []
    for s in "LR":
        a, e, w = (at[B.index(f"{n}.{s}")] for n in ("upperarm01", "lowerarm01", "wrist"))
        c = (e - a) @ (w - e) / np.linalg.norm(e - a) / np.linalg.norm(w - e)
        bend.append(np.degrees(np.arccos(c)))
    return o["vertices"][0].numpy().astype(float), bend


def elbow(t, want=15):
    g = np.array([pose(t, 5 * x)[1][0] - pose(t, -5 * x)[1][0] for x in np.eye(3)])
    g /= -np.linalg.norm(g)
    turns = np.arange(0, 70, 1.0)
    bends = [pose(t, a * g)[1][0] for a in turns]
    k = next(i for i, b in enumerate(bends) if b <= want or i == int(np.argmin(bends)))
    return turns[k] * g


for t, tail in ((-0.8, "_am30"), (0.0, ""), (DOWN, "_down")):
    V, bend = pose(t, elbow(t))
    V -= np.r_[V[lab == 0, :2].mean(0), V[:, 2].min()]
    os.makedirs(out + tail, exist_ok=True)
    np.savez(f"{out}{tail}/fitted.npz", V=V, F=F, lab=lab)
    shutil.copy(f"{run}/fit_params2.json", out + tail)
    arm = np.isin(lab, [2, 3, 0])
    top = (abs(abs(V[:, 0]) - 0.19) < 0.01) & (V[:, 2] > 1.3)
    print('  top of the shoulder 19 cm out: y', V[top, 1][V[top, 2] > V[top, 2].max() - 0.01].mean().round(3), 'z', V[top, 2].max().round(3))
    print(tail or "mid", "elbows", np.round(bend, 1), "outer span (cm)",
          {z: round(np.ptp(V[(abs(V[:, 2] - z) < 0.015) & arm, 0]) * 100, 1) for z in (1.45, 1.4, 1.3, 1.2, 1.1, 1.0)})
