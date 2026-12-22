"""python redress.py <job.npz> <fabric> <worn.npz> <out.npz> <memory> <lift 0..1> <friction or -> [pose.npz or - [seam depth, m]]
ppf_crumple.py's last step made otherwise, to find what leaves the tongue of cloth behind the arm (judges, 2026-12-23):
the arms lifted further, the cloth slippery, the arms hanging otherwise (the body in pose.npz), or the seams as they are sewn: the allowance makes the cloth
beside a seam more than one layer, which the solver was never told."""
import json
import os
import shutil
import sys

import numpy as np
import ppf_crumple as C
from garment_steps import sway

job, fabric, worn, out, memory, lift, friction = sys.argv[1:8]
with np.load(job) as z:
    J = dict(z)
J["memory"] = float(memory)
pose, beside = (sys.argv[8:10] + ["-", "0"])[:2] if len(sys.argv) > 9 else (*(sys.argv[8:9] or ["-"]), "0")
end = np.load(pose)["body"].astype(float) if pose != "-" else None
np.savez("redress_job.npz", **J)
shutil.copy(worn, "redress_worn.npz")
solve = C.Host.solve
edges = C.doubled


def seams(f, deep):
    """doubled()'s points and those less than `beside` from a sewn edge, on the flat pattern"""
    e = np.r_[f.F[:, [0, 1]], f.F[:, [1, 2]], f.F[:, [2, 0]]]
    alone = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    single = alone[2][alone[1].ravel()] == 1
    welded = np.unique(np.sort(f.inv[e], 1), axis=0, return_inverse=True, return_counts=True)
    e = e[single & (welded[2][welded[1].ravel()] == 2)]
    out = edges(f, deep)
    for p in np.unique(f.pid[e[:, 0]]):
        at, on = np.nonzero(f.pid == p)[0], e[f.pid[e[:, 0]] == p]
        line = np.concatenate([(1 - t) * f.UV[on[:, 0]] + t * f.UV[on[:, 1]] for t in np.linspace(0, 1, 5)])
        np.maximum.at(out, f.inv[at], (C.cKDTree(line).query(f.UV[at])[0] < float(beside)).astype(float))
    print(f"two layers at {out.mean() * 100:.1f} % of the points, the openings alone {edges(f, deep).mean() * 100:.1f} %")
    return out


if float(beside) > 0:
    C.doubled = seams


def other(self, tag, V, seconds, body=None, moves=(), ref=None, at=None):
    if body is None:
        return solve(self, tag, V, seconds, ref=ref, at=at)
    par = self.par
    if friction != "-":
        self.par = dict(par, friction=float(friction))
    try:
        if moves:
            A = sway(J["body"].astype(float), float(lift))
            if end is not None:      # from the top of the lift on, down to the other pose
                half = len(A) // 2
                A = A[:half + 1] + [a + (end - A[-1]) * (i + 1) / (len(A) - half - 1) for i, a in enumerate(A[half + 1:])]
            moves = C.lifts(A)
        elif end is not None:
            body = end
        return solve(self, tag, V, seconds, body=body, moves=moves, ref=ref)
    finally:
        self.par = par


C.Host.solve = other
C.main("redress_job.npz", fabric, "redress_worn.npz")
with np.load("redress_worn.npz") as z:
    R = dict(z)
if end is not None:
    R["body"] = end.astype(np.float32)
R["redress"] = json.dumps(sys.argv[5:10])
np.savez_compressed(out, **R)
os.remove("redress_worn.npz")
