"""python seam_len.py <job.npz> <worn.npz> ...   the shoulder seams' length flat and worn, and where the sleeves end (cm)"""
import sys

import numpy as np

J = dict(np.load(sys.argv[1]))
U, back, s = J["UV"], J["back"], J["sew"]
sleeve = np.zeros(len(U), bool)
sleeve[J["F"][J["sleeve"]].ravel()] = True
top = ~sleeve[s].any(1) & (back[s[:, 0]] != back[s[:, 1]]) & (U[s, 1] > U[~sleeve, 1].max() - 0.12).all(1)


def length(P, side):
    """mean over front and back of the seam's length through its points, inside to outside"""
    out = []
    for b in (False, True):
        p = np.unique(s[top].ravel())
        p = p[(back[p] == b) & (np.sign(J["V"][p, 0]) == side)]
        p = p[np.argsort(np.abs(U[p, 0] - np.median(U[(back == b) & ~sleeve, 0])))]
        out.append(np.linalg.norm(np.diff(P[p], axis=0), axis=1).sum())
    return np.mean(out) * 100


flat = [length(U, k) for k in (-1, 1)]
print("flat", np.round(flat, 1))
for f in sys.argv[2:]:
    D = np.load(f)
    for key in ("before", "V"):
        if key not in D:
            continue
        P = D[key].astype(float)
        now = np.array([length(P, k) for k in (-1, 1)])
        tip = [P[sleeve & (np.sign(J["V"][:, 0]) == k)] for k in (-1, 1)]
        low = [t[np.argsort(-np.abs(t[:, 0]))[:20], 2].mean() * 100 for t in tip]
        body = P[~sleeve]
        print(f"{f[-34:]:34} {key:6} seam {now.round(1)} ({100 * (now / flat - 1).mean():+.1f} %)  sleeve's outer end below the top {body[:, 2].max() * 100 - np.mean(low):.1f}  span {np.ptp(P[:, 0]) * 100:.1f}")
