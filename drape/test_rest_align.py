# Property test for drape/rest_align.py align_panels() (REST_ALIGN in sim_blender.py).
# Run: PYTHONPATH=".pylib;drape" python drape/test_rest_align.py [N]
# Random flat panels (points in z = 0), each bent and placed somewhere in space as its "start":
#   1. rigid: every distance between two points of a panel is the flat pattern's (the rest lengths do not change)
#   2. no mirror: a panel's triangle orientation (signed area in its own plane) keeps its sign
#   3. it helps: the aligned panel is never further from its start (sum of squares) than the flat one, and a panel
#      that starts as a rigid copy of itself is put exactly there
# A failure prints the seed.
import sys
import numpy as np
from rest_align import align_panels


def rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
fails = 0
for sd in range(N):
    rng = np.random.default_rng(sd)
    nk = rng.integers(1, 5); Fl, W, pid, rigid = [], [], [], []
    for k in range(nk):
        n = rng.integers(4, 40); P = np.c_[rng.uniform(-0.3, 0.3, (n, 2)), np.zeros(n)]
        R = rot(rng); t = rng.normal(size=3)
        if rng.random() < 0.3:
            Q = P @ R.T + t; rigid.append(True)
        else:                                               # bent round a cylinder, then placed
            r_ = rng.uniform(0.08, 0.4); a = P[:, 0] / r_
            Q = np.c_[r_ * np.sin(a), P[:, 1], r_ * (1 - np.cos(a))] @ R.T + t + rng.normal(scale=0.005, size=(n, 3)); rigid.append(False)
        Fl.append(P); W.append(Q); pid += [k] * n
    Fl, W, pid = np.vstack(Fl), np.vstack(W), np.array(pid)
    A = align_panels(Fl, W, pid)
    for k in range(nk):
        m = pid == k; P, Q, X = Fl[m], W[m], A[m]
        dP = np.linalg.norm(P[:, None] - P[None], axis=2); dX = np.linalg.norm(X[:, None] - X[None], axis=2)
        e = X[1] - X[0]; f = X[2] - X[0]; nrm = np.cross(e, f)
        ok_mirror = True
        if np.linalg.norm(nrm) > 1e-9:                       # orientation of every triangle (0, i, j) against the first
            s0 = np.sign(np.cross(P[1] - P[0], P[2] - P[0])[2])
            for i in range(3, len(P)):
                sp = np.sign(np.cross(P[1] - P[0], P[i] - P[0])[2]); sx = np.sign(np.dot(np.cross(X[1] - X[0], X[i] - X[0]), nrm)) * s0
                if sp != 0 and abs(np.cross(P[1] - P[0], P[i] - P[0])[2]) > 1e-6 and sp != sx:
                    ok_mirror = False; break
        worse = ((X - Q) ** 2).sum() > ((P - Q) ** 2).sum() + 1e-9
        exact = (not rigid[k]) or np.abs(X - Q).max() < 1e-9
        if np.abs(dP - dX).max() > 1e-9 or not ok_mirror or worse or not exact:
            fails += 1; print(f"FAIL seed {sd} panel {k}: length err {np.abs(dP - dX).max():.2e} mirror ok {ok_mirror} worse {worse} exact {exact}")
            break
print(f"{N} cases, {fails} failing"); sys.exit(1 if fails else 0)
