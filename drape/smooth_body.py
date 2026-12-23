"""The body as the smooth surface its mesh stands for: python drape/smooth_body.py runs/<body> ...   -> runs/<body>_s/fitted.npz
The mesh's faces are 1.6 cm (up to 2.5) across on the chest and shoulders, the cloth's 0.75 cm: cloth laid on it took over its flats and corners
(blind judges, 2026-12-12: "facets" in the shoulder's outline, the chest "like bent card"). One Loop subdivision, the rule for triangle meshes: every
face becomes four, the old points keep their numbers (landmarks, labels) and move by less than the flats were off. Then full_bust: the tips of the
breasts are points on this body, and cloth hung from a point has a corner in its outline (blind judges, both garments, 2026-12-13). Last, soft_armpit.pressed: arm and side give way to cloth where they touch."""
import sys, pathlib
from soft_armpit import pressed
import numpy as np


def loop_closed(V, F):
    """one Loop subdivision of a closed triangle mesh; V (n, 3) or (n, poses, 3). The first n points are the old ones. Returns (V, F, ends of each new point's edge)"""
    n = len(V); e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; opp = np.r_[F[:, 2], F[:, 0], F[:, 1]]; E, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    assert (cnt == 2).all(), "the mesh is not closed"
    far = np.zeros((len(E),) + V.shape[1:]); np.add.at(far, inv, V[opp]); new = 0.375 * (V[E[:, 0]] + V[E[:, 1]]) + 0.125 * far
    k = np.bincount(E.ravel(), minlength=n); S = np.zeros_like(V); np.add.at(S, E[:, 0], V[E[:, 1]]); np.add.at(S, E[:, 1], V[E[:, 0]]); b = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / np.maximum(k, 1)) / 4) ** 2) / np.maximum(k, 1); b, k = (x.reshape((n,) + (1,) * (V.ndim - 1)) for x in (b, k))
    m = n + inv.reshape(3, -1).T; a, c, d = F.T; ab, bc, ca = m.T
    return np.concatenate([np.where(k > 0, (1 - k * b) * V + b * S, V), new]), np.concatenate([np.c_[a, ab, ca], np.c_[ab, c, bc], np.c_[ca, bc, d], np.c_[ab, bc, ca]]), E


def full_bust(V, F, R=0.08, k=0.01):
    """each breast filled out to a ball of radius R (m) that touches it at its tip, as in a moulded bra: only ever outwards, so nothing becomes hollow and the bust
    measure stays (0.2 cm of 82, 88 and 105). k: how softly ball and body meet. Returns (V, the two tips' numbers). Standing figure, z up, front to -y"""
    import trimesh
    N = trimesh.Trimesh(V, F, process=False).vertex_normals; H = np.ptp(V[:, 2]); up = (V[:, 2] - V[:, 2].min()) / H; W = V.copy(); tips = []
    for s in (1, -1):
        c = np.nonzero((up > 0.66) & (up < 0.79) & (s * V[:, 0] > 0.03) & (s * V[:, 0] < 0.14))[0]; t = c[np.argmin(V[c, 1])]; tips.append(int(t)); far = np.linalg.norm(V - V[t], axis=1)
        n = N[far < 0.035].mean(0); n /= np.linalg.norm(n); o = V[t] - R * n; d = W - o; r = np.linalg.norm(d, axis=1); m = (r < R + 3 * k) & (d @ n > 0.15 * R) & (N @ n > -0.2) & (far < 1.3 * R)
        W[m] = o + d[m] * (np.maximum(k * np.logaddexp(r[m] / k, R / k) - k * np.log(2), r[m]) / r[m])[:, None]
    return W, tips


if __name__ == "__main__":
    for p in sys.argv[1:]:
        p = pathlib.Path(p); d = np.load(p / "fitted.npz"); V, F, E = loop_closed(d["V"], d["F"]); V, tips = full_bust(V, F); lab = np.r_[d["lab"], d["lab"][E[:, 0]]]; V = pressed(V, F, np.isin(lab, [2, 3]))
        n = len(d["V"]); move = np.linalg.norm(V[:n] - d["V"], axis=1); import re
        out = p.parent / re.sub(r"(_am30|_down)?$", lambda m: "_s" + (m.group(1) or ""), p.name, count=1); out.mkdir(exist_ok=True); np.savez_compressed(out / "fitted.npz", V=V, F=F, lab=lab)
        print(f"{out}: {len(F)} faces, bust filled out round points {tips}, old points moved by {np.median(move) * 1000:.2f} mm (99 % under {np.percentile(move, 99) * 1000:.1f})")
