"""Checks export_viewer.loop_subdivide on a draped garment: (1) points that weld to one point stay on one point
(seams stay closed); (2) old points keep their uv exactly, new points get the mean of their edge's ends; (3) every
point moves less than one median edge (display smoothing, not reshaping; the V's tip once moved 2.4 cm); (4) faces x4; (6) flat cloth with an uneven mesh: no point leaves its place in the pattern;
(7) no point moves otherwise than Loop's rule lets it. On three made-up garments (without them only (6) ran in the commit gate: code review, 2026-12-13), and on a real one if given.
Usage: python drape/test_loop_subdivide.py [draped.npz uv.npz]     FAULT=far|tip|wrongside|seam plants a fault"""
import os, sys, types
import numpy as np
sys.argv_saved = sys.argv; src = open(__file__.replace("test_loop_subdivide.py", "export_viewer.py"), encoding="utf-8").read()
import trimesh
if (fault := os.environ.get("FAULT")):
    old, new = {"far": ("+ ((even[i] - Pw[i]) @ Nv[i]) * Nv[i]", "+ 30 * ((even[i] - Pw[i]) @ Nv[i]) * Nv[i]"), "tip": ("< np.cos(np.radians(150)):\n                    even[i]", "< 2:\n                    even[i]"), "wrongside": ("return m0 + ((0.125", "return m0 - 10 * ((0.125"), "seam": ("Vn.append(odd(wa, wb)[None]", "Vn.append((V[a_] + V[b_])[None] / 2 * 1.001")}[fault]; assert src.count(old) == 1; src = src.replace(old, new)
ns = {"np": np, "trimesh": trimesh}
for fn in ("def orient(", "def weld(", "def loop_subdivide("):
    i = src.index(fn); j = src.index("\n\n\n", i); exec(src[i:j], ns)
# (6) flat cloth in two sewn panels with an uneven mesh: every point stays where its place in the pattern is (it slid up to a few mm, and a side seam became a zigzag)
from scipy.spatial import Delaunay
for seed in range(10):
    r = np.random.default_rng(seed); y = np.linspace(0, 1, 14); side = lambda x: np.vstack([np.c_[np.full(14, 0.5), y], np.c_[0.5 + x * np.r_[r.uniform(0.05, 0.5, 60), np.full(14, 0.5)], np.r_[r.uniform(0, 1, 60), y]]]); A, B = side(-1), side(1); n = len(A); U = np.vstack([A, B]); Q, _ = np.linalg.qr(r.normal(size=(3, 3)))
    F = np.vstack([Delaunay(A).simplices, Delaunay(B).simplices + n]); e1, e2 = U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]; z = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; F[z < 0] = F[z < 0][:, ::-1]; F = F[np.abs(z) > 1e-9]; inv = np.r_[np.arange(n), np.arange(14), n + np.arange(n - 14)]
    W, _, _, (u2,) = ns["loop_subdivide"](U @ Q[:2], F, inv, [U]); off = np.linalg.norm(W - u2 @ Q[:2], axis=1); inner = (u2 > 0.06).all(1) & (u2 < 0.94).all(1)
    if off[inner].max() > 1e-9:
        print(f"FAIL (6) seed {seed}: on flat cloth a point slides {off[inner].max():.4f} of its width"); sys.exit(1)


def made(seed):
    """a made-up garment: a front with a V neck and a back, uneven triangles, worn round a body with folds, its sides sewn"""
    r = np.random.default_rng(seed); w, deep, L, st = 0.09, r.uniform(0.1, 0.2), 0.6, 0.03; Vs, Fs, Us, sides = [], [], [], []; n0 = 0; A, B, C = r.uniform(0.03, 0.08), r.uniform(0, 6), r.uniform(0.01, 0.03); ys = np.linspace(0, L, 21)
    for front in (True, False):
        low = lambda x: np.where(np.abs(x) < w, L - (deep if front else 0.02) * (1 - np.abs(x) / w), L)
        g = np.stack(np.meshgrid(np.arange(-0.22, 0.221, st), np.arange(st, L - st / 2, st)), -1).reshape(-1, 2); g = g + r.uniform(-0.3, 0.3, g.shape) * st; g = g[g[:, 1] < low(g[:, 0]) - 0.4 * st]; xs = np.r_[np.linspace(-0.25, -w, 7)[1:], np.linspace(-w, 0, 7)[1:], np.linspace(0, w, 7)[1:], np.linspace(w, 0.25, 7)[1:-1]]
        U = np.vstack([np.c_[np.full(21, -0.25), ys], np.c_[np.full(21, 0.25), ys], np.c_[xs, low(xs)], np.c_[np.linspace(-0.25, 0.25, 17)[1:-1], np.zeros(15)], g]); T = Delaunay(U).simplices; mid = U[T].mean(1); T = T[mid[:, 1] < low(mid[:, 0])]
        e1, e2 = U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]; z = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; T = T[np.abs(z) > 1e-7]; z = z[np.abs(z) > 1e-7]; T[(z < 0) == front] = T[(z < 0) == front][:, ::-1]
        t = U[:, 0] / 0.25 * np.pi / 2; t = t if front else np.pi - t; R = 0.16 * (1 + A * np.sin(5 * t + B + 4 * U[:, 1])) + C * U[:, 1]; Vs.append(np.c_[R * np.sin(t), -R * np.cos(t), U[:, 1]]); Fs.append(T + n0); Us.append(U + [0 if front else 1, 0]); sides.append(n0 + np.arange(42)); n0 += len(U)
    return dict(V=np.vstack(Vs), F=np.vstack(Fs), sew=np.c_[sides[0], sides[1]]), np.vstack(Us)


def check(D, uv):
    V, F = D["V"], D["F"]; Vw, Nw, _ = ns["weld"](V, F, D["sew"]); inv = ns["weld"].inv
    V2, F2, N2, (uv2,) = ns["loop_subdivide"](Vw, F, inv, [uv])
    ok = True
    # (1) welded groups share a position
    grp = {}
    for i, w in enumerate(inv):
        grp.setdefault(w, []).append(i)
    d1 = max((np.ptp(V2[idx], 0).max() for idx in grp.values() if len(idx) > 1), default=0)
    print(f"(1) welded groups spread after smoothing: {d1 * 100:.4f} cm"); ok &= d1 < 1e-9
    # (1b) new points: those on the same welded edge (a seam's two sides) share a position
    nk = {}
    for f in F:
        for i in range(3):
            a_, b_ = int(f[i]), int(f[(i + 1) % 3]); nk.setdefault((min(inv[a_], inv[b_]), max(inv[a_], inv[b_])), set()).add((min(a_, b_), max(a_, b_)))
    F2r = F2.reshape(-1, 4, 3); mids = {}
    for f, q in zip(F, F2r):
        a_, b_, c_ = (int(x) for x in f); ab, bc, ca = q[3]
        for (x, y), m in (((a_, b_), ab), ((b_, c_), bc), ((c_, a_), ca)):
            mids[(min(x, y), max(x, y))] = m
    d1b = max((np.ptp(V2[[mids[e] for e in es]], 0).max() for es in nk.values() if len(es) > 1), default=0)
    print(f"(1b) new seam points spread: {d1b * 100:.4f} cm"); ok &= d1b < 1e-9
    d2 = np.abs(uv2[:len(V)] - uv).max(); print(f"(2) old points' uv change: {d2:.2e}"); ok &= d2 < 1e-12
    mv = np.linalg.norm(V2[:len(V)] - Vw, axis=1) * 100
    el = np.median(np.linalg.norm(Vw[F[:, 0]] - Vw[F[:, 1]], axis=1)) * 100      # one edge: smoothing, not reshaping
    print(f"(3) old points moved: median {mv.mean():.2f}, max {mv.max():.2f} cm (limit: one edge, {el:.1f} cm)"); ok &= mv.max() < el
    # (5) sharp corners of open edges (the V's tip) do not move at all
    from collections import Counter
    Fw_ = inv[F]; ec = Counter(tuple(sorted((int(Fw_[f, i]), int(Fw_[f, (i + 1) % 3])))) for f in range(len(F)) for i in range(3))
    bn = {}
    for (a_, b_), c in ec.items():
        if c == 1 and a_ != b_:
            bn.setdefault(a_, []).append(b_); bn.setdefault(b_, []).append(a_)
    Pw_ = np.zeros((inv.max() + 1, 3)); np.add.at(Pw_, inv, Vw); Pw_ /= np.bincount(inv)[:, None]
    sharp = [w for w, nb in bn.items() if len(nb) == 2 and (lambda e1, e2: e1 @ e2 / (np.linalg.norm(e1) * np.linalg.norm(e2)))(Pw_[nb[0]] - Pw_[w], Pw_[nb[1]] - Pw_[w]) >= np.cos(np.radians(150))]
    idx = np.isin(inv, sharp); d5 = np.linalg.norm(V2[:len(V)][idx] - Vw[idx], axis=1).max() * 100 if idx.any() else 0
    print(f"(5) {len(sharp)} sharp corners moved at most {d5:.4f} cm"); ok &= d5 < 1e-6
    print(f"(4) faces {len(F)} -> {len(F2)}"); ok &= len(F2) == 4 * len(F)
    # (7) Loop's rule itself: an old point goes towards the middle of its neighbours, by at most 9/16 of the way; a new one from its edge's middle towards the middle of the two corners opposite, by at most a quarter
    nb_ = [set() for _ in range(len(Pw_))]; opp_ = {}
    for f_ in Fw_:
        for i in range(3):
            a_, b_, c_ = (int(f_[(i + j) % 3]) for j in range(3)); nb_[a_].add(b_); nb_[b_].add(a_); opp_.setdefault((min(a_, b_), max(a_, b_)), []).append(c_)
    def rule(start, end, aim, most):
        go, way = end - start, aim - start; return max(np.linalg.norm(go) - most * np.linalg.norm(way), -(go @ way) / (np.linalg.norm(way) + 1e-9))
    d7 = max(rule(Pw_[w], V2[i], Pw_[list(bn.get(w) or nb_[w])].mean(0), 9 / 16) for i, w in enumerate(inv) if len(bn.get(w, (0, 0))) == 2) * 100
    d7b = max(rule((Pw_[inv[a_]] + Pw_[inv[b_]]) / 2, V2[m], Pw_[c].mean(0) if len(c := opp_[(min(inv[a_], inv[b_]), max(inv[a_], inv[b_]))]) == 2 else (Pw_[inv[a_]] + Pw_[inv[b_]]) / 2, 1 / 4) for (a_, b_), m in mids.items() if inv[a_] != inv[b_]) * 100
    print(f"(7) beyond Loop's rule: old points {d7:.4f} cm, new points {d7b:.4f} cm"); ok &= d7 < 1e-4 and d7b < 1e-4
    return ok


good = all([check(*made(seed)) for seed in range(3)])
if len(sys.argv) > 2:
    good &= check(np.load(sys.argv[1]), np.load(sys.argv[2])["uv"].astype(float))
print("PASS" if good else "FAIL"); sys.exit(0 if good else 1)
