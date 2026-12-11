"""Property test of finish_weld.finish on small made-up garments: two square panels sewn along one side, dropped on a
ball. For random sizes, ball radii and starting heights:
  (1) cloth lengths stay the pattern's (mean within 0.5 %, 99th percentile within 6 %)
  (2) no point ends inside the ball (nearer its centre than radius - 1 mm)
  (3) sewn pairs end at one point
  (5) started folded through itself (one side turned over 165 deg and pushed 4 mm through the rest), it ends with no
      edge through a triangle and no fold sharper than 110 deg across one edge
  (4) with nothing to land on, the cloth falls as it is (lengths within 1 %): the solve itself does not deform it
Usage: python drape/test_finish_weld.py [seed]   prints PASS, or the failing case"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trimesh
import finish_weld as fw

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(seed); bad = []


def two_panels(n, h):
    """two n x n grids (spacing h) side by side in the pattern, sewn along the shared side"""
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), 2).reshape(-1, 2) * h
    UV = np.vstack([g, g + [(n - 1) * h + 0.05, 0]]); idx = np.arange(n * n).reshape(n, n); F = []
    for off in (0, n * n):
        for i in range(n - 1):
            for j in range(n - 1):
                a, b, c, d = idx[i, j] + off, idx[i + 1, j] + off, idx[i + 1, j + 1] + off, idx[i, j + 1] + off
                F += [(a, b, c), (a, c, d)]
    sew = np.c_[idx[n - 1, :], idx[0, :] + n * n]
    V = np.c_[UV[:, 0], UV[:, 1], np.zeros(len(UV))]; V[n * n:, 0] -= 0.05               # second panel moved up to the first
    return V, np.array(F), UV, sew


for k in range(4):
    n = int(rng.integers(7, 11)); h = rng.uniform(0.012, 0.02); R = rng.uniform(0.08, 0.14)
    V, F, UV, sew = two_panels(n, h); V = V - V.mean(0) + [rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), R + 0.006]
    ball = trimesh.creation.icosphere(subdivisions=4, radius=R)
    case = f"seed {seed} case {k}: {n}x{n} at {h * 100:.1f} cm, ball {R * 100:.1f} cm"
    for body, name in ((np.asarray(ball.vertices), "on a ball"), (np.asarray(ball.vertices) + [5, 0, 0], "falling")):
        X = fw.finish(V, F, UV, sew, np.zeros(len(V)), [body], np.asarray(ball.faces), move=0, steps=40 if name == "on a ball" else 8, log=lambda *a, **k_: None)
        ee = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        st = np.linalg.norm(X[ee[:, 0]] - X[ee[:, 1]], axis=1) / np.linalg.norm(UV[ee[:, 0]] - UV[ee[:, 1]], axis=1) - 1
        if name == "falling":
            if np.abs(st).max() > 0.01:
                bad.append(f"(4) {case}: falling free, lengths off by {np.abs(st).max() * 100:.1f} %")
            continue
        if abs(st.mean()) > 0.005 or np.percentile(np.abs(st), 99) > 0.06:
            bad.append(f"(1) {case}: lengths mean {st.mean() * 100:+.2f} % p99 {np.percentile(np.abs(st), 99) * 100:.1f} %")
        r = np.linalg.norm(X, axis=1)
        if r.min() < R - 0.001:
            bad.append(f"(2) {case}: a point {(R - r.min()) * 1000:.1f} mm inside the ball")
        gap = np.linalg.norm(X[sew[:, 0]] - X[sew[:, 1]], axis=1).max()
        if gap > 1e-9:
            bad.append(f"(3) {case}: a sewn pair {gap * 1000:.2f} mm apart")
import quality_gate as qg
tested = 0
for k in range(4):
    n = int(rng.integers(8, 11)); h = rng.uniform(0.012, 0.018); R = rng.uniform(0.09, 0.14)
    V, F, UV, sew = two_panels(n, h); x0 = np.quantile(V[:, 0], rng.uniform(0.6, 0.75)); fl = V[:, 0] > x0
    a_ = np.radians(165); dx = V[fl, 0] - x0; V[fl, 0] = x0 + dx * np.cos(a_) - 0.002; V[fl, 2] = dx * np.sin(a_) - 0.004
    V = V - V.mean(0) + [0, 0, R + 0.012]; ball = trimesh.creation.icosphere(subdivisions=4, radius=R)
    case = f"seed {seed} folded case {k}: {n}x{n} at {h * 100:.1f} cm, fold at {x0 * 100:.1f} cm, ball {R * 100:.1f} cm"
    inv, P0, Fw, E, L = fw.build(V, F, UV, sew, np.zeros(len(V)))
    if not len(qg.crossings(P0, Fw)):
        continue                                   # this fold missed the rest of the cloth: not a case
    tested += 1
    X = fw.finish(V, F, UV, sew, np.zeros(len(V)), [np.asarray(ball.vertices)], np.asarray(ball.faces), move=0, steps=60, log=lambda *a, **k_: None)
    P = np.zeros((inv.max() + 1, 3)); np.add.at(P, inv, X); P /= np.bincount(inv)[:, None]
    nc = len(qg.crossings(P, Fw)); deg = qg.dihedrals(P, Fw)[1]
    if nc:
        bad.append(f"(5) {case}: {nc} edges still through a triangle")
    if deg.max() > 110:
        bad.append(f"(5) {case}: a fold of {deg.max():.0f} deg across one edge")
if not tested:
    bad.append(f"(5) seed {seed}: none of the made-up folded starts crossed itself (the test's own fault)")
print("PASS" if not bad else "FAIL\n" + "\n".join(bad[:6]))
sys.exit(1 if bad else 0)
