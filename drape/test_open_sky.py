"""Property test of open_sky.py against the textbook: (1) on a floor beside a long wall of height h, at distance d, the share of the sky seen is
(1 + cos(atan(h/d))) / 2; (2) a ball sees all of it outside and none inside; (3) turning everything changes nothing.
Usage: python drape/test_open_sky.py [seed]     FAULT=blind|flip plants a bug: it must FAIL."""
import sys, os, numpy as np, trimesh, inspect
import open_sky as O
fault = os.environ.get("FAULT"); src = inspect.getsource(O); seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; bad = []
if fault:
    a, b = {"blind": ("if H[a, b] <= P", "if H[a, b] < np.inf or 0 * P"), "flip": ("h = S[i, 0] * d[0] + S[i, 1] * d[1] + S[i, 2] * d[2]", "h = -(S[i, 0] * d[0] + S[i, 1] * d[1] + S[i, 2] * d[2])")}[fault]
    assert a in src; exec(src.replace(a, b).replace(", cache=True", ""), O.__dict__)
for case in range(3):
    r = np.random.default_rng(50 * seed + case); R = trimesh.transformations.random_rotation_matrix(r.random(3))[:3, :3]; h = r.uniform(0.05, 0.2); d = r.uniform(0.05, 0.2, 6)
    wall = np.array([[0, -1.2, 0], [0, 1.2, 0], [0, 1.2, h], [0, -1.2, h]], float); ground = np.array([[0, -.2, 0], [.5, -.2, 0], [.5, .2, 0], [0, .2, 0]], float); F = np.array([[0, 1, 2], [0, 2, 3]])
    P = np.c_[d, np.zeros(6), np.zeros(6)]; N = np.tile([0.0, 0, 1], (6, 1)); got, _ = O.open_sky(P @ R.T, N @ R.T, [(wall @ R.T, F), (ground @ R.T, F)], cell=0.01); want = (1 + np.cos(np.arctan(h / d))) / 2
    if np.abs(got - want).max() > 0.06:
        bad.append(f"(1,3) seed {seed} case {case}: wall {h:.2f} m, at {d.round(2)} m sees {got.round(2)}, textbook {want.round(2)}")
    s = trimesh.creation.icosphere(subdivisions=4, radius=r.uniform(0.05, 0.2)); out, in_ = O.open_sky(s.vertices, s.vertex_normals, [(s.vertices, s.faces)])
    if out.min() < 0.9 or in_.max() > 0.12:
        bad.append(f"(2) seed {seed} case {case}: a ball sees {out.min():.2f} outside (1 wanted), {in_.max():.2f} inside (0)")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:8])); sys.exit(bool(bad))
