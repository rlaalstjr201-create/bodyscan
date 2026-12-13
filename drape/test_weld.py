"""Property test for export_viewer.weld: random panels (grids) sewn along random edges, with seam points spaced
closer than the merge distance (the case that chained whole seams into one point).
Properties: (1) every sew pair ends at one position; (2) no point moves more than the merge distance;
(3) no welded face edge is longer than the longest input edge + 2x the merge distance; (4) normals finite, unit;
(5) cloth whose seams are closed already does not move at all (FAULT=closed plants the fault).
Run: PYTHONPATH=".pylib;drape" python drape/test_weld.py [N] [seed0]"""
import sys, numpy as np
src = open("drape/export_viewer.py", encoding="utf-8").read()
ns = {}; exec(src[src.index("def weld("):src.index("\ndef ", src.index("def weld(") + 5)], {"np": np, "trimesh": __import__("trimesh")}, ns) if False else None
import trimesh
g = {"np": np, "trimesh": trimesh}; i0 = src.index("def weld("); i1 = src.index("\n\n\n", i0)
exec(src[i0:i1], g); weld = g["weld"]
if __import__("os").environ.get("FAULT") == "closed":
    g2 = dict(g); exec(src[i0:i1].replace("dist = 1e-4", "pass", 1), g2); weld = g2["weld"]


def grid(nx, ny, h, x0, y0, z):
    xs, ys = np.meshgrid(np.arange(nx) * h + x0, np.arange(ny) * h + y0, indexing="ij")
    V = np.c_[xs.ravel(), ys.ravel(), np.full(nx * ny, z)]; idx = np.arange(nx * ny).reshape(nx, ny); F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]; F += [[a, b, c], [a, c, d]]
    return V, np.array(F), idx


def case(rng):
    h = rng.uniform(0.004, 0.011); n = int(rng.integers(5, 25)); m = int(rng.integers(3, 8))
    VA, FA, iA = grid(m, n, h, 0, 0, 0); VB, FB, iB = grid(m, n, h, (m - 1) * h + rng.uniform(0, 0.008), rng.uniform(-0.003, 0.003), rng.uniform(-0.004, 0.004))
    V = np.vstack([VA, VB]); F = np.vstack([FA, FB + len(VA)])
    sew = np.c_[iA[-1, :], iB[0, :] + len(VA)]                  # A's right edge to B's left edge
    return V + rng.normal(0, 0.0005, V.shape), F, sew


N = int(sys.argv[1]) if len(sys.argv) > 1 else 60; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0; bad = 0
for s in range(s0, s0 + N):
    rng = np.random.default_rng(s); V, F, sew = case(rng)
    W, Nm, _ = weld(V, F, sew)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fails = []
    if np.abs(W[sew[:, 0]] - W[sew[:, 1]]).max() > 1e-9: fails.append("sew pair apart")
    mv = np.linalg.norm(W - V, axis=1).max()
    if mv > 0.012: fails.append(f"moved {mv * 100:.1f} cm")
    el0 = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).max(); el = np.linalg.norm(W[e[:, 0]] - W[e[:, 1]], axis=1).max()
    if el > el0 + 0.024: fails.append(f"edge {el * 100:.1f} cm (was {el0 * 100:.1f})")
    if not np.isfinite(Nm).all() or np.abs(np.linalg.norm(Nm, axis=1) - 1).max() > 1e-6: fails.append("bad normals")
    if fails:
        bad += 1; print(f"seed {s}: " + "; ".join(fails))
# (5) seams that are closed already (the GPU solver's cloth), points closer together than the merge distance: nothing moves
for s in range(s0, s0 + N):
    rng = np.random.default_rng(10000 + s); V, F, sew = case(rng); V = V.copy(); V[sew[:, 1]] = V[sew[:, 0]]; W, Nm, _ = weld(V, F, sew)
    if np.abs(W - V).max() > 1e-9:
        bad += 1; print(f"seed {s}: closed seams, yet cloth moved {np.abs(W - V).max() * 1000:.1f} mm")
print(f"{2 * N - bad}/{2 * N} pass")
sys.exit(1 if bad else 0)
