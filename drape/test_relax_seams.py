"""Properties of export_viewer.relax_seams (smoothing the welded garment across its seams), on generated hinges: two
grid panels sewn along a line, the second folded about it by a random angle, random sizes and spacing:
  (1) points on open edges, and points over `band` (on the pattern) from every seam, do not move
  (2) the seam gets less sharp: the fold angle across it (between points 2 band away on either side) drops
  (3) no point ends nearer the body than min(where it was, 4 mm): a body plane put just under the folded panel
Run: PYTHONPATH=".pylib;drape" python drape/test_relax_seams.py      (SEED=n for other draws)
"""
import ast, os, sys
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_viewer.py"), encoding="utf-8").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "relax_seams")
ns = {"np": np}; exec(compile(ast.Module([fn], []), "export_viewer.py", "exec"), ns)
relax = ns["relax_seams"]


def grid(nx, ny, h):
    x, y = np.meshgrid(np.arange(nx) * h, np.arange(ny) * h); P = np.c_[x.ravel(), y.ravel()]
    i = np.arange(nx * ny).reshape(ny, nx); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return P, np.r_[np.c_[a, b, d], np.c_[a, d, c]]


rng = np.random.default_rng(int(os.environ.get("SEED", 0)))
bad = []
for it in range(60):
    h = rng.uniform(0.006, 0.015); nx = int(rng.integers(10, 18)); ny = int(rng.integers(8, 14)); band = 0.04
    th = np.radians(rng.uniform(30, 120))                           # fold of panel B about the seam
    UA, FA = grid(nx, ny, h); UB = UA.copy()
    VA = np.c_[-UA[:, 0], UA[:, 1], np.zeros(len(UA))]              # panel A: x <= 0, seam at its column 0
    VB = np.c_[UB[:, 0] * np.cos(th), UB[:, 1], UB[:, 0] * np.sin(th)]   # panel B: folded up from the seam
    V = np.r_[VA, VB]; F = np.r_[FA[:, ::-1], FB := FA + len(UA)]
    UV = np.r_[UA * [-1, 1], UB + [1.0, 0]]                        # panels apart on the pattern, as in a real layout
    col0 = np.nonzero(UA[:, 0] == 0)[0]; sew = np.c_[col0, col0 + len(UA)]
    inv = np.arange(len(V)); inv[col0 + len(UA)] = col0; _, inv = np.unique(inv, return_inverse=True)
    lift = rng.uniform(0.002, 0.02)
    ns["body_dist"] = lambda P, z0=-lift: np.abs(P[:, 2] - z0)     # body: the plane z = -lift, under panel A
    W = relax(V, F, UV, sew, inv, band=band)
    mv = np.linalg.norm(W - V, axis=1)
    edge_ = (UA[:, 1] == 0) | (UA[:, 1] == UA[:, 1].max()) | (UA[:, 0] == UA[:, 0].max())
    edge = np.r_[edge_, edge_]; far = np.r_[UA[:, 0] > band, UA[:, 0] > band]
    if mv[edge | far].max() > 1e-12:
        bad.append(f"(1) it {it}: an open-edge or far point moved {mv[edge | far].max():.2e} m"); break
    row = ny // 2; k = int(round(2 * band / h)) if 2 * band / h < nx - 1 else nx - 2
    s0 = row * nx; a_, b_ = s0 + k, len(UA) + s0 + k
    def fold(X):
        u, w = X[a_] - X[s0], X[b_] - X[s0]
        return 180 - np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))
    if not fold(W) < fold(V) - 1:
        bad.append(f"(2) it {it}: fold {fold(V):.1f} -> {fold(W):.1f} deg (fold of B {np.degrees(th):.0f})"); break
    d0, d1 = ns["body_dist"](V), ns["body_dist"](W)
    if (d1 < np.minimum(d0, 0.004) - 1e-12).any():
        bad.append(f"(3) it {it}: a point went to {d1.min() * 1000:.1f} mm from the body"); break
print("\n".join(bad) or "PASS")
sys.exit(1 if bad else 0)
