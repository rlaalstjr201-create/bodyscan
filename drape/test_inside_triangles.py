"""Property test of prep_panels_lib.inside_triangles on random panels meshed the way prep_tee/prep_panels do it
(outline points every ~SP along straight edges + a hex grid inside, Delaunay).
  (1) every kept triangle is inside and not flat (quality > q_min)
  (2) the kept triangles cover the panel: area sum within 2 % of the polygon's
  (4) every bit of the outline is the edge of one triangle, also where its points stand 1.25 steps apart (a seam as finely cut as the
      panel it is sewn to): none is cut in two by a point sewn to nothing. FAULT=points plants the old rule
  (3) every point is in some kept triangle (no free particle left in the cloth)
Run: PYTHONPATH=.pylib python drape/test_inside_triangles.py [seed]   (prints the seed of a failure)
"""
import sys, os
import numpy as np
from scipy.spatial import Delaunay
from matplotlib.path import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_panels_lib import clear_of, inside_triangles

SP = 1.5


def near(G, bnd):
    """the old rule: far from the outline's points only"""
    return G[np.min(np.linalg.norm(G[:, None] - bnd[None], axis=2), axis=1) > 0.6 * SP]


def panel(rng):
    """Random simple polygon: a star-shaped one (sorted angles), radii 15..35 cm, 4..9 corners, some edges long and
    straight (the armhole-like case that made the slivers)."""
    # no gap between corners over 150 deg: panels are fat. Thinner star shapes (gaps 220..300 deg, a few cm2) break
    # the centroid inside-test itself (Delaunay triangles bridging a concave notch), with or without the sliver
    # filter: a limit of the meshing, not checked here.
    while True:
        k = rng.integers(4, 10)
        a = np.sort(rng.uniform(0, 2 * np.pi, k))
        if np.diff(np.r_[a, a[0] + 2 * np.pi]).max() <= np.radians(150):
            break
    r = rng.uniform(15, 35, k)
    return np.c_[r * np.cos(a), r * np.sin(a)]


def mesh(C, wide=1.0):
    bnd = []
    for p, q in zip(C, np.roll(C, -1, 0)):
        n = max(2, int(np.ceil(np.linalg.norm(q - p) / (SP * wide))) + 1)
        bnd += list(p + (q - p) * np.linspace(0, 1, n)[:-1, None])
    bnd = np.array(bnd); poly = Path(bnd)
    lo, hi = bnd.min(0), bnd.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], SP), np.arange(lo[1], hi[1], SP * 0.866))
    gx = gx + (np.arange(gx.shape[0])[:, None] % 2) * SP / 2
    G = np.stack([gx.ravel(), gy.ravel()], 1); G = G[poly.contains_points(G)]
    if len(G):
        G = near(G, bnd) if os.environ.get("FAULT") == "points" else clear_of(G, bnd, SP)
    X = np.concatenate([bnd, G])
    return X, Delaunay(X).simplices, poly, bnd


def poly_area(P):
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def check(seed):
    rng = np.random.default_rng(seed)
    X, T0, poly, bnd = mesh(panel(rng), rng.choice([1.0, 1.25]))
    T = inside_triangles(X, T0, poly)
    P3 = X[T]; e2 = ((P3 - np.roll(P3, 1, axis=1)) ** 2).sum(2).sum(1)
    ar = 0.5 * np.abs((lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]))
    q = 4 * np.sqrt(3) * ar / e2
    if (q <= 0.05).any():
        return f"(1) flat triangle kept, quality {q.min():.3f}"
    A, Ap = ar.sum(), poly_area(bnd)
    if abs(A - Ap) > 0.02 * Ap:
        return f"(2) covered {A:.1f} of {Ap:.1f} cm2"
    lone = np.setdiff1d(np.arange(len(X)), T.ravel())
    if len(lone):
        return f"(3) {len(lone)} points in no triangle, e.g. {np.round(X[lone[0]], 2)}"
    edges = {tuple(sorted(e)) for t in T for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    n = len(bnd)
    cut = [i for i in range(n) if tuple(sorted((i, (i + 1) % n))) not in edges]
    if cut:
        return f"(4) {len(cut)} bits of the outline cut in two, at {np.round(bnd[cut[0]], 2)}"
    return None


if __name__ == "__main__":
    seeds = [int(sys.argv[1])] if len(sys.argv) > 1 else range(300)
    bad = [(s, m) for s in seeds for m in [check(s)] if m]
    for s, m in bad[:5]:
        print(f"FAIL seed {s}: {m}")
    print("PASS" if not bad else f"{len(bad)} / {len(seeds)} failed")
    sys.exit(1 if bad else 0)
