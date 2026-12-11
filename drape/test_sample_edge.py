"""Property test of prep_panels_lib.sample_edge for circle arcs (GarmentCode [radius, large_arc, right]).
On random chords, radii and flags:
  (1) every sampled point is `radius` from one centre (it is a circle, not a stand-in curve), ends exact
  (2) the arc is on the side `right` says, and is the long way round only when large_arc
  (3) points are evenly spaced along it
Usage: python drape/test_sample_edge.py [seed]   prints PASS, or the failing case"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_panels_lib import sample_edge

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(seed); bad = []
for k in range(3000):
    a, b = rng.uniform(-50, 50, 2), rng.uniform(-50, 50, 2); L = np.linalg.norm(b - a)
    if L < 1:
        continue
    r = L / 2 * rng.uniform(1.02, 6); la, right = int(rng.random() < 0.3), int(rng.random() < 0.5); n = int(rng.integers(3, 60))
    P = sample_edge(np.array([a, b]), {"endpoints": [0, 1], "curvature": {"type": "circle", "params": [r, la, right]}}, n)
    case = f"seed {seed} case {k}: a {a.round(2)} b {b.round(2)} r {r:.2f} large {la} right {right} n {n}"
    # centre from three sampled points
    p, q_, s = P[0], P[len(P) // 2], P[-1]
    A = 2 * np.array([q_ - p, s - p]); cen = np.linalg.solve(A, [(q_ ** 2).sum() - (p ** 2).sum(), (s ** 2).sum() - (p ** 2).sum()])
    err = np.abs(np.linalg.norm(P - cen, axis=1) - r).max()
    if err > 1e-6 * max(r, 1) or np.abs(P[0] - a).max() > 1e-9 or np.abs(P[-1] - b).max() > 1e-9:
        bad.append(f"(1) {case}: off the circle by {err:.4f}")
    ab = b - a; nl = np.array([-ab[1], ab[0]]) / L; side = (P[len(P) // 2] - (a + b) / 2) @ nl
    sag = np.abs(side)
    if (side < 0) != bool(right) or (sag > r) != bool(la):
        bad.append(f"(2) {case}: middle {side:.2f} to the left of the chord")
    st = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if st.max() - st.min() > 1e-6 * max(r, 1):
        bad.append(f"(3) {case}: steps {st.min():.4f}..{st.max():.4f}")
print("PASS" if not bad else "FAIL\n" + "\n".join(bad[:5]))
sys.exit(1 if bad else 0)
