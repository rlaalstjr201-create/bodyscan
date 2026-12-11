# Property test for details.slice_centre() (which way is "out" for the sewn details: away from the garment's own
# centre at that height). Run: PYTHONPATH=".pylib;drape" python drape/test_slice_centre.py [N]
# Random garment slices: a ring (ellipse, half-width 0.10-0.30 m, off the origin) sampled unevenly (one side up to
# 8 times denser, as at a fly or a pocket), with other points above and below the slab:
#   1. the centre is the ring's centre within 1 cm
#   2. every point of the ring lies outwards of the centre along its own outward normal ((p - c) . n > 0)
# A failure prints the seed.
import sys
import numpy as np
from details import slice_centre

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
fails = 0
for sd in range(N):
    rng = np.random.default_rng(sd)
    cx, cy = rng.uniform(-0.05, 0.05, 2); a = rng.uniform(0.10, 0.30); b = rng.uniform(0.07, a); z = rng.uniform(0.1, 1.0)
    t = rng.uniform(0, 2 * np.pi, rng.integers(60, 300))
    dense = rng.uniform(0, 2 * np.pi); w = 1 + 7 * (np.cos(t - dense) > 0.7)
    t = np.r_[t, np.repeat(t, (w - 1).astype(int))]
    ring = np.c_[cx + a * np.cos(t), cy + b * np.sin(t), z + rng.uniform(-0.019, 0.019, len(t))]
    other = np.c_[rng.normal(0, 0.2, (100, 2)), z + rng.choice([-1, 1], 100) * rng.uniform(0.03, 0.3, 100)]
    c = slice_centre(np.vstack([ring, other]), z)
    n = np.c_[np.cos(t) / a, np.sin(t) / b]                  # outward normals of the ellipse
    ok1 = np.hypot(c[0] - cx, c[1] - cy) < 0.01
    ok2 = (((ring[:, :2] - c) * n).sum(1) > 0).all()
    if not (ok1 and ok2):
        fails += 1; print(f"FAIL seed {sd}: centre {np.round(c, 3)} ring ({cx:.3f}, {cy:.3f}) a {a:.2f} b {b:.2f}")
print(f"{N} cases, {fails} failing"); sys.exit(1 if fails else 0)
