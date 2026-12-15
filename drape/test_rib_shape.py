"""rib_shape.column on random sleeve panels:
(1) drawn in by it, the rib is the cuff's width at every height (0.15 cm), wherever the panel is at least as wide as that;
(2) above the rib nothing is drawn in, and nowhere is cloth added.
Run: PYTHONPATH=".pylib;drape" python drape/test_rib_shape.py [seed]     FAULT=cone|above plants a fault"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rib_shape

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
real = rib_shape.column
if FAULT == "cone":       # one share over the whole height, as until 2026-12-16
    rib_shape.column = lambda h, w, height, rest: np.where(h < height, 1 - rest / np.abs(w[h < 0.5]).max(), 0.0)
if FAULT == "above":
    rib_shape.column = lambda h, w, height, rest: real(h, w, 1.3 * height, rest)

bad = []
for case in range(60):
    r = np.random.default_rng(1000 * seed + case)
    start, grow, height, rest = r.uniform(8.5, 11), r.uniform(0.15, 0.3), r.uniform(4, 9), r.uniform(7.5, 9.5)
    wide_at = lambda h: start + grow * h
    edge = np.arange(0, 40, r.uniform(0.4, 1.5))
    h = np.r_[edge, edge, r.uniform(0, 40, 3000)]
    w = np.r_[wide_at(edge), 0 * edge, r.uniform(0, 1, 3000) * wide_at(h[2 * len(edge):])]
    s = rib_shape.column(h, r.choice([-1, 1]) * w, height, rest)
    rib = h < height
    got = wide_at(h[rib]) * (1 - s[rib])
    want = np.minimum(rest, wide_at(h[rib]))
    if np.abs(got - want).max() > 0.15:
        bad.append(f"(1) seed {seed} case {case}: {rest:.1f} cm asked, from {got.min():.2f} to {got.max():.2f} over the rib")
    if np.abs(s[~rib]).max() > 0 or s.min() < 0:
        bad.append(f"(2) seed {seed} case {case}: {np.abs(s[~rib]).max():.2f} drawn in above the rib, least {s.min():.2f}")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:6]))
sys.exit(1 if bad else 0)
