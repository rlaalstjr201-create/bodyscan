"""Numbers from a draped garment: stretch against the flat pattern (by height band), neck edge length, hem height,
cross-section size against the body. Usage: python drape/measure_drape.py <draped.npz> <body fitted.npz>"""
import sys, numpy as np
from collections import Counter
G = np.load(sys.argv[1]); V, F, UV, sew = G["V"], G["F"], G["UV"], G["sew"]; B = np.load(sys.argv[2])["V"]
ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
E = np.unique(ed, axis=0)
l3 = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); l0 = np.linalg.norm(UV[E[:, 0]] - UV[E[:, 1]], axis=1)
r = l3 / l0; d = V[E[:, 0]] - V[E[:, 1]]; vert = np.abs(d[:, 2]) / l3 > 0.8; zm = V[E].mean(1)[:, 2]
print("stretch pct 50/90/99/max", (np.percentile(r, [50, 90, 99, 100]) * 100 - 100).round(1))
for a, b in ((1.3, 1.45), (1.15, 1.3), (1.0, 1.15), (0.85, 1.0), (0.6, 0.85)):
    m = (zm >= a) & (zm < b)
    print(f"  z {a}-{b} m: vertical edges stretch {np.median(r[m & vert]) * 100 - 100:.1f}%  all {np.median(r[m]) * 100 - 100:.1f}%")
c = Counter(map(tuple, ed)); bd = np.array([e for e, n in c.items() if n == 1]); ss = set(sew.ravel().tolist())
mid = V[bd].mean(1); free = ~np.array([(a in ss and b in ss) for a, b in bd])
neck = (mid[:, 2] > mid[:, 2].max() - 0.2) & (np.abs(mid[:, 0]) < 0.16) & free
L3 = np.linalg.norm(V[bd[neck, 0]] - V[bd[neck, 1]], axis=1).sum(); L0 = np.linalg.norm(UV[bd[neck, 0]] - UV[bd[neck, 1]], axis=1).sum()
print(f"neck edge: pattern {L0 * 100:.1f} cm, draped {L3 * 100:.1f} cm; width {np.ptp(mid[neck, 0]) * 100:.1f} depth {np.ptp(mid[neck, 2]) * 100:.1f} cm")
H = B[:, 2].max(); fr = V[:, 1] < np.median(V[:, 1]); cx = np.abs(V[:, 0]) < 0.05
print(f"hem: front centre {V[cx & fr, 2].min() * 100:.1f} cm ({V[cx & fr, 2].min() / H * 100:.1f}% of height), back centre {V[cx & ~fr, 2].min() * 100:.1f} cm; top {V[:, 2].max() * 100:.1f}")
for z in (0.9, 0.8, 0.72):
    m = np.abs(V[:, 2] - z) < 0.012
    if not m.any():
        print(f"  z={z}: no garment at this height"); continue
    bm = (np.abs(B[:, 2] - z) < 0.012) & (np.abs(B[:, 0]) < 0.2)
    print(f"  z={z}: garment {np.ptp(V[m, 0]) * 100:.0f} x {np.ptp(V[m, 1]) * 100:.0f} cm, body {np.ptp(B[bm, 0]) * 100:.0f} x {np.ptp(B[bm, 1]) * 100:.0f} cm")
print(f"widest (with sleeves) {np.ptp(V[:, 0]) * 100:.0f} cm")
# sleeves: the cuff is the free edge loop far from the centre line. How far does it stand off the arm?
from scipy.spatial import cKDTree
cuff = free & (np.abs(mid[:, 0]) > 0.17) & (mid[:, 2] > V[:, 2].min() + 0.15)
if cuff.any():
    cv = np.unique(bd[cuff]); cv = cv[V[cv, 0] > 0]                      # left sleeve
if cuff.any() and len(cv):
    dist = cKDTree(B).query(V[cv])[0]; c = V[cv]
    o = c[np.argmax(c[:, 0])]; arm_out = B[(np.abs(B[:, 2] - o[2]) < 0.01) & (B[:, 0] > 0.12), 0].max()
    print(f"left cuff: {len(cv)} points, height {c[:, 2].min() * 100:.1f}..{c[:, 2].max() * 100:.1f} cm, x {c[:, 0].min() * 100:.1f}..{c[:, 0].max() * 100:.1f}; "
          f"distance to the arm median {np.median(dist) * 100:.1f} max {dist.max() * 100:.1f} cm; outermost cuff point is {(o[0] - arm_out) * 100:.1f} cm outside the arm's outer side")
sh = V[(np.abs(V[:, 0]) > 0.20) & (np.abs(V[:, 0]) < 0.26)]
print(f"shoulder line 20-26 cm from the centre: cloth top at {sh[:, 2].max() * 100:.1f} cm; body top there {B[(np.abs(B[:, 0]) > 0.20) & (np.abs(B[:, 0]) < 0.26), 2].max() * 100:.1f} cm; garment half-width at shoulder height (z>1.30) {np.abs(V[V[:, 2] > 1.30, 0]).max() * 100:.1f} cm")
