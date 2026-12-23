"""The hanging arms less far down: the outline's width where the worn photo shows bare arms, and the gap between upper arm and trunk
at the under-arm point.   python drape/exp/arm_apart.py <run> <roll> <job.npz> <worn.npz> <under-arm height, m>
shares and widths are of the garment's length, as in arm_out.py"""
import sys

import numpy as np

sys.path.insert(0, "drape")
import pose_set

run, roll, J, W, under = sys.argv[1], float(sys.argv[2]), np.load(sys.argv[3]), np.load(sys.argv[4]), float(sys.argv[5])
up, down = W["V"][:, 2].max(), np.percentile(W["V"][:, 2], 0.5)
p = pose_set.Poser(run, roll)
low, elbow = p.hanging()
print("the way down now", round(low, 3), "| shares", *(f"{s:.2f}" for s in (0.6, 0.75, 0.9, 1.0)), "| gap at the under-arm, 4 and 8 cm above it")
for t in (low, 0.9, 0.8, 0.7, 0.6):
    V = p.posed(t, elbow)
    wide = [np.ptp(V[np.abs(V[:, 2] - (up - s * (up - down))) < 0.01][:, 0]) / (up - down) for s in (0.6, 0.75, 0.9, 1.0)]
    gaps = []
    for z in (under, under + 0.04, under + 0.08):
        near = np.sort(V[(np.abs(V[:, 2] - z) < 0.012) & (V[:, 0] > 0.05)][:, 0])
        gaps.append(np.diff(near[near > 0.09]).max() * 100 if len(near) else 0)
    print(f"t {t:.2f} arm {39 * (low - t):4.1f} deg out | " + " ".join(f"{w:.3f}" for w in wide) + " | " + " ".join(f"{g:.1f}" for g in gaps) + " cm")
