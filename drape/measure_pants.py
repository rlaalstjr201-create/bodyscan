"""Measurements of draped trousers on a body (cm): where the waistband sits, how far the crotch hangs below the body's,
how much of the hem lies on the floor, and how wide the legs are at the knee and the hem (front view, one leg).
Usage: python drape/measure_pants.py <draped.npz> <body fitted.npz> [<name>]
  The crotch is the lowest point of the seams joining the left and right halves (needs <name> for drape/<name>.json and
  box_mesh.npz beside draped.npz); without them, the lowest garment point near the middle above the knees.
"""
import sys, os, json
import numpy as np
G = np.load(sys.argv[1]); V = G["V"]; B = np.load(sys.argv[2])["V"]
H = B[:, 2].max(); waist_z, crotch_z = B[4090, 2], B[4356, 2]          # Anny vertex ids, as prep_panels.py uses
top = V[:, 2].max()
bx = os.path.join(os.path.dirname(sys.argv[1]), "box_mesh.npz")
if len(sys.argv) > 3 and os.path.exists(bx):
    M = np.load(bx); names = list(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[3] + ".json")))["panels"])
    side = np.array([n[-1] for n in names])[M["pid"]]; sw = M["sew"]
    cs = sw[side[sw[:, 0]] != side[sw[:, 1]]].ravel()          # seams across the middle: the crotch seams
    cro = V[cs, 2].min()
else:
    mid = V[(np.abs(V[:, 0]) < 0.025) & (V[:, 2] > 0.3 * H)]
    cro = mid[:, 2].min() if len(mid) else np.nan
print(f"waistband top {top * 100:.1f} cm ({(top - waist_z) * 100:+.1f} from the body's waist), crotch {cro * 100:.1f} cm "
      f"({(cro - crotch_z) * 100:+.1f} from the body's crotch)")
for sd, sg in (("left", 1), ("right", -1)):
    L = V[sg * V[:, 0] > 0.0]
    low = L[:, 2].min(); floor = (L[:, 2] < 0.015).mean() * 100
    knee = L[np.abs(L[:, 2] - 0.28 * H) < 0.01]; hem = L[L[:, 2] < low + 0.03]
    print(f"{sd} leg: lowest {low * 100:.1f} cm, {floor:.1f}% of its points within 1.5 cm of the floor; width at the knee "
          f"{np.ptp(knee[:, 0]) * 100:.1f} x {np.ptp(knee[:, 1]) * 100:.1f} cm, at the hem {np.ptp(hem[:, 0]) * 100:.1f} x {np.ptp(hem[:, 1]) * 100:.1f} cm")
