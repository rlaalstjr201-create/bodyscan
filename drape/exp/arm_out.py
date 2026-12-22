"""How far apart the arms hang: the outline's width at heights below the collar, as shares of the garment's length, in a worn photo on a
plain ground and in our dressed figure (no perspective).   python drape/exp/arm_out.py <photo.png> <top y> <hem y> <job.npz> <worn.npz>
top: the garment's upper edge at the neck, hem: its lower edge, both in the photo's points."""
import sys

import numpy as np
from PIL import Image

photo, top, hem = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float), float(sys.argv[2]), float(sys.argv[3])
J, W = np.load(sys.argv[4]), np.load(sys.argv[5])
V, B = W["V"], W["body"]
up, down = V[:, 2].max(), np.percentile(V[:, 2], 0.5)
ground = np.median(np.r_[photo[:, 3:12].reshape(-1, 3), photo[:, -12:-3].reshape(-1, 3)], 0)
apart = np.abs(photo - np.median(photo[:, 3:12], 1)[:, None]).max(2) > 26
print("share  photo  ours   (width / garment length)")
for s in np.arange(0.05, 1.2, 0.05):
    y = int(top + s * (hem - top))
    row = np.flatnonzero(apart[y - 1:y + 2].all(0))
    z = up - s * (up - down)
    near = np.r_[V[np.abs(V[:, 2] - z) < 0.006], B[np.abs(B[:, 2] - z) < 0.006]]
    print(f"{s:4.2f}  {np.ptp(row) / (hem - top):.3f}  {np.ptp(near[:, 0]) / (up - down):.3f}")
