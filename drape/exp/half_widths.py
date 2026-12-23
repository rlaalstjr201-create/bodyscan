"""The garment's outline at each height under the neck, in the worn photo and in ours, cm from the neck's middle, each side.
python drape/exp/half_widths.py <photo> <middle x> <neck y> <hem y> <job.npz> <worn.npz>
Laid on by neck and hem as in overlay.py (camera 1 m high, 4 m away). The background must be pale and even."""
import sys

import numpy as np
from PIL import Image

photo = np.asarray(Image.open(sys.argv[1]).convert("RGB"), float)
mid, top, hem = map(float, sys.argv[2:5])
J, W = np.load(sys.argv[5]), np.load(sys.argv[6])
V = W["V"]
P = np.c_[V[:, 0], V[:, 2] - 1.0] * (4.0 / (4.0 + V[:, 1]))[:, None]
seam = np.unique(J["sew"])
neck = P[seam][np.abs(P[seam][:, 0]) < 0.12][:, 1].max()
low = np.percentile(P[V[:, 1] < np.median(V[:, 1])][:, 1], 0.7)
k = (hem - top) / (neck - low)      # points a metre
own = np.abs(photo - np.median(photo[:20], (0, 1))).max(2) > 25
print("cm under neck   photo left right    ours left right    ours wider by, left right")
for cm in range(2, 21, 2):
    row = np.flatnonzero(own[int(round(top + cm / 100 * k))])
    a = np.array([mid - row.min(), row.max() - mid]) / k * 100
    x = P[np.abs(neck - P[:, 1] - cm / 100) < 0.004][:, 0] * 100
    b = np.array([-x.min(), x.max()])
    print(f"{cm:8} {a[0]:12.1f} {a[1]:6.1f} {b[0]:12.1f} {b[1]:6.1f} {b[0] - a[0]:14.1f} {b[1] - a[1]:6.1f}   mean {(b - a).mean():5.1f}")
