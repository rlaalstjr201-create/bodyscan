"""Our dressed figure's outline and shoulder seam over the worn photo, seen through a camera like the shop's: laid on by neck and hem.
python drape/exp/overlay.py <photo> <middle x> <neck y> <hem y> <job.npz> <worn.npz> <out.png> [camera height m] [distance m] [turned, deg: how far
the man has turned to his right; the neck is then laid on, the hem only for the scale]"""
import sys

import numpy as np
from PIL import Image, ImageDraw

photo = Image.open(sys.argv[1]).convert("RGB")
mid, top, hem = map(float, sys.argv[2:5])
J, W = np.load(sys.argv[5]), np.load(sys.argv[6])
high, far = (float(a) for a in (sys.argv[8:10] if len(sys.argv) > 9 else (1.0, 4.0)))
V, B = W["V"], W["body"]
turn = np.radians(float(sys.argv[10]) if len(sys.argv) > 10 else 0)
V, B = (np.c_[X[:, 0] * np.cos(turn) - X[:, 1] * np.sin(turn), X[:, 0] * np.sin(turn) + X[:, 1] * np.cos(turn), X[:, 2]] for X in (V, B))
see = lambda X: np.c_[X[:, 0], X[:, 2] - high] * (far / (far + X[:, 1]))[:, None]      # the front is -y
P, Q = see(V), see(B)
front = V[:, 1] < np.median(V[:, 1])
seam = np.unique(J["sew"])
neck = P[seam][np.abs(P[seam][:, 0]) < 0.12][:, 1].max()
low = np.percentile(P[front][:, 1], 0.7)
k = (hem - top) / (neck - low)
to = lambda p: np.c_[mid + p[:, 0] * k, top + (neck - p[:, 1]) * k]
zoom = 2
im = photo.resize((photo.width * zoom, photo.height * zoom))
d = ImageDraw.Draw(im)
for X, colour in ((Q, (200, 90, 0)), (P, (220, 0, 60))):
    p = to(X)
    for y in range(int(top) - 30, int(hem) + 130, 1):
        row = p[np.abs(p[:, 1] - y) < 1.2][:, 0]
        for x in ((row.min(), row.max()) if len(row) > 3 else ()):
            d.ellipse([x * zoom - 1.5, y * zoom - 1.5, x * zoom + 1.5, y * zoom + 1.5], fill=colour)
for x, y in to(P[seam])[(V[seam][:, 1] < 0.02)]:
    d.point([x * zoom, y * zoom], fill=(0, 0, 200))
print(f"{k:.1f} points a metre; garment {neck - low:.3f} m from neck to hem as seen")
x0, y0 = int(mid - 210) * zoom, int(top - 40) * zoom
im.crop((x0, y0, x0 + 420 * zoom, int(hem + 130) * zoom)).save(sys.argv[7])
