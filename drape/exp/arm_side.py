"""Where the arms hang seen three quarters from the front: bodies of several upper-arm turns over the shop's photo, laid on by the
shoulders' height and the neck.   python drape/exp/arm_side.py <run> <roll> <photo> <middle x> <neck y> <points a metre> <man's neck z, m> <turned deg> <out.png> <back deg> ...
(PYTHONPATH=".pylib;drape")"""
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "drape")
import pose_set

run, roll, photo, mid, top, k, neck, turn, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], *map(float, sys.argv[4:9]), sys.argv[9]
p = pose_set.Poser(run, roll)
plain = p.turned
a = np.radians(turn)
ims = []
for back in map(float, sys.argv[10:]):
    p.turned = lambda t, back=back: plain({**t, "upperarm01": (back, *t["upperarm01"][1:])} if "upperarm01" in t else t)
    V = p.posed(p.lowest(1.0))
    X = np.c_[V[:, 0] * np.cos(a) - V[:, 1] * np.sin(a), V[:, 0] * np.sin(a) + V[:, 1] * np.cos(a), V[:, 2]]
    s = 4 / (4 + X[:, 1])
    x, y = mid + X[:, 0] * s * k, top + ((neck - 1) - (X[:, 2] - 1) * s) * k
    im = Image.open(photo).convert("RGB")
    im = im.resize((im.width * 2, im.height * 2))
    d = ImageDraw.Draw(im)
    arm = np.isin(p.lab[p.F], [2, 3]).all(1)
    n = np.cross(X[p.F[:, 1]] - X[p.F[:, 0]], X[p.F[:, 2]] - X[p.F[:, 0]])
    edge = {}
    for f, facing in zip(p.F, n[:, 1] < 0):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge.setdefault((min(f[i], f[j]), max(f[i], f[j])), []).append((facing, p.lab[f[i]] in (2, 3)))
    for (i, j), v in edge.items():
        if len(v) == 2 and v[0][0] != v[1][0]:      # the outline: one side seen, the other not
            d.line([2 * x[i], 2 * y[i], 2 * x[j], 2 * y[j]], fill=(230, 0, 60) if v[0][1] else (200, 120, 0), width=3)
    im = im.crop((int(2 * mid) - 400, int(2 * top) - 80, int(2 * mid) + 420, int(2 * top) + 1250))
    ImageDraw.Draw(im).text((10, 10), f"back {back:g} deg", fill="black")
    ims.append(im)
o = Image.new("RGB", (sum(i.width for i in ims), ims[0].height))
for n, i in enumerate(ims):
    o.paste(i, (n * i.width, 0))
o.resize((o.width // 2, o.height // 2)).save(out)
