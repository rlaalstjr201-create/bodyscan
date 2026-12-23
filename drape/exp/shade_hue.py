"""Does cloth in shade keep its hue? python drape/exp/shade_hue.py <picture>=<x0,y0,x1,y1> ...   Plain cloth only, linear light, blurred over 3 px.
How each channel follows the brightness (slope of the logs, least squares and by the medians of ten steps of brightness), and the sRGB colour in the darkest, middle and lightest tenth"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

for a in sys.argv[1:]:
    f, r = a.split("=")
    im = np.asarray(Image.open(f).convert("RGB").crop([int(float(v)) for v in r.split(",")]), float)
    s = np.stack([gaussian_filter(im[..., c], 3) for c in range(3)], 2).reshape(-1, 3)
    lin = np.where(s <= 10.31, s / 3294.6, ((s / 255 + 0.055) / 1.055) ** 2.4)
    l = np.log(lin @ [0.2126, 0.7152, 0.0722])
    q = np.quantile(l, np.linspace(0, 1, 11))
    step = np.clip(np.searchsorted(q, l) - 1, 0, 9)
    mid = np.array([np.median(np.log(np.maximum(lin[step == i], 1e-5)), 0) for i in range(10)])
    at = np.array([np.median(l[step == i]) for i in range(10)])
    print(f[-46:], "range of light x%.2f" % np.exp(q[9] - q[1]))
    print("   slopes", [round(np.polyfit(l, np.log(np.maximum(lin[:, c], 1e-5)), 1)[0], 2) for c in range(3)], "by steps", [round(np.polyfit(at, mid[:, c], 1)[0], 2) for c in range(3)])
    print("   dark, middle, light", *[np.median(s[step == i], 0).round().astype(int) for i in (0, 5, 9)])
