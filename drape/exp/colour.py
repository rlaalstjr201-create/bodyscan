"""The plain cloth's colour in a picture, CIE Lab: the median of the points near the picture's commonest coloured tone.
python drape/exp/colour.py <picture>[@x0,y0,x1,y1] ..."""
import sys

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

for a in sys.argv[1:]:
    f, _, box = a.partition("@")
    im = Image.open(f).convert("RGB")
    if box:
        im = im.crop(tuple(int(x) for x in box.split(",")))
    L = rgb2lab(np.asarray(im)).reshape(-1, 3)
    p = np.percentile(L[:, 0], [10, 50, 90]).round(1)
    m = np.median(L, 0)
    print(f"{f.split('/')[-1][:40]:42} L {m[0]:.1f} a {m[1]:.1f} b {m[2]:.1f}   hue {np.degrees(np.arctan2(m[2], m[1])) % 360:.0f} chroma {np.hypot(*m[1:]):.1f}   L 10/50/90 {p}")
