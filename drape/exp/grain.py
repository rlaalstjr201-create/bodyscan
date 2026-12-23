"""The cloth's own grain (threads, uneven yarn) in the product's flat photo, our texture and our picture, all brought to one scale:
  python drape/exp/grain.py <picture> <points a cm> <x0 y0 x1 y1> [<picture> <points a cm> <box> ...]
For each: the light's unevenness in % of its brightness at widths of 0.6-1.2, 1.2-2.5, 2.5-5 mm, brought to the coarsest picture's scale first."""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

A = sys.argv[1:]
sets = [(A[k], float(A[k + 1]), [int(v) for v in A[k + 2:k + 6]]) for k in range(0, len(A), 6)]
low = min(s[1] for s in sets)
for f, ppc, box in sets:
    im = Image.open(f).convert("RGB").crop(box)
    for tag, to in (("own scale", ppc), (f"at {low:.1f}/cm", low)):
        i = im if to == ppc else im.resize([max(1, round(n * to / ppc)) for n in im.size], Image.LANCZOS)
        lum = np.asarray(i, float) @ [0.2126, 0.7152, 0.0722]
        out = []
        for a, b in ((0.06, 0.12), (0.12, 0.25), (0.25, 0.5)):
            d = gaussian_filter(lum, a * to / 4) - gaussian_filter(lum, b * to / 4)
            out.append(100 * d.std() / lum.mean() if b * to > 1 else float("nan"))
        print(f"{f[-34:]:35}{tag:12}", "  ".join(f"{v:.2f}" for v in out))
