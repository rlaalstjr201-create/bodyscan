"""Fine grain and soft shading of plain cloth, photo against our page: python drape/exp/surface.py <width of the tee in cm> <picture>=<x0,y0,x1,y1>,<tee width px> ...
Every picture is brought to 10 px/cm. For each plain patch: mean colour, and the rms of the brightness in % of its mean in bands of 0.2-0.4, 0.4-0.8, 0.8-1.6, 1.6-3.2, 3.2-6.4 cm."""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

cm = float(sys.argv[1])
print(f"{'':44}{'mean colour':>16}" + "".join(f"{b:>9}" for b in ("0.2-0.4", "0.4-0.8", "0.8-1.6", "1.6-3.2", "3.2-6.4")) + "   rows/columns (0.2-0.8)")
for a in sys.argv[2:]:
    f, r = a.split("=")
    x0, y0, x1, y1, w = (float(v) for v in r.split(","))
    im = Image.open(f).convert("RGB").crop((int(x0), int(y0), int(x1), int(y1)))
    k = 10 * cm / w
    im = np.asarray(im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS), float)
    g = im.mean(2)
    b = [gaussian_filter(g, 10 * s / 4) for s in (0.2, 0.4, 0.8, 1.6, 3.2, 6.4)]
    rms = [(p - q).std() / g.mean() * 100 for p, q in zip(b, b[1:])]
    d = b[0] - b[2]
    lines = d.mean(1).std() / max(d.mean(0).std(), 1e-9)
    print(f"{f[-42:]:44}{str(im.mean((0, 1)).round().astype(int)):>16}" + "".join(f"{v:9.2f}" for v in rms) + f"{lines:9.1f}   ({w / cm:.1f} px/cm)")
