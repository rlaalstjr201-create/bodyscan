"""How narrow the narrowest of a print's dots looks, width over height: python drape/exp/dots.py <picture> x0 y0 x1 y1
(the box round the dots, as shares of the picture). 1 is a round dot seen from the front; a fold that hides half of one gives 0.3."""
import sys
import numpy as np
from PIL import Image
from scipy import ndimage

im = np.asarray(Image.open(sys.argv[1]).convert("L"), float)
h, w = im.shape
x0, y0, x1, y1 = (float(v) for v in sys.argv[2:6])
box = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
dark = box < np.median(box) - 25
label, n = ndimage.label(dark)
got = [(s[1].stop - s[1].start) / (s[0].stop - s[0].start) for k, s in enumerate(ndimage.find_objects(label)) if (label[s] == k + 1).sum() > 6]
print(len(got), "dots, width/height", np.round(sorted(got), 2).tolist())
