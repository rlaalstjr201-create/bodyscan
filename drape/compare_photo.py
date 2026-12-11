# Photo and render side by side at the same scale: each picture is scaled so the person (top of the head to the
# bottom of the shoes, found as the rows that differ from the background) has the same height, with guide lines
# every 10 cm of body height. For judging fit by eye against the shop's photo of a model of known height.
# Usage: python drape/compare_photo.py <out.png> <height_cm> <photo_or_render.png>...
import sys
import numpy as np
from PIL import Image, ImageDraw

out, H = sys.argv[1], float(sys.argv[2]); files = sys.argv[3:]
PX = 900                                                     # person height in the output, px
ims = []
for f in files:
    a = np.asarray(Image.open(f).convert("RGB")).astype(int)
    bg = np.median(np.r_[a[:8].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)], axis=0)
    diff = np.abs(a - bg).sum(2) > 45
    rows = np.nonzero(diff[:, a.shape[1] // 8: -a.shape[1] // 8].sum(1) > 2)[0]
    y0, y1 = rows.min(), rows.max()
    cols = np.nonzero(diff[y0: y0 + (y1 - y0) // 12].sum(0) > 2)[0]; cx = int(np.median(cols))   # the head
    s = PX / (y1 - y0)
    im = Image.fromarray(a.astype(np.uint8)).resize((int(a.shape[1] * s), int(a.shape[0] * s)))
    top = int(y0 * s); x = int(cx * s); w = 420
    crop = Image.new("RGB", (w, PX + 40), (255, 255, 255))
    crop.paste(im.crop((x - w // 2, top - 20, x + w // 2, top + PX + 20)), (0, 0))
    d = ImageDraw.Draw(crop)
    for k in range(0, int(H) + 1, 10):                       # k cm above the shoe bottom
        y = 20 + PX - k * PX / H
        d.line([(0, y), (w, y)], fill=(255, 0, 0) if k % 50 == 0 else (255, 160, 160), width=1)
        d.text((2, y - 11), str(k), fill=(200, 0, 0))
    ims.append(crop)
o = Image.new("RGB", (sum(i.width + 6 for i in ims), PX + 40), "white"); x = 0
for i in ims:
    o.paste(i, (x, 0)); x += i.width + 6
o.save(out); print("wrote", out)
