"""Does an image-AI result keep our simulated fit? Compares the jeans' front width at fixed heights in the AI image
with our simulation's garment mask (the garment rendered magenta, ai_mask/front.png).
Usage: python drape/ai_fit_check.py <out dir> <gemini screen capture.jpg> <label>
The capture is a screenshot of Gemini's large-image viewer; the picture's box is found from its light background."""
import sys, json
import numpy as np
from PIL import Image
out, cap, label = sys.argv[1:4]
c = np.asarray(Image.open(cap).convert('RGB')).astype(int)
lit = c.min(2) > 150                                  # the light grey picture on the viewer's dark background
rows = np.nonzero(lit.mean(1) > 0.2)[0]; cols = np.nonzero(lit.mean(0) > 0.3)[0]
box = (cols.min() + 3, rows.min() + 3, cols.max() - 2, rows.max() - 2)   # inset: the viewer's dark frame must not count as jeans
assert abs((box[3] - box[1]) / (box[2] - box[0]) - 1.2) < 0.03, f"picture box {box} is not 5:6"
s = Image.open(cap).convert('RGB').crop(box).resize((1000, 1200), Image.LANCZOS)
s.save(f'{out}/ai/{label}.png')
m = Image.open(f'{out}/ai_mask/front.png').convert('RGB').crop((134, 470, 634, 1070)).resize((1000, 1200), Image.LANCZOS)
a = np.asarray(m).astype(int); g = np.asarray(s).astype(int)
ma = (a[:, :, 0] > a[:, :, 1] + 50) & (a[:, :, 2] > a[:, :, 1] + 50)
# the AI's jeans: darker than the light grey background and not skin or brown shoe (both red over blue); a blue-only
# test missed the near-grey shadow lines along the side seams and read the hip 2 cm narrow
mg = (g.sum(2) < 480) & ~(g[:, :, 0] > g[:, :, 2] + 10)
ra = np.nonzero(ma.sum(1) > 40)[0]; ppc = (ra.max() - ra.min()) / (100.9 - 3.8)   # band top 100.9, lowest hem 3.8 (den_y2)
H = (95, 90, 85, 80, 75, 70, 60, 50, 40, 30, 20, 12, 8); D = []
for h in H:
    y = int(ra.min() + (100.9 - h) * ppc); ca = np.nonzero(ma[y])[0]; cg = np.nonzero(mg[y])[0]
    D.append(round(float((cg.max() - cg.min() - ca.max() + ca.min()) / ppc), 1))
# shape check: width differences minus the run's own median (a uniform offset is the mask's edge shadow and the crop
# scale, about +0.9 cm, the same at every height); a run that bends the shape by more than GATE cm anywhere is rejected
GATE = 1.0
rel = np.array(D) - np.median(D)
r = dict(label=label, heights=H, width_diff=D, shape_diff=[round(float(x), 1) for x in rel],
         shape_worst=round(float(np.abs(rel).max()), 1), keep=bool(np.abs(rel).max() <= GATE), hip_80_90=round(float(np.mean(D[1:4])), 1),
         leg_mean_abs=round(float(np.mean(np.abs(D[4:]))), 1), iou=round(float((ma & mg).sum() / (ma | mg).sum()), 3))
print(json.dumps(r, ensure_ascii=False))
open(f'{out}/ai/fit_runs.jsonl', 'a').write(json.dumps(r) + '\n')
