"""Does an image-AI result keep our simulated fit, for a top worn over trousers? Compares each garment's width, row by
row, in the AI image with our simulation's garment mask (top rendered magenta, trousers blue: <out>/ai_mask/front.png),
over the same crop that was sent to the AI (<out>/ai/shape_front.png, CROP below).
Usage: [AI_TOP=yellow|burgundy] [VIEW=front|back|az90|az270] python drape/ai_fit_check_outfit.py <out dir> <Gemini large-viewer capture.jpg> <label> [<top cm> <lowest cm>]
Widths are in cm (scale from the body's height in the mask crop: PX_PER_CM). A run is kept when, for each garment,
95% of its outline lies within GATE of the AI's outline and the other way round (outline_cm). Row widths minus their
median are printed too, but no longer decide: a row where a sleeve ends in one picture and not the other reads 20 cm."""
import sys, os, json
import numpy as np
from PIL import Image
out, cap, label = sys.argv[1:4]
CROP = (170, 290, 730, 1250)                          # the box cut from the 900x1400 render for the AI
GATE = 1.0
c = np.asarray(Image.open(cap).convert('RGB')).astype(int)
lit = c.min(2) > 150
rows = np.nonzero(lit.mean(1) > 0.15)[0]; cols = np.nonzero(lit.mean(0) > 0.3)[0]
box = (cols.min() + 3, rows.min() + 3, cols.max() - 2, rows.max() - 2)
W, H = CROP[2] - CROP[0], CROP[3] - CROP[1]
assert abs((box[3] - box[1]) / (box[2] - box[0]) - H / W) < 0.03, f"picture box {box} is not {W}:{H}"
g = np.asarray(Image.open(cap).convert('RGB').crop(box).resize((W, H), Image.LANCZOS)).astype(int)
Image.fromarray(g.astype(np.uint8)).save(f'{out}/ai/{label}.png')
a = np.asarray(Image.open(f'{out}/ai_mask/{os.environ.get("VIEW", "front")}.png').convert('RGB').crop(CROP)).astype(int)
sim = {"top": (a[:, :, 0] > a[:, :, 1] + 50) & (a[:, :, 2] > a[:, :, 1] + 50),
       "bottom": (a[:, :, 2] > a[:, :, 0] + 50) & (a[:, :, 2] > a[:, :, 1] + 50)}
r_, g_, b_ = g[:, :, 0], g[:, :, 1], g[:, :, 2]
TOPS = {"yellow": (r_ > b_ + 25) & (g_ > b_ + 25) & (g_ > 120),       # yellow-green cloth, not skin (skin: r >> g)
        "burgundy": ((r_ > g_ + 25) & (r_ > b_ + 10) & (g.sum(2) < 330)) | (g.sum(2) < 120)}  # dark red knit, not skin
        # (skin is bright); near-black is its shadow between sleeve and body (nothing else in the picture is that dark)
ai = {"top": TOPS[os.environ.get("AI_TOP", "yellow")],
      "bottom": (b_ > r_ + 10) & (g.sum(2) < 420)}                  # indigo denim
# scale from the mask itself: the top's highest row is the tee top (136.4 cm, tee160e) and the trousers' lowest row
# their lowest hem (3.8 cm, den_y2)
# (other outfits: pass the highest and lowest garment heights in cm as the 4th and 5th arguments)
if len(sys.argv) <= 5 and sim["bottom"].sum() <= 500:
    sys.exit("a top alone: give its highest and lowest heights in cm (4th, 5th arguments); 136.4/3.8 is the tee outfit")
Z_TOP, Z_LOW = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (136.4, 3.8)
ys_ = np.nonzero((sim["top"] | sim["bottom"]).any(1))[0]; PX_PER_CM = (ys_.max() - ys_.min()) / (Z_TOP - Z_LOW)
res = dict(label=label)
GARMENTS = [k for k in ("top", "bottom") if sim[k].sum() > 500]          # a top alone has no trousers mask
for k in GARMENTS:
    m, q = sim[k], ai[k]
    ys = np.nonzero(m.sum(1) > 10)[0]; ys = ys[(ys > ys.min() + 8) & (ys < ys.max() - 8)][::12]
    d = []
    for y in ys:
        cm, cq = np.nonzero(m[y])[0], np.nonzero(q[y])[0]
        d.append(float((cq.max() - cq.min()) - (cm.max() - cm.min())) if len(cq) > 5 else np.nan)
    d = np.array(d); rel = d - np.nanmedian(d)
    res[k] = dict(rows=ys.tolist(), width_diff_cm=[round(x / PX_PER_CM, 1) for x in d], shape_cm=[round(x / PX_PER_CM, 1) for x in rel], shape_worst_cm=round(float(np.nanmax(np.abs(rel))) / PX_PER_CM, 1),
                  iou=round(float((m & q).sum() / (m | q).sum()), 3))


def outline_cm(m, q):
    """Distances (cm) from each point of one outline to the nearest point of the other, both ways. Row widths jump
    where a sleeve ends a few px higher in one picture than the other (the whole forearm drops out of that row: a
    false 20+ cm); measured in 2D that is a few px. The outline of a garment is its mask minus the mask shrunk by 1."""
    from scipy.ndimage import binary_erosion, distance_transform_edt, binary_fill_holes
    m, q = binary_fill_holes(m), binary_fill_holes(q)               # outer outline only: highlights and hands leave holes
    em, eq = m & ~binary_erosion(m), q & ~binary_erosion(q)
    if not eq.any():
        return np.array([np.inf]), np.array([np.inf])
    return distance_transform_edt(~eq)[em] / PX_PER_CM, distance_transform_edt(~em)[eq] / PX_PER_CM


for k in GARMENTS:
    from scipy.ndimage import binary_opening
    from scipy.ndimage import binary_dilation
    near = binary_dilation(sim[k], iterations=int(10 * PX_PER_CM))     # AI pixels over 10 cm from our garment (hair,
    d1, d2 = outline_cm(sim[k], binary_opening(ai[k], iterations=2) & near)   # shoes, shadowed skin) are not it
    res[k]["outline_p95_cm"] = round(float(max(np.percentile(d1, 95), np.percentile(d2, 95))), 1)   # each way
    res[k]["outline_max_cm"] = round(float(max(d1.max(), d2.max())), 1)
# kept when 95% of both outlines lie within GATE of the other (the row-width numbers above stay for reading)
res["keep"] = bool(GARMENTS) and all(res[k]["outline_p95_cm"] <= GATE for k in GARMENTS)
print(json.dumps(res))
open(f'{out}/ai/fit_runs.jsonl', 'a').write(json.dumps(res) + chr(10))
# picture for the eye: the AI image with our outlines (top red, trousers cyan)
from scipy.ndimage import binary_erosion
v = g.astype(np.uint8).copy()
for k, col in [(k, c) for k, c in (("top", (255, 0, 0)), ("bottom", (0, 220, 255))) if k in GARMENTS]:
    v[sim[k] & ~binary_erosion(sim[k], iterations=2)] = col
Image.fromarray(v).save(f'{out}/ai/{label}_outline.png')
