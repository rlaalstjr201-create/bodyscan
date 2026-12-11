"""Texture for a tee with a front print, for drape/export_viewer.py (look "tex=<png>;<uv npz>").
The print is set again in a font at the size and place measured on the product's flat-lay photo (the photo's own
print is ~140 px wide: blurry when enlarged). Measured on products/finca_tee/flat.png (총장 62 = 5.47 px/cm):
six lines of cream text, 25.2 x 15.5 cm, top 16.8 cm below the shoulder line (high point by the neck), centred.
The texture covers the front panels' pattern space (UV: x across, y up, the centre front at x = 0); every other
panel samples a plain corner of it.
Usage: python drape/tee_print.py <box_mesh.npz> <front panel ids, e.g. 1,4> <out prefix>   -> <prefix>.png, <prefix>_uv.npz"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

box, fronts, pre = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
M = np.load(box); UV = M["UV"]; front = np.isin(M["pid"], fronts)

BASE = (200, 214, 227)                 # tee colour, median of the flat photo (sRGB)
INK = (236, 231, 204)                  # cream print, the brightest text pixels (the median is mixed with the tee)
LINES = ["DREAM SIZE : 2XXXL", "100% COTTON", "MADE WITH LOVE", "WASH COLD", "DO NOT OVERTHINK", "COLLECTION NO.사랑"]
W_CM, H_CM, TOP_CM = 25.2, 15.5, 16.8
PX = 40                                # px per cm in the texture

u0, u1 = UV[front, 0].min() - 0.01, UV[front, 0].max() + 0.01
v0, v1 = UV[front, 1].min() - 0.01, UV[front, 1].max() + 0.01
w, h = int((u1 - u0) * 100 * PX), int((v1 - v0) * 100 * PX)
img = Image.new("RGB", (w, h), BASE)

# set the block at a large size, then scale it to the measured 25.2 x 15.5 cm
latin = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 200); hangul = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 200)
def runs(s):
    out, cur, k = [], "", None
    for ch in s:
        kk = "h" if "\uac00" <= ch <= "\ud7a3" else "l"
        if kk != k and cur:
            out.append((cur, k)); cur = ""
        cur += ch; k = kk
    return out + [(cur, k)]
lw = [sum(ImageDraw.Draw(img).textlength(t, font=hangul if k == "h" else latin) for t, k in runs(s)) for s in LINES]
pitch = 240; blk = Image.new("L", (int(max(lw)) + 20, pitch * len(LINES)), 0); d = ImageDraw.Draw(blk)
for i, s in enumerate(LINES):
    x = (blk.width - lw[i]) / 2
    for t, k in runs(s):
        f = hangul if k == "h" else latin
        d.text((x, i * pitch + (0 if k == "l" else -28)), t, font=f, fill=255); x += d.textlength(t, font=f)
bb = blk.getbbox(); blk = blk.crop(bb).resize((int(W_CM * PX), int(H_CM * PX)), Image.LANCZOS)
top_v = UV[front, 1].max()                                     # the shoulder line, highest point of the front panels
px_x = int((0.0 - u0) * 100 * PX - blk.width / 2); px_y = int((v1 - top_v) * 100 * PX + TOP_CM * PX)
img.paste(Image.new("RGB", blk.size, INK), (px_x, px_y), blk)
img.save(pre + ".png")

# texture coordinates: front points into the print area (flipY: v = 1 is the image's top row), the rest a plain corner
tuv = np.full((len(UV), 2), 0.01, np.float32)
tuv[front, 0] = (UV[front, 0] - u0) / (u1 - u0); tuv[front, 1] = (UV[front, 1] - v0) / (v1 - v0)
np.savez(pre + "_uv.npz", uv=tuv)
print(f"wrote {pre}.png ({w}x{h}) and {pre}_uv.npz: {front.sum()} front points; print at {px_x},{px_y} size {blk.size}")
