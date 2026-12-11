"""Pictures side by side at one height, each with a caption. Usage: python drape/side_by_side.py <out.png> <img[:caption]> ..."""
import sys
from PIL import Image, ImageDraw
H = 900; ims = []
for a in sys.argv[2:]:
    p, _, cap = a.partition("::")
    im = Image.open(p).convert("RGB"); im = im.resize((round(im.width * H / im.height), H), Image.LANCZOS)
    ImageDraw.Draw(im).text((8, 6), cap or p, fill=(200, 0, 0)); ims.append(im)
out = Image.new("RGB", (sum(i.width for i in ims) + 6 * (len(ims) - 1), H), "white"); x = 0
for im in ims:
    out.paste(im, (x, 0)); x += im.width + 6
out.save(sys.argv[1]); print("wrote", sys.argv[1])
