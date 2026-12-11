"""Front/side/back previews of several runs in one picture. Usage: python drape/preview_strip.py <out.png> <run dir> ..."""
import sys
from PIL import Image, ImageDraw
rows = []
for o in sys.argv[2:]:
    I = [Image.open(f"{o}/{v}.png").convert("RGB") for v in ("front", "side", "back")]
    I = [i.crop((int(i.width * 0.2), int(i.height * 0.08), int(i.width * 0.8), int(i.height * 0.6))).resize((405, 546)) for i in I]
    c = Image.new("RGB", (1215, 546), "white")
    for k, i in enumerate(I):
        c.paste(i, (405 * k, 0))
    ImageDraw.Draw(c).text((8, 6), o, fill="black"); rows.append(c)
out = Image.new("RGB", (1215, 546 * len(rows)), "white")
for k, r in enumerate(rows):
    out.paste(r, (0, 546 * k))
out.save(sys.argv[1])
