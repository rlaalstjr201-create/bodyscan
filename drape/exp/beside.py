"""The worn photos (front, back) above, an experiment's front, back and side below. python beside.py <out.png> <look name> [...]"""
import sys

from PIL import Image

b = "products/m6120599/scenes/04_202604081340016853881472069d5dc21a7559_s0"
rows = [[Image.open(b + f"{i}.png").convert("RGB").crop((190, 180, 770, 889)).resize((900, 1100)) for i in (0, 2)]]
for n in sys.argv[2:]:
    rows.append([Image.open(f"drape/out_exp/look_{n}/view_{i}.png").convert("RGB") for i in (1, 3, 2)])
o = Image.new("RGB", (2700, 1100 * len(rows)), "white")
for r, row in enumerate(rows):
    for i, x in enumerate(row):
        o.paste(x, (900 * i, 1100 * r))
o.resize((1800, int(733 * len(rows)))).save(sys.argv[1])
