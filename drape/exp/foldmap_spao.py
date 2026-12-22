"""foldmap.py for the SPAO tee's worn photo: python drape/exp/foldmap_spao.py <look name> ...
The photo's scale is the tee's own width at the waist, taken from ours (look_sh35); light differs, so the shares are rough."""
import sys

import numpy as np
from PIL import Image

sys.path[:0] = ["drape/exp"]
import foldmap as fm

V = np.load("drape/out_exp/look_sh35/draped.npz")["V"]
at = (V[:, 2] > 1.0) & (V[:, 2] < 1.05) & (abs(V[:, 0]) < 0.26)
s = np.ptp(V[at, 0]) * 100 * fm.PX / 558      # 558 px in the photo
photo = Image.open("products/m7331028/src/02_7331028_17899836434087_big.jpg").convert("RGB").resize((int(1500 * s), int(1800 * s)), Image.LANCZOS)
f = lambda a: int(a * 3 * s)
real = fm.thirds(photo, (f(180), f(232), f(335), f(520)), [(f(288), f(248), f(322), f(266))])
print("photo", [round(float(v[0][0]), 2) for v in real.values()])
for n in sys.argv[1:]:
    q = fm.thirds(Image.open(f"drape/out_exp/look_{n}/view_1.png").convert("RGB").resize((447, 546), Image.LANCZOS), (140, 65, 310, 440), [(262, 108, 308, 124)])
    print(f"{n:6} 0.8-1.6 cm, top middle bottom: " + " ".join(f"{v[0][0]:.2f} ({100 * v[0][0] / real[k][0][0]:.0f} %)" for k, v in q.items()))
