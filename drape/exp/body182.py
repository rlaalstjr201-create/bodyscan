"""A man's body for the photo's model: height and weight as the shop gives them (weight = volume x 1.01 kg/l), Anny.
python body182.py <out_run_dir> <height cm> <weight kg> <gender 0..1> <muscle>"""
import json
import os
import sys

import anny
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE))]
import garment_fit as GF

out, H, KG, SEX, MUSCLE = sys.argv[1], float(sys.argv[2]) / 100, *map(float, sys.argv[3:6])
d = np.load("runs/model176a/fitted.npz")
F, lab = d["F"], d["lab"]
model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
nb, phl, nl = len(model.bone_labels), list(model.phenotype_labels), len(model.local_change_labels)
PH = dict(gender=SEX, african=0.0, asian=1.0, caucasian=0.0, age=2 / 3, cupsize=0.5, firmness=0.5, muscle=MUSCLE,
          proportions=0.5, weight=0.4, height=0.5)


def body(ph):
    t = torch.tensor([[ph.get(k, 0.0) for k in phl]])
    with torch.no_grad():
        R = model(pose_parameters=torch.eye(4).repeat(1, nb, 1, 1), phenotype_kwargs=t,
                  local_changes_kwargs=torch.zeros(1, nl))["rest_vertices"][0].numpy().astype(float)
    return R - np.r_[R[lab == 0, :2].mean(0), R[:, 2].min()]


def kg(V):
    a, b, c = (V[F[:, i]] for i in range(3))
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6) * 1010


def solve(key, want, fn):
    lo, hi = 0.0, 1.0
    for _ in range(16):
        PH[key] = (lo + hi) / 2
        lo, hi = (PH[key], hi) if fn(body(PH)) < want else (lo, PH[key])


for _ in range(3):
    solve("height", H, lambda V: V[:, 2].max())
    solve("weight", KG, kg)
V = body(PH)
B = GF.body_dims(V, F, lab)
os.makedirs(out, exist_ok=True)
np.savez(f"{out}/fitted.npz", V=V, F=F, lab=lab)
json.dump({"phenotypes": PH, "local_changes": {}}, open(f"{out}/fit_params2.json", "w"), indent=1)
got = {k: round(float(v) * 100, 1) for k, v in B.items() if np.isscalar(v)}
print(SEX, "kg", round(kg(V), 1), got, {k: round(PH[k], 3) for k in ("height", "weight")})
