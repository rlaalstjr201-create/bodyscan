"""Stand-in body for the model in a product photo: an Anny body of a given height and bust, no video needed.
The shop gives only the model's height; the bust is an assumption (written to proxy.json so it stays visible).
Height phenotype is solved for the height, weight phenotype for the bust; everything else is Anny's middle.
Usage: python drape/make_proxy_body.py <any fitted run dir (for F, lab)> <out_run_dir> <height_cm> <bust_cm> man|woman
By height and weight, which is what a shop writes: model_body.py.
Writes <out_run_dir>/fitted.npz (V, F, lab), fit_params2.json (phenotypes; lets pose_body.py lower the arms), proxy.json.
"""
import sys, os, json
import numpy as np, torch, anny
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT]
import garment_fit as GF
from model_body import GENDER

ref, out, H, BUST, SEX = sys.argv[1], sys.argv[2], float(sys.argv[3]) / 100, float(sys.argv[4]) / 100, sys.argv[5]      # asked for: it was the woman for everyone (2026-12-22)
d = np.load(os.path.join(ref, "fitted.npz")); F, lab = d["F"], d["lab"]
model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
bones = list(model.bone_labels); phl = list(model.phenotype_labels); lcl = list(model.local_change_labels)
PH = {"gender": GENDER[SEX], "african": 1 / 3, "asian": 1 / 3, "caucasian": 1 / 3, "age": 2 / 3, "cupsize": 0.5, "firmness": 0.5,
      "muscle": 0.5, "proportions": 0.5, "weight": 0.5, "height": 0.5}


def body(ph):
    t = torch.zeros(len(phl))
    for k, v in ph.items():
        t[phl.index(k)] = v
    with torch.no_grad():
        o = model(pose_parameters=torch.eye(4).repeat(1, len(bones), 1, 1), phenotype_kwargs=t[None],
                  local_changes_kwargs=torch.zeros(1, len(lcl)))
    R = o["rest_vertices"][0].numpy().astype(float)
    return R - np.r_[R[lab == 0, :2].mean(0), R[:, 2].min()]


def solve(key, target, fn):
    lo, hi = 0.0, 1.0
    for _ in range(18):
        PH[key] = (lo + hi) / 2
        if fn(body(PH)) < target:
            lo = PH[key]
        else:
            hi = PH[key]


height = lambda V: V[:, 2].max()
bust = lambda V: GF.body_dims(V, F, lab)["bust"]
for _ in range(3):                      # weight changes height a little, so alternate
    solve("height", H, height)
    solve("weight", BUST, bust)
solve("height", H, height)
V = body(PH); B = GF.body_dims(V, F, lab)
os.makedirs(out, exist_ok=True)
np.savez(os.path.join(out, "fitted.npz"), V=V, F=F, lab=lab)
json.dump({"phenotypes": PH, "local_changes": {}}, open(os.path.join(out, "fit_params2.json"), "w"), indent=1)
dims = {k: round(float(B[k]) * 100, 1) for k in ("height", "bust", "waist", "hip", "arm")}
json.dump({"asked": {"height_cm": H * 100, "bust_cm": BUST * 100}, "got_cm": dims, "phenotypes": PH,
           "note": "bust is assumed, not from the shop"}, open(os.path.join(out, "proxy.json"), "w"), indent=1, ensure_ascii=False)
print("proxy body", dims, "phenotypes", {k: round(v, 3) for k, v in PH.items()})
