"""A made-up body for the model in a product photo, from what the shop writes under it: height, weight, man or woman.
Anny (Korean: asian 1); its height and weight settings are solved for the two numbers, weight = volume x 1.01 kg/l.
  python drape/model_body.py <out run> <height cm> <weight kg> man|woman [muscle 0..1, 0.3]
Writes <out run>/fitted.npz (V, F, lab), fit_params2.json (for pose_set.py) and proxy.json (what was asked, what came out).
In Anny gender 0 is the man and 1 the woman (anny_inverter.py). make_proxy_body.py had 1 for everyone, and men's tees were
worked out on a bust, which spread them like a tent (2026-12-22)."""
import json
import os
import sys

import anny
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
import garment_fit as GF

GENDER = {"man": 0.0, "woman": 1.0}
REF = os.path.join(os.path.dirname(HERE), "runs/model176a/fitted.npz")      # Anny's triangles and the parts they belong to
KG_PER_M3 = 1010


class Body:
    def __init__(self, sex, muscle=0.3):
        d = np.load(REF)
        self.F, self.lab = d["F"], d["lab"]
        self.model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
        self.ph = dict(gender=GENDER[sex], african=0.0, asian=1.0, caucasian=0.0, age=2 / 3, cupsize=0.5, firmness=0.5,
                       muscle=muscle, proportions=0.5, weight=0.4, height=0.5)

    def stood(self, R):
        """on z = 0, the trunk over the middle"""
        return R - np.r_[R[self.lab == 0, :2].mean(0), R[:, 2].min()]

    def skinned(self):
        """the body as pose_set.py and the garment have it, no joint turned: the skinning moves the skin by up to 3 cm"""
        m = self.model
        t = torch.tensor([[self.ph[k] for k in m.phenotype_labels]])
        with torch.no_grad():
            o = m(pose_parameters=torch.eye(4).repeat(1, len(m.bone_labels), 1, 1), phenotype_kwargs=t,
                  local_changes_kwargs=torch.zeros(1, len(m.local_change_labels)))
        return self.stood(o["vertices"][0].numpy().astype(float))

    def points(self):
        """before the skinning, which is nine tenths of the time: for the search only"""
        m = self.model
        with torch.no_grad():
            c = m.get_phenotype_blendshape_coefficients(**{k: self.ph[k] for k in m.phenotype_labels})
            R = m.get_rest_vertices(c)[0].numpy().astype(float)
        return self.stood(R)

    def kg(self, V):
        a, b, c = (V[self.F[:, i]] for i in range(3))
        return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6) * KG_PER_M3

    def solve(self, key, want, measure, near):
        """the setting between 0 and 1 that measures want, by the line through the two ends of what is left (Illinois)"""
        def off(x):
            self.ph[key] = x
            return measure(self.points()) - want
        lo, hi = 0.0, 1.0
        a, b = off(lo), off(hi)
        if a >= 0 or b <= 0:      # out of reach: the nearer end, and fit() says so
            self.ph[key] = lo if a >= 0 else hi
            return
        side = 0
        for _ in range(12):
            x = float((lo * b - hi * a) / (b - a))
            c = off(x)
            if abs(c) < near:
                return
            if c < 0:
                lo, a, b, side = x, c, b / 2 if side < 0 else b, -1
            else:
                hi, b, a, side = x, c, a / 2 if side > 0 else a, 1

    def nearest(self, height, kg):
        """the skinned body nearest to both, and how far off it is (cm, kg). The two pull on each other, so in turn; what
        the skinning adds is taken off what is searched for"""
        h, w = height, kg
        for _ in range(3):
            for _ in range(2):
                self.solve("height", h, lambda V: V[:, 2].max(), 0.0005)
                self.solve("weight", w, self.kg, 0.05)
            V = self.skinned()
            off = V[:, 2].max() - height, self.kg(V) - kg
            if abs(off[0]) < 0.001 and abs(off[1]) < 0.1:
                break
            h, w = h - off[0], w - off[1]
        return V, (off[0] * 100, off[1])

    def fit(self, height, kg):
        """metres, kilograms. Where the assumed muscle allows no such weight, another is taken; what Anny has not is refused"""
        first = self.ph["muscle"]
        V, off = self.nearest(height, kg)
        best = off
        for m in (first / 2, 0.0, 1.0):      # less of it reaches both lighter and heavier bodies (170 cm, woman: 75 kg at 0.3, 95 at 0)
            if max(map(abs, off)) <= 0.5:
                break
            self.ph["muscle"] = m
            V, off = self.nearest(height, kg)
            best = min(best, off, key=lambda o: max(map(abs, o)))
        if not max(map(abs, off)) <= 0.5:      # nan too
            raise SystemExit(f"Anny has no body of {height * 100:.0f} cm and {kg:.0f} kg: the nearest is off by {best[0]:.1f} cm and {best[1]:.1f} kg")
        return V


def main(out, height, kg, sex, muscle=0.3):
    if not (np.isfinite(float(height)) and np.isfinite(float(kg))):
        raise SystemExit("height in cm and weight in kg, two numbers")
    b = Body(sex, float(muscle))
    V = b.fit(float(height) / 100, float(kg))
    got = {k: round(float(v) * 100, 1) for k, v in GF.body_dims(V, b.F, b.lab).items() if np.isscalar(v)}
    os.makedirs(out, exist_ok=True)      # nothing is written before all of it is known
    np.savez(f"{out}/fitted.npz", V=V, F=b.F, lab=b.lab)
    with open(f"{out}/fit_params2.json", "w") as f:
        json.dump({"phenotypes": b.ph, "local_changes": {}}, f, indent=1)
    with open(f"{out}/proxy.json", "w") as f:
        json.dump({"asked": {"height_cm": float(height), "kg": float(kg), "sex": sex}, "got_cm": got, "kg": round(b.kg(V), 1),
                   "phenotypes": b.ph, "note": "muscle is assumed, not from the shop"}, f, indent=1)
    print(sex, round(b.kg(V), 1), "kg, muscle", b.ph["muscle"], got)


if __name__ == "__main__":
    main(*sys.argv[1:])
