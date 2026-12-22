"""The three poses a garment is put on in, for a body with fit_params2.json (model_body.py): arms out, half way, hanging.
  python drape/pose_set.py <run> <out run> [deg the collarbones turn the shoulders, 0; -12 stood nearest the shop's man]
Writes <out>_am30, <out> and <out>_down. The turn is shared by collarbone, shoulder and upper arm and the skin is the
model's own. pose_body.py turns one joint and blends the skin by distance: at 38 deg the shoulder stood out like a ball (seen
by the user, 2026-12-22). The elbows are bent 15 deg, as pose_body.py's ELBOW.
The arms hang only as far down as leaves ROOM to hips and thighs: on a broader man the hands went 2 cm into them. Only for a
body that is what its parameters give: a scanned or re-posed one is refused, pose_body.py keeps those (code review, 2026-12-22)."""
import json
import os
import shutil
import sys

import anny
import numpy as np
import roma
import torch
from scipy.spatial import cKDTree

# deg, arms hanging. Collarbone and whole (37) are read off one man's worn photo, his outline laid over ours (exp/overlay.py,
# 2026-12-23); with 5 and 39, a guess, the shoulders fell 1 cm lower than his and the arms hung 2.8 cm closer together
SHARE = dict(clavicle=1, shoulder01=10, upperarm01=18, upperarm02=8)
POSES = ((-0.8, "_am30"), (0.0, ""), (1.0, "_down"))
ELBOW = 15
ROOM = 0.008      # m between a hanging arm and the body, for the cloth


class Poser:
    def __init__(self, run, roll=0.0):
        d = np.load(f"{run}/fitted.npz")
        self.run, self.roll, self.V, self.F, self.lab = run, roll, d["V"], d["F"], d["lab"]
        self.model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
        self.bones = list(self.model.bone_labels)
        with open(f"{run}/fit_params2.json") as f:
            p = json.load(f)
        self.ph = torch.tensor([[p["phenotypes"].get(k, 0.0) for k in self.model.phenotype_labels]])
        self.lc = torch.tensor([[p.get("local_changes", {}).get(k, 0.0) for k in self.model.local_change_labels]])

    def turned(self, turns):
        """turns: {bone without side: rotation vector, deg, of the left one}; the right one mirrored. (skin, joints)"""
        M = torch.eye(4).repeat(1, len(self.bones), 1, 1)
        for b, v in turns.items():
            for s, g in (("L", 1), ("R", -1)):      # mirrored: x stays, y and z change sign
                r = torch.tensor(np.radians([[v[0], g * v[1], g * v[2]]]), dtype=torch.float32)
                M[0, self.bones.index(f"{b}.{s}"), :3, :3] = roma.rotvec_to_rotmat(r)[0]
        with torch.no_grad():
            o = self.model(pose_parameters=M, phenotype_kwargs=self.ph, local_changes_kwargs=self.lc)
        return o["vertices"][0].numpy().astype(float), o["bone_poses"][0].numpy()[:, :3, 3].astype(float)

    def arms(self, t, elbow=(0, 0, 0)):
        turns = {b: (0, t * a, 0) for b, a in SHARE.items()} | {"lowerarm01": elbow}
        turns["clavicle"] = (0, t * SHARE["clavicle"], self.roll)
        return self.turned(turns)

    def bend(self, at, s="L"):
        """deg between upper arm and forearm"""
        a, e, w = (at[self.bones.index(f"{n}.{s}")] for n in ("upperarm01", "lowerarm01", "wrist"))
        c = (e - a) @ (w - e) / np.linalg.norm(e - a) / np.linalg.norm(w - e)
        return float(np.degrees(np.arccos(c)))

    def elbow(self, t):
        """the turn that opens the elbow, about the axis that opens it quickest, to ELBOW"""
        one = np.eye(3) * 5
        g = np.array([self.bend(self.arms(t, x)[1]) - self.bend(self.arms(t, -x)[1]) for x in one])
        g /= -np.linalg.norm(g)
        x = 0.0
        for _ in range(12):
            off = self.bend(self.arms(t, x * g)[1]) - ELBOW
            if abs(off) < 0.05:
                return x * g
            x += off      # a degree opens it by nearly a degree
        raise SystemExit("the elbow does not come to its bend")

    def stood(self, V):
        """on z = 0, the trunk over the middle"""
        return V - np.r_[V[self.lab == 0, :2].mean(0), V[:, 2].min()]

    def posed(self, t, elbow=None):
        return self.stood(self.arms(t, self.elbow(t) if elbow is None else elbow)[0])

    def room(self, V):
        """m between the forearms and hands and the body beside them, below 0 inside it: between the surfaces, filled with
        points, as the skin's own points lie further apart than ROOM (code review, 2026-12-22: 4 mm where they said 9)"""
        w = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4
        z = V[self.F].mean(1)[:, 2] / np.ptp(V[:, 2])
        arms = np.isin(self.lab[self.F], [2, 3]).all(1)
        a = V[self.F[arms & (z > 0.3) & (z < 0.62)]]      # a few points of the feet are labelled arm
        b = V[self.F[np.isin(self.lab[self.F], [0, 4, 5]).all(1) & (z > 0.25) & (z < 0.68)]]
        n = np.repeat(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), len(w), 0)
        A, B = (np.einsum("kj,fjd->fkd", w, t).reshape(-1, 3) for t in (a, b))
        far, k = cKDTree(B).query(A)
        return float(np.where(((A - B[k]) * n[k]).sum(1) < 0, -far, far).min())

    def lowest(self, t):
        """the lowest turn up to t that leaves ROOM"""
        elbow = self.elbow(t)      # nearly the same at every turn
        if self.room(self.posed(t, elbow)) >= ROOM:
            return t
        lo, hi = 0.3, t
        if self.room(self.posed(lo, elbow)) < ROOM:
            raise SystemExit("no room between arms and body")
        for _ in range(5):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.room(self.posed(mid, elbow)) >= ROOM else (lo, mid)
        return lo


def main(run, out, roll=0.0):
    p = Poser(run, float(roll))
    off = abs(p.stood(p.turned({})[0]) - p.stood(p.V)).max()
    if off > 0.001:
        raise SystemExit(f"{run} is not the body its parameters give ({off * 100:.1f} cm off): made again it would lose what was changed, use pose_body.py")
    for t, tail in POSES:
        t = p.lowest(t) if t > 0 else t
        os.makedirs(out + tail, exist_ok=True)
        np.savez(f"{out}{tail}/fitted.npz", V=p.posed(t), F=p.F, lab=p.lab)
        shutil.copy(f"{run}/fit_params2.json", out + tail)
        print(f"{out}{tail}: {t:.2f} of the way down")


if __name__ == "__main__":
    main(*sys.argv[1:])
