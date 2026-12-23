"""The three poses a garment is put on in, for a body with fit_params2.json (model_body.py): arms out, half way, hanging.
  python drape/pose_set.py <run> <out run> [deg the collarbones turn the shoulders back, ROLL]
Writes <out>_am30, <out> and <out>_down. The turn is shared by collarbone, shoulder and upper arm and the skin is the
model's own. pose_body.py turns one joint and blends the skin by distance: at 38 deg the shoulder stood out like a ball (seen
by the user, 2026-12-22). The forearms hang by FOREARM.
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
import trimesh
from scipy.spatial import cKDTree

# deg, arms hanging. Collarbone and whole (37) are read off one man's worn photo, his outline laid over ours (exp/overlay.py,
# 2026-12-23); with 5 and 39, a guess, the shoulders fell 1 cm lower than his and the arms hung 2.8 cm closer together. 18 for upperarm01, found with the
# shoulders at -12 deg, left the arms 2 cm further apart at the elbows than his with -6; with 20 and FOREARM they are within 1.5 cm from elbow to hand
SHARE = dict(clavicle=1, shoulder01=10, upperarm01=20, upperarm02=8)
POSES = ((-0.8, "_am30"), (0.0, ""), (1.0, "_down"))
# deg, minus is forwards. By the hem: a tee's front hangs higher than its back the further back the shoulders are, 0.6 cm at -12, 1.4 at -6, 2.9 at 0,
# 5.6 at 12; 1.6 on the shop's photos of one man (front and back). -12, read off the shoulder's width in one front photo, lost to -6 by 1 to 5
# (2026-12-23). On one body the difference moved by 0.5 with a slightly other sleeve: the hem alone says some 3 to 10 deg forwards
ROLL = -6.0
# deg off straight down with the arms hanging, outwards and forwards. Bent 15 deg about the axis that opens the elbow quickest, the forearms went 4 outwards
# (his outline narrows below the elbow; 4 to 5 cm too wide at the wrists). Forwards a front photo does not tell: 17 before, 22 keeps the hands off the hips
FOREARM = (1.0, 22.0)
FOLD = 45.0      # deg between neighbouring triangles at the elbow: as sharp as on bodies whose arms hang all the way (35 to 44)
ROOM = 0.008      # m between a hanging arm and the body, for the cloth
UNDER = 0.03      # of the height: so far under the armpit, where arm and side join, the cloth of sleeve and side needs that room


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

    def forearm(self, at, s="L"):
        """deg off straight down, outwards and forwards"""
        x, y, z = at[self.bones.index(f"wrist.{s}")] - at[self.bones.index(f"lowerarm01.{s}")]
        return np.degrees([np.arctan2(x if s == "L" else -x, -z), np.arctan2(-y, -z)])

    def elbow(self, t):
        """the elbow's turn that brings the forearm to FOREARM with the arms t of the way down"""
        e = np.zeros(3)
        for _ in range(12):
            now = self.forearm(self.arms(t, e)[1])
            off = FOREARM - now
            if abs(off).max() < 0.05:
                return e
            by = np.stack([self.forearm(self.arms(t, e + d)[1]) - now for d in np.eye(3) * 2], 1) / 2
            e = e + np.linalg.pinv(by) @ off      # the least turn that does it
        raise SystemExit("the forearm does not come to its place")

    def stood(self, V):
        """on z = 0, the trunk over the middle"""
        return V - np.r_[V[self.lab == 0, :2].mean(0), V[:, 2].min()]

    def posed(self, t, elbow):
        return self.stood(self.arms(t, elbow)[0])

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

    def apart(self, V, z):
        """m between the trunk and the arms beside it, cut level at z of the height; None where they are one outline"""
        cut = trimesh.Trimesh(V, self.F, process=False).section([0, 0, 1], [0, 0, V[:, 2].min() + z * np.ptp(V[:, 2])])
        rings = sorted((np.asarray(c)[:, :2] for c in cut.discrete), key=lambda c: c[:, 0].min() + c[:, 0].max())      # from left to right
        w = np.linspace(0, 1, 8, endpoint=False)[:, None, None]      # filled: the corners alone lie up to 1.4 mm further apart
        rings = [((1 - w) * c[:-1] + w * c[1:]).reshape(-1, 2) for c in rings]
        if len(rings) < 3:
            return None
        # the arms are the outermost two: breasts cut as outlines of their own were taken for them by their width (code review, 2026-12-23)
        left, right, trunk = rings[0], rings[-1], np.concatenate(rings[1:-1])
        if left[:, 0].mean() > trunk[:, 0].min() or right[:, 0].mean() < trunk[:, 0].max():
            return None
        return min(cKDTree(trunk).query(a)[0].min() for a in (left, right))

    def pit(self):
        """share of the height where arm and side join, the arms half way down"""
        V = self.posed(0.0, np.zeros(3))      # the elbow is far below
        return next(z for z in np.arange(0.80, 0.62, -0.005) if self.apart(V, z) is not None)

    def beside(self, V, pit):
        """m between the upper arms and the sides, from the elbow to UNDER the armpit. room() ends at the elbow: a man of 170 cm
        and 80 kg pressed his arms to his chest (0.4 to 3 mm over 12 cm) and the solver found no way for the sleeve (2026-12-23)"""
        return min(self.apart(V, z) or 0.0 for z in np.linspace(0.62, pit - UNDER, 24))      # 7 mm apart, the last one at its end

    def free(self, t, elbow, pit):
        """whether the arms, t of the way down, leave ROOM"""
        V = self.posed(t, elbow)
        return min(self.room(V), self.beside(V, pit)) >= ROOM

    def lowest(self, elbow, pit):
        """the lowest turn that leaves ROOM"""
        if self.free(1.0, elbow, pit):
            return 1.0
        lo, hi = 0.0, 1.0      # from 0.3 on, a woman of 160 cm and 84 kg was refused: her arms have the room at 0.1 (code review, 2026-12-23)
        if not self.free(lo, elbow, pit):
            raise SystemExit("no room between arms and body")
        for _ in range(6):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.free(mid, elbow, pit) else (lo, mid)
        return lo

    def fold(self, t, elbow):
        """deg, the sharpest between two neighbouring triangles of the arm's skin round the elbow"""
        V, at = self.arms(t, elbow)
        skin = trimesh.Trimesh(V, self.F, process=False)
        near = np.isin(self.lab, [2, 3]) & (np.linalg.norm(V - at[self.bones.index("lowerarm01.L")], axis=1) < 0.12)      # not the trunk beside it
        return np.degrees(skin.face_adjacency_angles[near[skin.face_adjacency_edges].all(1)].max())

    def aimed(self, t):
        """the elbow aimed with the arms t of the way down, or as little lower as keeps its skin from folding. Aimed where a heavy man's arms
        stop, at 0.2 to 0.4, it lay flat on itself, and its folds were taken for the trunk: he was refused (code review, 2026-12-23)"""
        most = max(FOLD, self.fold(t, self.elbow(1.0)))
        for aim in np.r_[np.arange(t, 1.0, 0.1), 1.0]:
            if self.fold(t, elbow := self.elbow(aim)) <= most:
                return elbow

    def hanging(self):
        """(how far down the arms hang, the elbow's turn). The forearm is aimed where the arms stop: aimed at arms all the way down, those of a man of 78 kg
        swung 12 deg out (code review, 2026-12-23)"""
        pit, elbow = self.pit(), self.elbow(1.0)
        first = t = self.lowest(elbow, pit)
        for _ in range(3):
            if self.free(t, turn := self.aimed(t), pit):
                return t, turn
            t = self.lowest(turn, pit) if self.free(0.0, turn, pit) else 0.0
        return first, elbow


def main(run, out, roll=ROLL):
    p = Poser(run, float(roll))
    off = abs(p.stood(p.turned({})[0]) - p.stood(p.V)).max()
    if off > 0.001:
        raise SystemExit(f"{run} is not the body its parameters give ({off * 100:.1f} cm off): made again it would lose what was changed, use pose_body.py")
    down, elbow = p.hanging()      # the elbow the same in all three
    for t, tail in POSES:
        t = down if t > 0 else t
        os.makedirs(out + tail, exist_ok=True)
        np.savez(f"{out}{tail}/fitted.npz", V=p.posed(t, elbow), F=p.F, lab=p.lab)
        shutil.copy(f"{run}/fit_params2.json", out + tail)
        print(f"{out}{tail}: {t:.2f} of the way down")


if __name__ == "__main__":
    main(*sys.argv[1:])
