"""pose_set.py: python drape/test_pose_set.py [seed]     a body of random shape, a random roll, through main() and its files:
(1) arms out, half way, hanging, in that order: the upper arm's angle to straight down over 55, 25 to 55, under 10 deg (under 25 on a
    broad body, or one whose arms stop at the hips or 8 to 11 mm from the side); the elbow as bent
    in all three (4), and the forearm 1 deg outwards and 22 forwards of straight down in the hanging one, wherever its arm stopped (3 by the skin, 1 by the joints),
    by the least turn there is; no bone of the arm longer or shorter (2 mm);
(2) feet on 0, trunk over the middle, points, triangles and parts in the order they were, as much a mirror of itself (2 mm);
(3) legs and head as they were (3 mm: the skin of the neck follows the collarbone by 1, more with the roll: 12 at the neck);
(4) the shoulder's line goes down with the arm, 10 deg or more from arms out to hanging, 6 where they stop early (one joint alone: it stays up like a ball);
(5) no hand, forearm or upper arm, up to 0.03 of the height under the armpit, in the body or within 7 mm of its surface, on a body whose hips are in the way too; the roll turns the shoulders forwards by what was asked (2 deg);
(7) the man of the shop photo SHARE and FOREARM were read off: his arms' outer width, elbow to hand, within 0.9 cm on average;
(6) a body that is not what its parameters give is refused and nothing written.
Each of FAULTS planted in the file's own text must be caught."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types

import numpy as np
import trimesh
from scipy.spatial import cKDTree

import pose_set

FAULTS = (("dict(clavicle=1, shoulder01=10, upperarm01=20, upperarm02=8)", "dict(clavicle=0, shoulder01=0, upperarm01=39, upperarm02=0)"),
          ('(-0.8, "_am30"), (0.0, ""), (1.0, "_down")', '(1.0, "_am30"), (0.0, ""), (-0.8, "_down")'), ("FOREARM = (1.0, 22.0)", "FOREARM = (5.0, 17.0)"), ("ROLL = -6.0", "ROLL = 0.0"),
          ("V[:, 2].min()]", "0.5]"), ("t * SHARE[\"clavicle\"], self.roll)", "t * SHARE[\"clavicle\"], 5 * self.roll)"), ("upperarm01=20", "upperarm01=2"), ("upperarm01=20", "upperarm01=18"),
          ("self.free(t, turn := self.aimed(t), pit)", "self.free(t, turn := elbow, pit)"), ("most = max(FOLD, self.fold(t, self.elbow(1.0)))", "most = 999"), ("np.isin(self.lab, [2, 3]) & (np.linalg", "(np.linalg"), ("np.linalg.pinv(by)", "np.diag([1, 9, 9]) @ np.linalg.pinv(by @ np.diag([1, 9, 9]))"),
          ('p["phenotypes"].get(k, 0.0)', "0.5"), ("V=p.posed(t, elbow), F", "V=p.posed(t, elbow)[::-1 if t else 1], F"), ("[v[0], g * v[1], g * v[2]]", "[v[0], v[1], v[2]]"),
          ("ROOM = 0.008", "ROOM = -0.002"), ("self.beside(V, pit)", "9.0"), ("p = Poser(run, float(roll))", "p = Poser(run)"), ("if off > 0.001:", "if off > 100:"),
          ("lo, hi = 0.0, 1.0", "lo, hi = 0.3, 1.0"), ("left, right, trunk = rings[0], rings[-1], np.concatenate(rings[1:-1])",
           "trunk, left, right = sorted(rings, key=lambda c: -np.ptp(c[:, 0]))[:3]"))
OTHERS = ("np.isin(self.lab, [2, 3]) & (np.linalg", "most = max(FOLD, self.fold(t, self.elbow(1.0)))", "lo, hi = 0.0, 1.0", "left, right, trunk = rings[0], rings[-1], np.concatenate(rings[1:-1])")      # these show on the bodies of others()
BROAD = dict(gender=0.0, muscle=0.2, weight=0.9, height=0.45)
HEAVY = dict(gender=1.0, muscle=0.0, weight=0.9968, height=0.4187)      # model_body.py 160 84 woman
BIG = dict(gender=0.0, muscle=0.15, weight=0.97687, height=0.38989)      # model_body.py 170 100 man: his trunk lies within 12 cm of his elbows
BREASTS = dict(gender=1.0, muscle=0.4, weight=0.1, height=0.5, cupsize=1.0, firmness=0.0)


def person(ps, r, d, **more):
    """a run folder as model_body.py leaves it"""
    ref = np.load("runs/model176a/fitted.npz")
    ph = dict(gender=float(r.integers(2)), african=0.0, asian=1.0, caucasian=0.0, age=2 / 3, cupsize=0.5, firmness=0.5,
              muscle=r.uniform(0.3, 0.5), proportions=0.5, weight=r.uniform(0.3, 0.5), height=r.uniform(0.3, 0.7)) | more
    os.makedirs(d)
    with open(f"{d}/fit_params2.json", "w") as f:
        json.dump({"phenotypes": {k: float(v) for k, v in ph.items()}, "local_changes": {}}, f)
    np.savez(f"{d}/fitted.npz", V=ref["V"], F=ref["F"], lab=ref["lab"])
    p = pose_set.Poser(d)
    V, at = p.turned({})
    np.savez(f"{d}/fitted.npz", V=V - np.r_[V[ref["lab"] == 0, :2].mean(0), V[:, 2].min()], F=ref["F"], lab=ref["lab"])
    return p, at


def slope(V, F, x0, x1):
    """deg the top of the shoulder falls from x0 to x1 (m from the middle), the skin filled with points"""
    w = np.random.default_rng(0).dirichlet((1, 1, 1), 12)
    P = np.einsum("kj,fjd->fkd", w, V[F]).reshape(-1, 3)
    P = P[P[:, 2] > V[:, 2].max() * 0.6]
    a, b = (P[abs(P[:, 0] - x) < 0.005][:, 2].max() for x in (x0, x1))
    return np.degrees(np.arctan((a - b) / (x1 - x0)))


def gap(V, F, lab, top):
    """mm from the points of hand, forearm and upper arm, under `top` of the height, to the nearest triangle of trunk and legs; below 0 when the body's solid angle holds one"""
    import trimesh
    z = V[:, 2] / V[:, 2].max()
    arm = V[np.isin(lab, [2, 3]) & (z > 0.3) & (z < top)]
    if len(arm) < 61:      # held out: the forearm is above the hips
        return 99.0
    T = trimesh.Trimesh(V, F[np.isin(lab[F], [0, 4, 5]).all(1)], process=False)
    d, _ = cKDTree(V[np.isin(lab, [0, 4, 5])]).query(arm)
    arm = arm[d < max(np.sort(d)[60], 0.02)]      # the nearest ones
    turns = np.zeros(len(arm))
    for i, x in enumerate(arm):
        a, b, c = (T.triangles[:, k] - x for k in range(3))
        la, lb, lc = (np.linalg.norm(q, axis=1) for q in (a, b, c))
        top = np.einsum("ij,ij->i", a, np.cross(b, c))
        turns[i] = 2 * np.arctan2(top, la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb).sum() / (4 * np.pi)
    near = trimesh.proximity.closest_point_naive(T, arm)[1]
    return float(np.where(abs(turns) > 0.5, -near, near).min() * 1000)


def joints(p, V, at0, V0):
    """where each arm joint of a posed skin is: carried by the skin nearest round it (rigid fit of 60 points)"""
    got = {}
    for b in ("upperarm01", "lowerarm01", "wrist"):
        for s in "LR":
            j = at0[p.bones.index(f"{b}.{s}")]
            k = cKDTree(V0).query(j, 60)[1]
            A, B = V0[k] - V0[k].mean(0), V[k] - V[k].mean(0)
            u, _, w = np.linalg.svd(A.T @ B)
            R = (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ w))]) @ w)
            got[b + s] = (j - V0[k].mean(0)) @ R + V[k].mean(0)
    return got


def down(j, s):
    a = j["lowerarm01" + s] - j["upperarm01" + s]
    return np.degrees(np.arccos(-a[2] / np.linalg.norm(a)))


def hangs(elbow, wrist):
    """deg off straight down, away from the middle and to the toes' side"""
    x, y, z = wrist - elbow
    return np.degrees(np.arctan2([x * np.sign(elbow[0]), -y], -z))


def least(q, t):
    """whether another turn of the elbow, a smaller one, puts the forearm in the same place"""
    e = np.asarray(q.elbow(t), float)
    way = lambda x: hangs(*(q.arms(t, x)[1][q.bones.index(f"{n}.L")] for n in ("lowerarm01", "wrist")))
    by = np.stack([way(e + d) - way(e - d) for d in np.eye(3)], 1)
    free = np.linalg.svd(by)[2][2]      # along it the forearm only turns about itself
    return abs(e @ free) < 3


def like_photo(m):
    """m6120599's man, 182 cm, in the shop's front photo, seen as in exp/overlay.py: cm between the outsides of his arms, so many cm under the neck"""
    his = {34: 45.3, 37: 45.9, 40: 46.7, 43: 46.8, 46: 47.3, 49: 47.1, 52: 46.5, 55: 45.8, 58: 45.3, 61: 45.2}
    q = m.Poser("runs/model182n", m.ROLL)
    V = q.posed(*q.hanging())
    P = np.c_[V[:, 0], V[:, 2] - 1.0] * (4.0 / (4.0 + V[:, 1]))[:, None]
    ours = [np.ptp(P[abs(0.557 - P[:, 1] - cm / 100) < 0.008][:, 0]) * 100 for cm in his]
    off = np.array(ours) - list(his.values())
    return None if abs(off).mean() < 0.9 else f"the arms' outer width is off the photo's by {off.round(1)} cm"


def bend(j, s):
    a, b = j["lowerarm01" + s] - j["upperarm01" + s], j["wrist" + s] - j["lowerarm01" + s]
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def turned_by(p, V, at0, V0):
    """deg the line from collarbone to shoulder has turned about the upright, by the skin"""
    mid = at0[p.bones.index("clavicle.L")]
    a, b = at0[p.bones.index("upperarm01.L")], joints(p, V, at0, V0)["upperarm01L"]
    move = V - V0
    c = mid + np.median(move[p.lab == 0], 0)
    return np.degrees(np.arctan2(*(b - c)[1::-1]) - np.arctan2(*(a - mid)[1::-1]))


def look(p, at0, d, roll, broad):
    """what is wrong with the three files, or None"""
    with np.load(f"{d}/fitted.npz") as B:
        V0, F, lab = B["V"], B["F"], B["lab"]
    at0 = at0 + (V0 - p.turned({})[0]).mean(0)
    far, twin = cKDTree(V0).query(V0 * [-1, 1, 1])
    assert far.max() < 0.002, "the body is no mirror of itself to begin with"
    falls, early = [], False
    bent = []
    for tail, lo, hi in (("_am30", 55, 100), ("", 25, 55), ("_down", 0, 25 if broad else 10)):
        with np.load(f"{d}_p{tail}/fitted.npz") as B:
            V, same = B["V"], np.array_equal(B["F"], F) and np.array_equal(B["lab"], lab)
        if not same or not os.path.exists(f"{d}_p{tail}/fit_params2.json"):
            return f"{tail}: other triangles or parts, or no parameters"
        if abs(V[:, 2].min()) > 1e-6 or abs(V[lab == 0, :2].mean(0)).max() > 1e-6:
            return f"{tail}: it does not stand on the middle of the floor"
        still = np.isin(lab, [4, 5]) & (V0[:, 2] > 0.1)
        for part, limit in ((still, 0.003), (lab == 1, 0.003 if roll == 0 else 0.012)):
            q = (V - V0)[part]
            if np.linalg.norm(q - np.median(q, 0), axis=1).max() > limit:
                return f"{tail}: legs or head moved by {np.linalg.norm(q - np.median(q, 0), axis=1).max() * 1000:.0f} mm"
        if np.linalg.norm(V[twin] * [-1, 1, 1] - V, axis=1).max() > 0.002:
            return f"{tail}: left and right differ"
        j, j0 = joints(p, V, at0, V0), joints(p, V0, at0, V0)
        if tail == "_down" and p.beside(V, p.pit()) < pose_set.ROOM + 0.003:
            hi, early = 25, True      # the arm lies as near to the side as cloth allows
        for s in "LR":
            if not lo <= down(j, s) <= hi:
                return f"{tail}: the upper arm hangs {down(j, s):.0f} deg off straight down"
            bent.append(bend(j, s))
            if np.ptp(bent) > 4:
                return f"{tail}: elbow bent {bent[-1]:.0f} deg, {bent[0]:.0f} with the arms out"
            if tail == "_down" and max(abs(hangs(j["lowerarm01" + s], j["wrist" + s]) - [1, 22])) > 3:
                return f"forearm {s} hangs {hangs(j['lowerarm01' + s], j['wrist' + s]).round(1)} deg off straight down"
        falls.append(slope(V, F, *(at0[p.bones.index("upperarm01.L")][0] - [0.04, 0.0])))
        if (n := gap(V, F, lab, p.pit() - 0.03)) < 7:
            return f"{tail}: {n:.1f} mm between arms and body"
        if abs(turned_by(p, V, at0, V0) - roll) > 4:
            return f"{tail}: a roll of {roll:.0f} turned the shoulders by {turned_by(p, V, at0, V0):.0f}"
    if falls[2] - falls[0] < (6 if early else 10) and not broad:
        return f"the shoulder stays up like a ball: {falls[2] - falls[0]:.0f} deg"


def tried(ps, seed, broad=False):
    r = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as t:
        d, roll = f"{t}/b", -12.0 if broad else -6.0
        p, at0 = person(ps, r, d, **(BROAD if broad else {}))
        with contextlib.redirect_stdout(io.StringIO()):
            ps.main(d, d + "_p", *([roll] if broad else []))      # left out, it is ROLL: -6, by the shop's photos
        if e := look(p, at0, d, roll, broad):
            return ("broad: " if broad else "") + e
        q = ps.Poser(d, -10.0)
        joint = lambda x, b: x[q.bones.index(b)]
        for turn in (0.6, 1.0):      # so far arms come down
            at = q.arms(turn, q.elbow(turn))[1]
            if not least(q, turn):
                return f"{turn}: the elbow turns further than it need"
            for s in "LR":
                a, b, c = (joint(at, f"{n}.{s}") for n in ("upperarm01", "lowerarm01", "wrist"))
                if max(abs(hangs(b, c) - [1, 22])) > 1:
                    return f"{turn}: forearm {s} hangs {hangs(b, c).round(1)} deg off straight down"
                a0, b0, c0 = (joint(at0, f"{n}.{s}") for n in ("upperarm01", "lowerarm01", "wrist"))
                if max(abs(np.linalg.norm(b - a) - np.linalg.norm(b0 - a0)), abs(np.linalg.norm(c - b) - np.linalg.norm(c0 - b0))) > 0.002:
                    return "a bone changed its length"
        a, b = (joint(at0, f"{n}.L") for n in ("clavicle", "upperarm01"))
        c, e = (joint(q.arms(0.0)[1], f"{n}.L") for n in ("clavicle", "upperarm01"))
        x = np.degrees(np.arctan2(*(e - c)[1::-1]) - np.arctan2(*(b - a)[1::-1]))
        if abs(x + 10) > 2:
            return f"a roll of -10 turned the collarbone by {x:.1f} deg"
        B = dict(np.load(f"{d}/fitted.npz"))
        B["V"][B["lab"] == 4, 0] += 0.03
        np.savez(f"{d}/fitted.npz", **B)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ps.main(d, d + "_other")
            return "a body its parameters do not give was made again"
        except SystemExit:
            return "refused, but written" if os.path.exists(d + "_other") else None


def others(m):
    """two bodies model_body.py's own never are, or only at the edge: a heavy one has a hanging pose with room beside the trunk, a thin one with large soft breasts hangs its arms nearly all the way"""
    with tempfile.TemporaryDirectory() as t:
        for name, more in (("heavy", HEAVY), ("big", BIG), ("breasts", BREASTS)):
            person(m, np.random.default_rng(0), f"{t}/{name}", **more)
            p = m.Poser(f"{t}/{name}", m.ROLL if name == "big" else 0.0)
            try:
                x, elbow = p.hanging()
            except SystemExit as e:
                return f"{name}: refused, {e}"
            V = p.posed(x, elbow)
            if (d := gap(V, p.F, p.lab, 0.62)) < 7 or not (0.05 < x < 0.5 if name != "breasts" else x * sum(m.SHARE.values()) > 33.3):
                return f"{name}: {x:.2f} of the way down, {d:.1f} mm beside the hips"
            skin = trimesh.Trimesh(V, p.F, process=False)
            near = np.isin(p.lab, [2, 3]) & (abs(V[:, 2] / np.ptp(V[:, 2]) - 0.63) < 0.06)
            if (sharp := np.degrees(skin.face_adjacency_angles[near[skin.face_adjacency_edges].all(1)].max())) > 55:
                return f"{name}: the elbow's skin is folded by {sharp:.0f} deg"
    return None


def main(seed):
    for broad in (False, True):
        if e := tried(pose_set, seed, broad):
            sys.exit(f"seed {seed}: {e}")
    if e := others(pose_set) or like_photo(pose_set):
        sys.exit(e)
    text = pathlib.Path(pose_set.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS[seed % 2::2]:      # half of them with each seed
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        exec(text.replace(a, b), m.__dict__)
        try:
            if a in OTHERS:
                e = others(m)
            elif b == "upperarm01=18":
                e = like_photo(m)
            else:      # these show on the broad body with its roll
                e = tried(m, seed, a.startswith(("ROOM", "p = ", "self.beside", "elbow = ")))
        except (SystemExit, Exception) as x:
            e = str(x) or type(x).__name__
        if not e:
            sys.exit(f"a planted fault went unseen: {a} -> {b}")
        print("caught:", b[:50], "|", e[:90], flush=True)
    print(f"seed {seed}: ok")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
