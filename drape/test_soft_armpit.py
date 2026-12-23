"""python drape/test_soft_armpit.py [seed]   soft_armpit.pressed on bodies of random shape, smoothed as smooth_body.py does:
(1) a broad man and a slim one, arms hanging: where arm and side were 2 to 9 mm apart, they are 7.5 mm apart after, three quarters of ROOM, on every level
    but the last two under the join: in those 1.7 cm the roof the two make is narrow, and pressed in full there faces turned over (31 bodies, 2026-12-23);
(2) no point goes further than half of ROOM, and only skin of arm and trunk between AT; hands by the hips stay (his arms are let down to them);
(3) no face turns over, and no edge that was flat (under 15 deg) becomes a crease (over 60);
(4) skin goes through skin in no more places than before (on the broad man 0.6 of them), and in none lower down than before, towards the cloth;
(5) arms held out: nothing moves, not under large soft breasts either.
Each of FAULTS planted in the file's own text must be caught."""
import json
import pathlib
import sys
import tempfile
import types

import numpy as np
import trimesh
from scipy.spatial import cKDTree

import pose_set
import soft_armpit
from smooth_body import full_bust, loop_closed

FAULTS = (("ROOM = 0.010", "ROOM = 0.004"), ("-N * miss", "N * miss"), ("AT = (0.60, 0.82)", "AT = (0.0, 1.0)"), ("if not len(bad):", "if True:"),
          ("deep > -0.012", "deep > 0.002"), ("m.face_adjacency_angles > np.radians(FOLD)", "m.face_adjacency_angles > 9"),
          ("(beside < 0.007)", "(beside < 0.0002)"), ("(ROOM - facing(V, N, arm, on)) / 2", "(ROOM - facing(V, N, arm, on)) / 9"),
          ("pairs = pairs[a_arm[pairs[:, 0]] != a_arm[pairs[:, 1]]]", "pass"))
BROAD = dict(gender=0.0, muscle=0.2, weight=0.9, height=0.45)
CREASED = dict(gender=0.0, muscle=0.3, weight=0.8272, height=0.3959)      # model_body.py 170 80 man: held by TILT alone, two edges fold to 63 deg
SLIM = dict(gender=0.0, muscle=0.3, weight=0.3, height=0.5)
BREASTS = dict(gender=1.0, muscle=0.4, weight=0.1, height=0.5, cupsize=1.0, firmness=0.0)


def poser(folder, shape, r):
    ref = np.load("runs/model176a/fitted.npz")
    ph = dict(african=0.0, asian=1.0, caucasian=0.0, age=2 / 3, cupsize=0.5, firmness=0.5, proportions=0.5) | shape
    if shape is not CREASED:
        ph["height"] += r.uniform(-0.05, 0.05)
        ph["weight"] += r.uniform(-0.04, 0.04)
    with open(f"{folder}/fit_params2.json", "w") as f:
        json.dump({"phenotypes": ph, "local_changes": {}}, f)
    np.savez(f"{folder}/fitted.npz", V=ref["V"], F=ref["F"], lab=ref["lab"])
    return pose_set.Poser(folder)


def smooth(p, V):
    V, F, E = loop_closed(V, p.F)
    return full_bust(V, F)[0], F, np.r_[p.lab, p.lab[E[:, 0]]]


def bodies(seed):
    """(name, V, F, labels, gap by level or None when the arms are held out)"""
    r = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as d:
        p = poser(d, BROAD, r)
        t, elbow = p.hanging()
        got = [("hanging", *smooth(p, p.posed(t, elbow))), ("lower", *smooth(p, p.posed(t + 0.15, elbow)))]
        for name, shape in (("slim", SLIM), ("170 cm 80 kg", CREASED)):
            p = poser(d, shape, r)
            got.append((name, *smooth(p, p.posed(*p.hanging()))))
        p = poser(d, BREASTS, r)
        got.append(("held out", *smooth(p, p.posed(-0.8, elbow))))
    return got


def gaps(V, F):
    at = types.SimpleNamespace(F=F)
    return [pose_set.Poser.apart(at, V, z) for z in np.arange(0.66, 0.80, 0.005)]      # up past the join, where apart gives None


def through(V, F, near):
    """the faces, of those with a point in `near`, that go through another they share no point with"""
    f = np.nonzero(near[F].any(1))[0]
    if not len(f):
        return f
    T = V[F[f]]
    c = T.mean(1)
    p = cKDTree(c).query_pairs(2 * np.linalg.norm(T - c[:, None], axis=2).max(), output_type="ndarray")
    p = p[~(F[f[p[:, 0]]][:, :, None] == F[f[p[:, 1]]][:, None]).any((1, 2))]
    hit = np.zeros(len(p), bool)
    for A, B in ((T[p[:, 0]], T[p[:, 1]]), (T[p[:, 1]], T[p[:, 0]])):      # does an edge of A go through B?
        e, g = B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]
        for i in range(3):
            d, s = A[:, (i + 1) % 3] - A[:, i], A[:, i] - B[:, 0]
            h, k = np.cross(d, g), np.cross(s, e)
            det = (e * h).sum(1)
            det = np.where(abs(det) > 1e-16, det, np.inf)
            u, v, t = (s * h).sum(1) / det, (d * k).sum(1) / det, (g * k).sum(1) / det
            hit |= (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1) & np.isfinite(det)
    return f[p[hit]]


def wrong(m, name, V, F, lab):
    W = m.pressed(V, F, np.isin(lab, [2, 3]))
    far = np.linalg.norm(W - V, axis=1)
    if name == "held out":
        return f"arms held out, and skin moved by {far.max() * 1000:.1f} mm" if far.max() > 0 else None
    if far.max() > 0.005 + 1e-9:
        return f"{name}: moved by {far.max() * 1000:.1f} mm"
    z = (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2])
    away = (z < 0.58) | (z > 0.84) | np.isin(lab, [1, 4, 5])
    if far[away].max() > 0.0002:
        return f"{name}: skin away from the armpit moved by {far[away].max() * 1000:.1f} mm"
    a, b = (np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]) for X in (V, W))
    if n := int(((a * b).sum(1) < 0).sum()):
        return f"{name}: {n} faces turned over"
    a, b = (np.degrees(trimesh.Trimesh(X, F, process=False).face_adjacency_angles) for X in (V, W))
    if n := int(((a < 15) & (b > 60)).sum()):
        return f"{name}: {n} new creases"
    near = np.zeros(len(V), bool)
    near[np.unique(F[(far > 0)[F].any(1)])] = True
    a, b = through(V, F, near), through(W, F, near)
    if len(b) > (1 if name == "slim" else 0.6) * len(a):
        return f"{name}: {len(b)} crossings, {len(a)} before"
    if len(b) and (low := W[F[b], 2].min() - V[F[a], 2].min()) < -0.002:
        return f"{name}: skin through skin {-low * 1000:.0f} mm lower than before"
    pairs = [p for p in zip(gaps(V, F), gaps(W, F)) if p[0] is not None]
    for g, h in pairs[:-2]:
        if 0.002 <= g < 0.009 and (h or 0) < 0.0075:
            return f"{name}: {g * 1000:.1f} mm apart before, {(h or 0) * 1000:.1f} after"
    return None


def main(seed):
    B = bodies(seed)
    levels = [[g for g in gaps(b[1], b[2]) if g is not None][:-2] for b in B if b[0] != "held out"]
    tight = [g for row in levels for g in row if 0.002 <= g < 0.009]
    assert tight, "no body is tight under the arm: nothing tested"
    for b in B:
        if e := wrong(soft_armpit, *b):
            sys.exit(f"seed {seed}: {e}")
    text = pathlib.Path(soft_armpit.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS:
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        exec(text.replace(a, b), m.__dict__)
        e = next((e for x in B if (e := wrong(m, *x))), None)
        if not e:
            sys.exit(f"a planted fault went unseen: {a} -> {b}")
        print("caught:", b, "|", e, flush=True)
    print(f"seed {seed}: ok, {len(tight)} tight levels")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
