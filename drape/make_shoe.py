"""A wallabee-type moccasin (low suede upper, flat crepe sole) built around each foot of the fitted body.
Not a garment simulation: shoes are stiff, so the shape follows the foot plus wall/toe allowances from the
shop's spec (insole length, sole height). Also prints a size recommendation from the foot length.
Usage: python drape/make_shoe.py <run_dir> <out.npz> [sole_mm]
       python drape/make_shoe.py --clear <shoes.npz> <draped.npz> <out.npz>   (push a draped garment out of the shoes)
Output: V, F, part (0 = upper, 1 = sole) for both shoes; the sole lies below z = 0 (the floor moves down).
"""
import sys, os
import numpy as np

if sys.argv[1] == "--clear":
    S = np.load(sys.argv[2]); G = dict(np.load(sys.argv[3])); P_ = G["V"].copy(); n_ = 0
    FR_ = S["frames"] if "frames" in S.files else [None] * len(S["secs"])
    for sec, fr_ in zip(S["secs"], FR_):
        if fr_ is not None:                      # into the foot's frame (toe along -y), and back after
            c_, s_ = np.cos(-fr_[2]), np.sin(-fr_[2]); Q_ = P_[:, :2] - fr_[:2]
            P_[:, :2] = np.c_[c_ * Q_[:, 0] - s_ * Q_[:, 1], s_ * Q_[:, 0] + c_ * Q_[:, 1]] + fr_[:2]
        ys_, xc_, w_, h_ = (np.interp(P_[:, 1], sec[::-1, 0], sec[::-1, k]) for k in range(4))
        inside_y = (P_[:, 1] < sec[0, 0]) & (P_[:, 1] > sec[-1, 0])
        dx, dz = (P_[:, 0] - xc_) / (w_ + 0.004), np.maximum(P_[:, 2], 0) / (h_ + 0.004)
        r = (np.abs(dx) ** 3.2 + np.abs(dz) ** 3.2) ** (1 / 3.2)
        m = inside_y & (r < 1)
        P_[m, 0] = xc_[m] + dx[m] / np.maximum(r[m], 1e-3) * (w_[m] + 0.004)
        P_[m, 2] = np.maximum(P_[m, 2], 0) / np.maximum(r[m], 1e-3) * (h_[m] + 0.004)
        n_ += int(m.sum())
        if fr_ is not None:
            c_, s_ = np.cos(fr_[2]), np.sin(fr_[2]); Q_ = P_[:, :2] - fr_[:2]
            P_[:, :2] = np.c_[c_ * Q_[:, 0] - s_ * Q_[:, 1], s_ * Q_[:, 0] + c_ * Q_[:, 1]] + fr_[:2]
    G["V"] = P_; np.savez(sys.argv[4], **G); print("pushed out of the shoes:", n_); sys.exit()
run, out = sys.argv[1], sys.argv[2]
SOLE = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.022
d = np.load(os.path.join(run, "fitted.npz")); BV, lab = d["V"], d["lab"]
WALL, TOE_ROOM, HEEL_ROOM, COLLAR = 0.005, 0.012, 0.004, 0.072
# SHOE_STYLE=boot: the leather lace-up ankle boot of the OHESHIO studio photos (2026-12-10): round, high toe box,
# wide welt, a shaft round the ankle up to BOOT_TOP. Trouser hems rest open on it instead of falling to the floor.
BOOT = os.environ.get("SHOE_STYLE", "") == "boot"
# SHOE_STYLE=derby: the low laced work shoe the OHESHIO studio model actually wears (2026-12-10, second look at the
# photos: no shaft, collar under the ankle bone, round toe box ~4.5 cm high, lacing over the instep, dark rubber sole
# with a welt standing out ~7 mm). Parts: 0 upper, 1 sole, 2 welt, 3 laces.
DERBY = os.environ.get("SHOE_STYLE", "") == "derby"
BOOT_TOP = float(os.environ.get("BOOT_TOP", 0.13))
WELT = 0.008 if BOOT else 0.007 if DERBY else 0.004
if BOOT or DERBY:
    TOE_ROOM = 0.02
NS, NA = 48, (40 if os.environ.get("SHOE_STYLE", "") == "derby" else 28)                    # sections along the foot, points around each section


def section_ring(xc, w, h, n=None):
    """Rounded-box arch from the floor on one side, over the top, to the floor on the other side (z >= 0)."""
    n = n or (2.2 if DERBY else 3.2)          # derby: rounder leather over the last
    th = np.linspace(0, np.pi, NA)
    c, s = np.cos(th), np.sin(th)
    x = xc + w * np.sign(c) * np.abs(c) ** (2 / n)
    z = h * np.abs(s) ** (2 / n)
    return np.stack([x, z], 1)


Vs, Fs, parts = [], [], []
SECS = []          # per shoe: (y, xc, w, h) rows, for inside tests (in the foot's frame)
FRAMES = []        # per shoe: pivot x, pivot y, angle: the foot's frame (toe along -y) -> world, rotate by angle


def add(V, F, part):
    off = sum(len(v) for v in Vs)
    Vs.append(V); Fs.append(F + off); parts.append(np.full(len(V), part))


def grid_faces(nr, nc, close=False):
    F = []
    for i in range(nr - 1):
        for j in range(nc - (0 if close else 1)):
            a, b = i * nc + j, i * nc + (j + 1) % nc
            c, e = (i + 1) * nc + j, (i + 1) * nc + (j + 1) % nc
            F += [[a, c, b], [b, c, e]]
    return np.array(F)


BV0 = BV
for part in (4, 5):
    # the foot's own frame: the shoe is built along -y, so a foot turned out is first turned straight, then back
    Q0 = BV0[(lab == part) & (BV0[:, 2] < 0.13)]; f0 = Q0[Q0[:, 2] < 0.04][:, :2]
    c0 = f0.mean(0); ax0 = np.linalg.svd(f0 - c0)[2][0]; t0 = (f0 - c0) @ ax0
    A0 = Q0[np.abs(Q0[:, 2] - 0.08) < 0.01][:, :2].mean(0)
    e1, e2 = c0 + ax0 * t0.max(), c0 + ax0 * t0.min()
    dtoe = e1 - A0 if np.linalg.norm(e1 - A0) > np.linalg.norm(e2 - A0) else e2 - A0
    ANG = np.arctan2(dtoe[0], -dtoe[1])          # world = R(ANG) local about the pivot (toe at -y in local)
    PIV = A0
    def to_local(P, ang=-ANG):
        c_, s_ = np.cos(ang), np.sin(ang); Q_ = P[:, :2] - PIV
        return np.c_[c_ * Q_[:, 0] - s_ * Q_[:, 1] + PIV[0], s_ * Q_[:, 0] + c_ * Q_[:, 1] + PIV[1], P[:, 2:]]
    to_world = lambda P: to_local(P, ANG)
    FRAMES.append([PIV[0], PIV[1], ANG])
    BV = to_local(BV0)
    nV0 = sum(len(v) for v in Vs)
    Q = BV[(lab == part) & (BV[:, 2] < 0.13)]
    f = Q[Q[:, 2] < 0.06]
    yh, yt = f[:, 1].max(), f[:, 1].min()               # heel (back, +y) and toe (front, -y)
    L = yh - yt
    ys = np.linspace(yh + HEEL_ROOM + WALL, yt - TOE_ROOM - WALL, NS)
    secs = []
    for y in ys:
        s_ = Q[np.abs(Q[:, 1] - np.clip(y, yt + 0.004, yh - 0.004)) < 0.007]
        s_ = s_[s_[:, 2] < 0.10]
        xc = (s_[:, 0].min() + s_[:, 0].max()) / 2
        w = (s_[:, 0].max() - s_[:, 0].min()) / 2 + WALL
        h = min(s_[:, 2].max() + WALL, COLLAR)
        secs.append([xc, w, h])
    secs = np.array(secs)
    for k in range(3):                                   # smooth along the foot
        secs[1:-1] = (secs[:-2] + 2 * secs[1:-1] + secs[2:]) / 4
    # round the toe and the heel: the last few cm narrow and drop like a moccasin toe box
    t = (ys - ys[-1]) / (ys[0] - ys[-1])                  # 1 at heel, 0 at toe
    toe = np.clip(np.abs(ys - ys[-1]) / 0.045, 0, 1); heel = np.clip(np.abs(ys - ys[0]) / 0.03, 0, 1)
    secs[:, 1] *= np.sqrt(1 - (1 - toe) ** 2) * 0.75 + 0.25
    secs[:, 1] *= np.sqrt(1 - (1 - heel) ** 2) * 0.55 + 0.45
    if BOOT:                                             # round toe: stays wide and high to the end
        secs[:, 1] = np.maximum(secs[:, 1], secs[:, 1].max() * 0.8 * (1 - (1 - toe) ** 3))
        secs[:, 2] = np.maximum(secs[:, 2], 0.05 + 0.03 * toe) * (np.sqrt(1 - (1 - toe) ** 2) * 0.3 + 0.7)
        secs[:, 2] = np.minimum(secs[:, 2], 0.045 + 0.045 * np.clip((t - 0.3) / 0.4, 0, 1))   # instep slopes to the toe box
    elif DERBY:
        # top line: collar 6.5 cm at the heel (under the ankle bone), lacing over the instep up to 7.5 cm, the toe
        # box 4.5 cm high for its last 6 cm and rounding down only at the tip
        secs[:, 2] = np.clip(secs[:, 2], 0.03, 0.095)
        box = np.clip(np.abs(ys - ys[-1]) / 0.06, 0, 1)                    # 0 at the tip, 1 from 6 cm back
        secs[:, 2] = np.minimum(secs[:, 2], 0.055 + 0.03 * box)
        secs[:, 2] = np.maximum(secs[:, 2], 0.055 * (np.sqrt(1 - (1 - np.clip(np.abs(ys - ys[-1]) / 0.035, 0, 1)) ** 2) * 0.55 + 0.45))
        secs[:, 2] *= np.sqrt(1 - (1 - toe) ** 2) * 0.25 + 0.75
        secs[:, 1] = np.maximum(secs[:, 1], secs[:, 1].max() * 0.86 * (1 - (1 - toe) ** 3))   # round, full toe
        # collar 6.5 cm behind the instep; over the instep the upper follows the foot (lacing closes on it)
        secs[:, 2] = np.where(t > 0.72, np.minimum(secs[:, 2], 0.065), secs[:, 2])
        for k in range(8):                                   # a smooth last, not the toes under it
            secs[1:-1] = (secs[:-2] + 2 * secs[1:-1] + secs[2:]) / 4
        # lacing and tongue: the facings rise over the instep to the throat (t 0.66, where the collar opens), the
        # tongue stands ~10 cm there; a trouser hem rests on it in front (studio photos: hem front ~10-12 cm up)
        # side profile (3/4 studio photo): no flat toe box; the vamp climbs all the way from the toe (~4 cm) to the
        # throat (~9.5 cm), the lacing standing on top of the instep
        r_ = np.clip((t - 0.12) / 0.54, 0, 1); r_ = r_ * r_ * (3 - 2 * r_)
        prof = 0.052 + 0.043 * r_
        secs[:, 2] = np.where(t <= 0.66, np.maximum(np.minimum(secs[:, 2], prof), prof), secs[:, 2])
        # the toe's nose rounds down into the welt over its last 2.5 cm, width and height together (an ellipsoid
        # quarter): narrowing the width alone left a fin standing at the tip
        tipd = np.clip(np.abs(ys - ys[-1]) / 0.025, 0, 1)
        nose = np.sqrt(np.clip(1 - (1 - tipd) ** 2, 0, 1)) * 0.92 + 0.08
        secs[:, 2] *= nose; secs[:, 1] *= nose
        # the toe's height follows its width over the last 5 cm (a toe narrower in plan is also lower)
        tip5 = np.abs(ys - ys[-1]) < 0.05; wref = secs[np.argmin(np.abs(np.abs(ys - ys[-1]) - 0.05)), 1]
        secs[tip5, 2] *= np.clip(secs[tip5, 1] / wref, 0, 1) ** 0.6
        secs[:, 1] *= 0.97                                   # leather over the last, not the wall allowance of a moccasin
    else:
        secs[:, 2] = np.minimum(secs[:, 2], 0.028 + 0.03 * toe)          # low, boxy toe
        secs[:, 2] = np.maximum(secs[:, 2], 0.018)
        secs[:, 2] *= (np.sqrt(1 - (1 - toe) ** 2) * 0.5 + 0.5) * (np.sqrt(1 - (1 - heel) ** 2) * 0.35 + 0.65)
    SECS.append(np.c_[ys, secs])
    # upper
    ys_r, secs_r = ys, secs
    NR = len(ys_r)
    V = []
    for y, (xc, w, h) in zip(ys_r, secs_r):
        r = section_ring(xc, w, h)
        V += [[x, y, z] for x, z in r]
    V = np.array(V)
    F = grid_faces(NR, NA)
    if DERBY:   # the collar opening: no top over the ankle (from the heel to where the lacing starts), the leg goes in
        ring_mid = np.abs(np.arange(NA) - (NA - 1) / 2) < NA * 0.3
        t_r = np.r_[t, np.zeros(NR - NS)]
        op = (t_r[:, None] > 0.66) & (t_r[:, None] < 0.97) & ring_mid[None]
        F = F[~op.ravel()[F].all(1)]
    # close the ends with fans to their centre
    for i0, flip in ((0, False), (NR - 1, True)):
        # derby: the cap's centre stands out past the end ring, so the toe and heel close round (no crease)
        cidx = len(V); V = np.vstack([V, [secs_r[i0, 0], ys_r[i0] + (0.007 if DERBY and i0 == 0 else 0.0), secs_r[i0, 2] * 0.4]])
        ring = np.arange(i0 * NA, (i0 + 1) * NA)
        add_f = [[ring[j], ring[j + 1], cidx] if not flip else [ring[j + 1], ring[j], cidx] for j in range(NA - 1)]
        F = np.vstack([F, add_f])
    add(V, F, 0)
    if BOOT:                                             # shaft: a tube round the ankle, from the instep up
        zs = np.linspace(0.04, BOOT_TOP, 10); legp = BV[(lab == part) | (np.abs(BV[:, 0] - Q[:, 0].mean()) < 0.08)]
        rings = []
        for z in zs:
            sl = legp[np.abs(legp[:, 2] - z) < 0.01]
            sl = sl[np.hypot(sl[:, 0] - Q[:, 0].mean(), sl[:, 1] - yh) < 0.12]
            c = (sl[:, :2].min(0) + sl[:, :2].max(0)) / 2; r = (sl[:, :2].max(0) - sl[:, :2].min(0)) / 2 + WALL + 0.004
            th = np.linspace(0, 2 * np.pi, NA, endpoint=False)
            rings.append(np.c_[c[0] + r[0] * np.cos(th), c[1] + r[1] * np.sin(th), np.full(NA, z)])
        add(np.vstack(rings), grid_faces(len(zs), NA, close=True), 0)
    # crepe sole: the upper's footprint plus a 4 mm welt, from the floor down by SOLE
    edge = []
    for y, (xc, w, h) in zip(ys, secs):
        edge.append([xc + w + WELT, y])
    for y, (xc, w, h) in zip(ys[::-1], secs[::-1]):
        edge.append([xc - w - WELT, y])
    edge = np.array(edge); ne = len(edge)
    top = np.c_[edge, np.full(ne, -0.0005)]; bot = np.c_[edge, np.full(ne, -SOLE)]
    Vso = np.vstack([top, bot, [[edge[:, 0].mean(), edge[:, 1].mean(), -0.0005]], [[edge[:, 0].mean(), edge[:, 1].mean(), -SOLE]]])
    Fso = grid_faces(2, ne, close=True)
    ct, cb = 2 * ne, 2 * ne + 1
    Fso = np.vstack([Fso, [[j, (j + 1) % ne, ct] for j in range(ne)], [[ne + (j + 1) % ne, ne + j, cb] for j in range(ne)]])
    if DERBY:
        # rubber sole: its edge 2 mm inside the welt, from the floor down by SOLE, the toe sprung up 8 mm
        tip = np.clip((edge[:, 1] - ys[-1]) / 0.07, 0, 1)
        e_in = edge.copy(); cx = np.interp(edge[:, 1], ys[::-1], secs[::-1, 0])
        zb = -SOLE + 0.014 * (1 - tip) ** 2        # toe spring
        top = np.c_[e_in, np.full(ne, -0.007)]; bot = np.c_[e_in, zb]
        Vso = np.vstack([top, bot, [[e_in[:, 0].mean(), e_in[:, 1].mean(), -0.007]], [[e_in[:, 0].mean(), e_in[:, 1].mean(), -SOLE]]])
        add(Vso, Fso, 1)
        # welt: a 1 cm band round the upper's foot, standing out WELT
        top = np.c_[edge, np.full(ne, 0.003)]; bot = np.c_[edge, np.full(ne, -0.006)]
        inn = np.c_[cx + (edge[:, 0] - cx) * 0.93, edge[:, 1], np.full(ne, 0.003)]
        add(np.vstack([inn, top, bot]), grid_faces(3, ne, close=True), 2)
        # laces: 5 crossings over the instep (t 0.45 .. 0.7), a flat 4 mm strip 2 mm over the upper
        for tl in np.linspace(0.42, 0.68, 5):
            i_ = int(np.argmin(np.abs(t - tl))); xc, w, h = secs[i_]; y = ys[i_]
            r = section_ring(xc, w + 0.005, h + 0.005); keep = np.abs(r[:, 0] - xc) < 0.6 * w
            r = r[keep]; n_ = len(r)
            Vl = np.vstack([np.c_[r[:, 0], np.full(n_, y - 0.002), r[:, 1]], np.c_[r[:, 0], np.full(n_, y + 0.002), r[:, 1]]])
            add(Vl, grid_faces(2, n_), 3)
    else:
        add(Vso, Fso, 1)
    for k_ in range(len(Vs)):                             # this shoe's points back to the world
        if sum(len(v) for v in Vs[:k_]) >= nV0:
            Vs[k_] = to_world(Vs[k_])
    print(f"{'left' if part == 4 else 'right'} foot: length {L*1000:.0f} mm, turned out {np.degrees(abs(ANG)):.1f} deg")

V = np.vstack(Vs); F = np.vstack(Fs); P = np.concatenate(parts)
np.savez(out, V=V, F=F, part=P, sole=SOLE, secs=np.stack(SECS), frames=np.array(FRAMES))
print("shoe verts", len(V), "faces", len(F), "sole", SOLE * 1000, "mm")
