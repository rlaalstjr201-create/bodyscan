"""Dress a tee the way garment CAD does: every panel stays flat (no stretch at the start), stood in front of or behind
the body, and the simulation's sewing pulls the seams shut. No pins. Replaces prep_tee.py's wrap-on-a-cylinder + pinned
shoulders, which left the top 20 cm of the torso panels stretched 20-50% before the simulation even began.
Torso panels: top (shoulder-neck point) at the body's shoulder-neck height. Sleeves: flat along the arm's direction,
their over-arm seam meeting the torso's shoulder tip. Each panel is pushed out (front panels forward, back panels
backward) until it clears everything of the body that lies behind it.
Usage: python drape/prep_tee_box.py <run_dir> <name>      (needs drape/<name>.json and drape/<name>_mesh.npz for the
       triangulation and sewing pairs; writes drape/<name>_box_mesh.npz in the same format, with no pinned vertices;
       BOX_OUT=<file> writes there instead: fit.sh keeps one per output folder, so several bodies can run at once)
"""
import sys, os, json
import numpy as np
from scipy.spatial import cKDTree
import rib_shape
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
run, name = sys.argv[1], sys.argv[2]
CLEAR = float(os.environ.get("CLEAR", 0.03))        # gap between a standing panel and the body (m)
TOP_CLEAR = os.environ.get("TOP_CLEAR")                # how far above the shoulder the shoulder seam starts (m); default: by how far the shoulder is dropped
pat = json.load(open(os.path.join(HERE, name + ".json")))["panels"]; names = list(pat)
M = np.load(os.path.join(HERE, name + "_mesh.npz")); F, UV, pid, sew = M["F"], M["UV"], M["pid"], M["sew"]
d = np.load(os.path.join(run, "fitted.npz")); BV = d["V"]
L = np.load(os.path.join(ROOT, "model", "landmarks_fit.npz")); Lv = {str(n): BV[i] for n, i in zip(L["names"], L["ids"])}
hps_z = float((Lv["hps_L"][2] + Lv["hps_R"][2]) / 2)

# neck rib: a band RIB_CM wide grown inward from the neck edge of the torso panels, flat in the pattern. Its inner
# edge is shorter than the neck seam (a smaller circle), which is what makes a rib sit snug and stop the neck sagging.
RIB = float(os.environ.get("RIB_CM", 2.0)) / 100
rib_v = np.zeros(0, int)
if RIB > 0:
    from collections import Counter
    ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    cnt = Counter(map(tuple, ed)); sewn = set(sew.ravel().tolist()); partner = {}
    for a_, b_ in sew:
        partner.setdefault(int(a_), []).append(int(b_)); partner.setdefault(int(b_), []).append(int(a_))
    UVn, Fn, pidn, new_of = [UV], [F], [pid], {}
    nxt = len(UV)
    for k, n in enumerate(names):
        if "torso" not in n:
            continue
        vmax = UV[pid == k, 1].max(); vmid = (vmax + UV[pid == k, 1].min()) / 2
        for f in F[(pid[F] == k).all(1)]:
            for i in range(3):
                a_, b_ = int(f[i]), int(f[(i + 1) % 3]); c_ = int(f[(i + 2) % 3])
                if cnt[tuple(sorted((a_, b_)))] != 1 or (a_ in sewn and b_ in sewn) or UV[[a_, b_], 1].mean() < vmid:
                    continue                                   # not a free edge, or the hem. (A torso panel's only free
                                                               # edges are the neck and the hem; "within 14 cm of the top"
                                                               # left the lower 8 cm of a 22 cm V-neck bare, 2026-12-11)
                t = UV[b_] - UV[a_]; nrm = np.array([-t[1], t[0]]); nrm /= np.linalg.norm(nrm)
                if nrm @ (UV[c_] - UV[a_]) > 0:
                    nrm = -nrm                                 # point out of the panel, into the neck hole
                for v_ in (a_, b_):
                    new_of.setdefault(v_, [nxt, np.zeros(2), k]); new_of[v_][1] += nrm
                    if new_of[v_][0] == nxt:
                        nxt += 1
                Fn.append(np.array([[a_, b_, -1 - b_], [a_, -1 - b_, -1 - a_]]))   # placeholders for the new vertices
    add = sorted(new_of.items(), key=lambda kv: kv[1][0])
    UVn.append(np.array([UV[v_] + RIB * d_ / np.linalg.norm(d_) for v_, (i_, d_, k_) in add]))
    pidn.append(np.array([k_ for v_, (i_, d_, k_) in add]))
    Fr = np.concatenate(Fn[1:]); neg = Fr < 0
    Fr[neg] = np.array([new_of[-1 - int(x)][0] for x in Fr[neg]])
    pairs = {tuple(sorted((new_of[a_][0], new_of[b_][0]))) for a_ in new_of for b_ in partner.get(a_, []) if b_ in new_of}
    rib_v = np.array([i_ for v_, (i_, d_, k_) in add])
    UV = np.concatenate(UVn); F = np.concatenate([F, Fr]); pid = np.concatenate(pidn)
    sew = np.concatenate([sew, np.array(sorted(pairs), int).reshape(-1, 2)])
    print(f"neck rib: {len(add)} new points, {len(Fr)} faces, {len(pairs)} sewing pairs across panels")

V = np.zeros((len(UV), 3))
tip = {}                                            # shoulder tip of the torso panels, per side: (x, z)
for k, n in enumerate(names):
    if "torso" not in n:
        continue
    m = pid == k; u, v = UV[m, 0], UV[m, 1]
    vtop = np.array(pat[n]["vertices"])[:, 1].max() / 100          # shoulder-neck point (the rib may reach above it)
    V[m, 0] = u; V[m, 2] = hps_z + CLEAR - (vtop - v)
    pv = np.array(pat[n]["vertices"]) / 100             # shoulder tip = the outer end of the shoulder seam
    top = pv[np.argmax(pv[:, 1])]                        # shoulder-neck point
    cand = pv[(pv[:, 1] > pv[:, 1].max() - 0.12) & (np.abs(pv[:, 0]) > np.abs(top[0]) + 0.05)]
    t = cand[np.argmax(cand[:, 1])]
    tip["L" if "left" in n else "R"] = (t[0], hps_z + CLEAR - (pv[:, 1].max() - t[1]))
# the shoulder seam must start above the body all the way to its outer end, or it closes under the arm. A dropped
# shoulder ends on the upper arm, which (arms raised for dressing) is higher than the pattern's sloping shoulder line:
# raise all torso panels together until the shoulder line clears the body. Gravity then settles them.
# How much: found by trial on three garments, not derived. A shoulder ending 6 cm past the shoulder point (regular tee)
# needs 3 cm and fails at 5 (the under-arm seam is then pulled up into the armpit); one ending 10 cm past (sweatshirt)
# fails at 3 (the over-arm seam closes under the arm) and works at 7. In between: a straight line.
drop = max(abs(tip[sd][0]) - abs(Lv["acromion_" + sd][0]) for sd in tip)
TOP_CLEAR = float(TOP_CLEAR) if TOP_CLEAR else float(np.clip(0.03 + 0.9 * (drop - 0.057), 0.03, 0.08))
print(f"shoulder dropped {drop * 100:.1f} cm past the shoulder point: seam starts {TOP_CLEAR * 100:.1f} cm above the body")
hx = float(abs(Lv["hps_L"][0])) + 0.01; need = 0.0
for k, n in enumerate(names):
    if "torso" not in n:
        continue
    m = pid == k
    for x0 in np.arange(hx, abs(tip["L" if "left" in n else "R"][0]) + 0.005, 0.01):      # along the shoulder seam only
        col = m & (np.abs(np.abs(V[:, 0]) - x0) < 0.008); bod = np.abs(np.abs(BV[:, 0]) - x0) < 0.008
        if col.any() and bod.any():
            need = max(need, float(BV[bod, 2].max() + TOP_CLEAR - V[col, 2].max()))
if need > 0:
    for k, n in enumerate(names):
        if "torso" in n:
            V[pid == k, 2] += need
    tip = {sd: (x_, z_ + need) for sd, (x_, z_) in tip.items()}
    print(f"torso panels raised {need * 100:.1f} cm so the shoulder line clears the body")
held = []                                           # sleeve panels whose cuff edge is held at the wrist: (panel, side)
stops = {}


def cuff_stop(side, circ):
    """Where a cuff of circumference circ (m) stops on the hand: going from the wrist (the arm's narrowest place)
    toward the fingers, the first place whose girth, thumb included, reaches circ. None if the hand never gets that
    wide (the cuff slips over it). The 'wrist' landmark sits on the knuckles, so the wrist is found from the shape."""
    from scipy.spatial import ConvexHull
    w, a_ = Lv["wrist_" + side], Lv["acromion_" + side]
    idx = np.nonzero((np.linalg.norm(BV - w, axis=1) < 0.32) & (np.sign(BV[:, 0]) == np.sign(w[0])))[0]; P_ = BV[idx]
    h_ = P_[np.argmax(np.linalg.norm(P_ - a_, axis=1))]; d_ = np.linalg.norm(P_ - h_, axis=1)                 # fingertip
    e = P_[(d_ > 0.10) & (d_ < 0.14)].mean(0) - P_[(d_ > 0.22) & (d_ < 0.26)].mean(0); e /= np.linalg.norm(e)   # forearm-hand axis, toward the fingers
    sdist = -(P_ - h_) @ e                              # distance from the fingertip, up the arm
    ss = np.arange(0.05, 0.30, 0.01); per = []
    n1 = np.array([0, 0, 1.0]) - e[2] * e; n1 /= np.linalg.norm(n1); n2 = np.cross(e, n1); n2 *= -np.sign(n2[1])   # n1 up, n2 to the front
    for s0 in ss:
        q = P_[np.abs(sdist - s0) < 0.0075]
        per.append(ConvexHull(np.c_[q @ n1, q @ n2]).area if len(q) > 3 else 0.0)
    per = np.array(per); iw = int(np.argmin(np.where((ss > 0.115) & (ss < 0.215) & (per > 0.10), per, 9)))
    print(f"arm {side}: girth by distance from the fingertip (cm): " + " ".join(f"{s0 * 100:.0f}:{p_ * 100:.0f}" for s0, p_ in zip(ss, per)) + f"; wrist at {ss[iw] * 100:.0f} cm ({per[iw] * 100:.1f} cm round)")
    wide = [i for i in range(iw, -1, -1) if per[i] + 2 * np.pi * 0.005 >= circ]
    if not wide:
        return None
    s0 = ss[wide[0]] - float(os.environ.get("CUFF_AT", 0.0))                # CUFF_AT: m further onto the hand
    q = P_[np.abs(sdist - s0) < 0.0075]
    return dict(c=q.mean(0), e=e, n1=n1, n2=n2, slab=q, ref=idx[np.abs(sdist - s0) < 0.05], s=s0, wrist=ss[iw], girth=per[wide[0]],
                hand=float(per[ss < s0].max()), xin=float(np.abs(P_[sdist < s0 + 0.01, 0]).min()))


for k, n in enumerate(names):
    if "sleeve" not in n:
        continue
    side = "L" if "left" in n else "R"
    arm = Lv["wrist_" + side] - Lv["acromion_" + side]
    a = np.arctan2(-arm[2], abs(arm[0]))                # arm's drop below horizontal
    m = pid == k; u, v = UV[m, 0], UV[m, 1]
    # panel: u = 0 at the cuff, |u| = sleeve length at the armhole; v = 0 on the over-arm seam, negative under the arm
    ex = np.array([np.cos(a), np.sin(a) if side == "R" else -np.sin(a)])   # (x, z) of the panel's +u
    ev = np.array([-ex[1], ex[0]])                      # +v, a quarter turn from +u (up and outward)
    # a ribbed cuff narrower than the hand, on a sleeve long enough to reach it: worn, the cuff stops where the hand
    # gets as wide as the cuff and the extra length stacks above it. Laid out at full length the cuff starts beyond
    # the fingers and would close on them, so the cuff's edge is led back over the hand to that place and held: below.
    # (Starting the sleeve pushed up the arm instead, SLEEVE_PUSH=1, stores so much compression that the sleeves
    # drove the shoulders in through the body and the neck slid down over the shoulders.)
    L_ = np.abs(u).max(); sq = 1.0
    if os.environ.get("CUFF_RIB") and os.environ.get("CUFF_HOLD", "1") == "1":
        edge_ = np.abs(u) < np.abs(u).min() + 1e-4
        circ = 2 * np.abs(v[edge_]).max() * (1 - float(os.environ["CUFF_RIB"].split(",")[1]))
        if side not in stops:
            # CUFF_STRETCH: a knit rib stretches; worn, it rides down the hand until the hand is that much wider than
            # the relaxed cuff. 1 (a rigid ring) held the knit's cuff at the wrist and piled 15 cm of sleeve above it
            # (user: "why would it be short?", 2026-12-11)
            stops[side] = cuff_stop(side, circ * float(os.environ.get("CUFF_STRETCH", 1.0)))
        st = stops[side]
        if st is not None:
            # length of the arm's middle line from the shoulder tip to the stopping place (the elbow is bent)
            sg_ = np.sign(st["c"][0]); xs_ = np.arange(abs(tip[side][0]), abs(st["c"][0]) - 0.03, 0.02)
            mid_ = [BV[(np.abs(sg_ * BV[:, 0] - x_) < 0.01) & (BV[:, 2] > st["c"][2] - 0.1)].mean(0) for x_ in xs_] + [st["c"]]
            path = float(np.linalg.norm(np.diff(np.array(mid_), axis=0), axis=1).sum())
            proj = abs(float((st["c"][[0, 2]] - np.array(tip[side])) @ ex))
            print(f"{n}: cuff {circ * 100:.1f} cm round stops {st['s'] * 100:.0f} cm from the fingertip (girth {st['girth'] * 100:.1f}); sleeve {L_ * 100:.0f} cm, arm from the shoulder seam to there {path * 100:.0f} cm")
            if L_ > path:
                held.append((k, side)); sq = min(1.0, proj / L_) if os.environ.get("SLEEVE_PUSH", "0") == "1" else 1.0
        else:
            print(f"{n}: cuff {circ * 100:.1f} cm round is wider than the hand: not held")
    if sq < 1:
        u = np.sign(u[np.argmax(np.abs(u))]) * (L_ - (L_ - np.abs(u)) * sq); print(f"{n}: sleeve {L_ * 100:.0f} cm started pushed up to {L_ * sq * 100:.0f} cm so the cuff starts where it will sit")
    xz = u[:, None] * ex + v[:, None] * ev
    end = np.argmax(np.abs(u) - 10 * np.abs(v))         # the over-arm seam's armhole end
    xz += np.array(tip[side]) - xz[end]
    # the over-arm seam must start above the arm, or it cannot close over it and the arm ends up outside the sleeve
    # (a dropped shoulder puts the seam's start well down the arm, below the arm's top surface): lift the panel
    top_ = xz[np.abs(v) < 1e-6]; o_ = np.argsort(top_[:, 0]); sgn = 1 if side == "L" else -1
    arm_ = BV[(sgn * BV[:, 0] > sgn * tip[side][0] + 0.01) & (sgn * BV[:, 0] < np.abs(top_[:, 0]).max()) & (BV[:, 2] > top_[:, 1].min() - 0.15)]
    if len(arm_):
        # exactly CLEAR above the arm's top, moved up or down: any higher and the under-arm edge of a narrow sleeve
        # no longer reaches below the forearm, and the under-arm seam closes with the arm outside
        lift = float((arm_[:, 2] - np.interp(arm_[:, 0], top_[o_, 0], top_[o_, 1])).max()) + CLEAR
        xz[:, 1] += lift; print(f"{n}: moved {lift * 100:+.1f} cm to sit {CLEAR * 100:.0f} cm above the top of the arm")
    V[m, 0] = xz[:, 0]; V[m, 2] = xz[:, 1]

# push each panel out of the body: front panels to the front (-y), back panels to the back (+y)
tree = cKDTree(BV[:, [0, 2]])
for k, n in enumerate(names):
    m = pid == k; front = n.endswith("ftorso") or n.endswith("_f")
    near = np.unique(np.concatenate(tree.query_ball_point(V[m][:, [0, 2]], 0.03))).astype(int)
    V[m, 1] = (BV[near, 1].min() - CLEAR) if front else (BV[near, 1].max() + CLEAR)
    print(f"{n:15s} {'front' if front else 'back '} plane y = {V[m, 1][0] * 100:6.1f} cm, x {V[m, 0].min() * 100:6.1f}..{V[m, 0].max() * 100:5.1f}, z {V[m, 2].min() * 100:6.1f}..{V[m, 2].max() * 100:5.1f}")

# sleeves go outside the torso panels (a sleeve ends up outside the body tube), with room for cloth-cloth collision
LAYER = float(os.environ.get("LAYER", 0.02))
yf = min(V[pid == k, 1][0] for k, n in enumerate(names) if n.endswith("ftorso"))
yb = max(V[pid == k, 1][0] for k, n in enumerate(names) if n.endswith("btorso"))
for k, n in enumerate(names):
    if "sleeve" in n:
        m = pid == k
        V[m, 1] = min(V[m, 1][0], yf - LAYER) if n.endswith("_f") else max(V[m, 1][0], yb + LAYER)
E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)

# armhole seam direction. prep_tee.py decides which end of a seam meets which by distances in its own (wrapped)
# placement, and got the armhole of the straight-capped sleeve upside down (under-arm corner sewn to the shoulder tip):
# the sleeve then turns inside out and bunches at the shoulder. Distances cannot settle it (with the arm down both ways
# give similar gap sums), so use the pattern: on a sleeve the over-arm seam is the top of the panel (largest v), on the
# torso the shoulder tip is the top of the armhole. Top must meet top.
grp = {}
for i, (a_, b_) in enumerate(sew):
    if a_ in rib_v or b_ in rib_v:
        continue
    grp.setdefault(tuple(sorted((int(pid[a_]), int(pid[b_])))), []).append(i)
for (ka, kb), ids in grp.items():
    if ("sleeve" in names[ka]) == ("sleeve" in names[kb]):
        continue
    ks = ka if "sleeve" in names[ka] else kb
    S = np.array([sew[i, 0] if pid[sew[i, 0]] == ks else sew[i, 1] for i in ids])
    T = np.array([sew[i, 1] if pid[sew[i, 0]] == ks else sew[i, 0] for i in ids])
    keep = np.abs(UV[S, 0]) > 0.4 * np.abs(UV[pid == ks, 0]).max()          # the armhole end of the sleeve only
    S, T, idk = S[keep], T[keep], np.array(ids)[keep]
    if len(S) < 4 or np.corrcoef(UV[S, 1], UV[T, 1])[0, 1] > 0:
        continue
    o = np.argsort(UV[S, 1]); Tn = T[np.argsort(UV[T, 1])]
    for j, t_ in zip(o, Tn):
        sew[idk[j]] = (S[j], t_)
    print(f"armhole {names[ka]} - {names[kb]} ({len(S)} points) was sewn upside down: reversed")
# ribbed hem and cuffs (a sweatshirt): the cloth there shrinks in the simulation, as a rib pulls in.
# HEM_RIB / CUFF_RIB = "<height cm>,<fraction to shrink by>"; the per-point fraction goes to the mesh file.
shrink = np.zeros(len(UV))
for env, key in (("HEM_RIB", "torso"), ("CUFF_RIB", "sleeve")):
    if os.environ.get(env):
        hgt, frac, *rest_ = (float(x) for x in os.environ[env].split(","))      # a cuff's third: its width, flat, cm
        for k, n in enumerate(names):
            if key in n:
                m = pid == k
                d_ = UV[m, 1] - UV[m, 1].min() if key == "torso" else np.abs(UV[m, 0])     # distance from the hem / cuff edge
                if rest_:
                    shrink[m] = rib_shape.column(100 * d_, 100 * UV[m, 1], hgt, rest_[0])
                else:
                    shrink[np.nonzero(m)[0][d_ < hgt / 100]] = frac
        of = np.isin(pid, [k for k, n in enumerate(names) if key in n]) & (shrink > 0)
        print(f"{env}: {int(of.sum())} points shrink by {shrink[of].min():.2f} to {shrink[of].max():.2f}" if of.any() else f"{env}: nothing to draw in")
# cuff held at the wrist: the points of the cuff's edge are pinned and led to where the cuff sits. Stages (pin_pos):
# 0 still flat, in front of and behind the arm, but drawn back along the sleeve until the whole hand is past the edge;
# 1 closed to a ring wider than the hand around the stopping place; 2 let go to the hand's outline there + 5 mm;
# 3.. that ring in each later pose (carried by the rigid motion of the body points around it), so it follows the
# wrist as the arms come down.
# (Leading the edge on from beyond the fingertips, as a hand goes through a cuff, needs a sleeve that reaches past the
# fingers along the bent arm. This one does not: it pulled taut across the inside of the elbow and through the arm.)
# Over-arm seam on top of the wrist, front panel round the front.
pin, pin_pos = np.zeros(0, int), np.zeros((0, 0, 3))
if held:
    poses = [np.load(f)["V"] for f in os.environ.get("POSES", "").split(";") if f]
    pin, tg = [], [[] for _ in range(3 + len(poses))]
    for sd in sorted({sd for _, sd in held}):
        st = stops[sd]; c, n1, n2, slab = st["c"], st["n1"], st["n2"], st["slab"]
        ids, ang = [], []
        for k, s_ in held:
            if s_ != sd:
                continue
            m = np.nonzero(pid == k)[0]; au = np.abs(UV[m, 0]); edge = m[au < au.min() + 1e-4]
            ids += edge.tolist()
            ang += (np.pi * np.abs(UV[edge, 1]) / np.abs(UV[edge, 1]).max() * (1 if names[k].endswith("_f") else -1)).tolist()
        dirs = np.outer(np.cos(ang), n1) + np.outer(np.sin(ang), n2)
        rr = ((slab - c) @ dirs.T).max(0) + 0.005; T0 = c + dirs * rr[:, None]
        big = dirs * (rr * 1.15 * st["hand"] / st["girth"])[:, None]
        back = np.zeros((len(ids), 3)); q0 = 0
        for k, s_ in held:
            if s_ != sd:
                continue
            m = np.nonzero(pid == k)[0]; au = np.abs(UV[m, 0]); edge = m[au < au.min() + 1e-4]
            sm = m[np.abs(UV[m, 1]) < 1e-6]; dr = V[sm[np.argmax(au[np.abs(UV[m, 1]) < 1e-6])]] - V[sm[np.argmin(au[np.abs(UV[m, 1]) < 1e-6])]]
            dr /= np.linalg.norm(dr)          # along the over-arm seam, toward the shoulder (toward the panel's middle tilts down: the seam then closed under the wrist)
            back[q0:q0 + len(edge)] = V[edge] + dr * max(0.0, (np.abs(V[edge, 0]).max() - (st["xin"] - 0.02)) / abs(dr[0])); q0 += len(edge)
        tg[0].append(back); tg[1].append(c + big)
        print(f"cuff {sd}: {len(ids)} edge points held on a ring {st['s'] * 100:.0f} cm from the fingertip (wrist at {st['wrist'] * 100:.0f})")
        pin += ids; tg[2].append(T0)
        for j, Bk in enumerate(poses):
            A_, B_ = BV[st["ref"]], Bk[st["ref"]]; ma, mb = A_.mean(0), B_.mean(0)
            U_, _, Vt_ = np.linalg.svd((A_ - ma).T @ (B_ - mb)); D_ = np.diag([1, 1, np.sign(np.linalg.det(Vt_.T @ U_.T))])
            tg[j + 3].append((T0 - ma) @ (Vt_.T @ D_ @ U_.T).T + mb)
    pin = np.array(pin, int); pin_pos = np.array([np.concatenate(t) for t in tg])
r = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) / np.linalg.norm(UV[E[:, 0]] - UV[E[:, 1]], axis=1)
gap = np.linalg.norm(V[sew[:, 0]] - V[sew[:, 1]], axis=1)
dist = cKDTree(BV).query(V)[0]
print(f"start: edges stretched over 20%: {(r > 1.2).sum()} (max stretch {r.max() * 100 - 100:.2f}%), "
      f"nearest cloth-body distance {dist.min() * 100:.1f} cm, seam gaps median {np.median(gap) * 100:.1f} max {gap.max() * 100:.1f} cm")
np.savez(os.environ.get("BOX_OUT") or os.path.join(HERE, name + "_box_mesh.npz"), V=V, F=F, UV=UV, pid=pid, names=np.array(names), sew=sew, band=np.zeros(0, int), top=np.zeros(0, int), rib=rib_v, shrink=shrink,
         pin=pin, pin_pos=pin_pos)
