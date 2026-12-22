"""Property tests of the steps around the cloth solver, on made-up garments (a random box tee: front and back panel, two
sleeve panels a side; random size, mesh, tilt of the body) and a made-up body:
  (1) after the weld every seam has its two triangles facing the same way, and no pattern triangle is turned over
  (2) refine: a fine mesh laid on a coarse one follows any bending of it exactly where the coarse one is flat in pieces,
      and a smooth shape to within what the coarse mesh can show
  (3) untangle: whatever was pushed through itself comes out with no crossing; a cloth with none is not touched
  (4) pack_job: nothing of the torso is left between the front and the back of a sleeve, the arm is, and no panel changed shape
  (5) small_hands: in every pose only the hands move, they end up thinner and shorter and still joined to the wrist,
      and poses that are turned or moved give the same hands, turned or moved; in the first a hanging hand is straight; a thumb stands out no further than the fingers do
  (6) Cloth's own shape is the pattern's: x round the body or the arm, y along it, a ribbed hem narrower and not shorter
  (7) pack_job: the body in the job is each pose given, in that order, for bodies of 1.5 to 1.9 m
  (9) ppf_cloth.usable: goes on only when the GPU program says it can run here (else the solver would take the unpatched CPU one)
  (8) open_hands: a palm wider than the wrist is carried from beyond the fingers to its own place, not past it, without growing on the way, the
      thumb in, on a stem thinner than the wrist; the end is the hand itself
  (11) pack_job: a sleeve starts rolled round the arm as it is while the seams close (hands drawn together): its upper seam all but closed and
      above the arm, every point of the arm inside it with room, nothing touching. (Started flat before and behind the arm, the arm hole's seam
      drew the sleeve down before its upper seam had closed, and that closed below the arm: 2026-12-15)
  (10) sway: begins and ends in the last pose, gets as far back as it was told, up and down alike, and never moves more than a tenth of its way in a step
  (13) pack_job: the job carries the share of creases the product's worn.json gives, and none when it gives none (FAULT=creases)
  (12) caught: a seam with a stick between its two sides is named, exactly at those points; one that closes beside the stick is not.
      untangle gives up when its time is over
Run: PYTHONPATH=".pylib;drape" python drape/gpu/test_garment_steps.py [seed]     FAULT=winding|refine|untangle|near|sleeve|hands|caught|hang|unseen|grain|rib|pose|inward|grow|thumb|both|cpu|stay|pushed|wall|open plants a fault"""
import sys, os, json, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import garment_steps as gs, quality_gate as q
from test_wrap_sleeve import start_faults
SRC_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "garment_steps.py"), encoding="utf-8").read(); assert SRC_.count("0.14 * height, NECK, 0.3") == 1
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []


def grid(w, h, sp):
    nx, ny = max(int(round(w / sp)), 2), max(int(round(h / sp)), 2); x, y = np.meshgrid(np.linspace(0, w, nx + 1), np.linspace(0, h, ny + 1)); P = np.c_[x.ravel(), y.ravel()]; i = np.arange(len(P)).reshape(ny + 1, nx + 1)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(); return P, np.r_[np.c_[a, b, d], np.c_[a, d, c]], i


def garment(g, sp, order=None):
    """front/back torso (sewn at the sides and shoulders' line), sleeves front/back (sewn along both long edges)"""
    W, H, sw, sl = g["W"], g["H"], g["sw"], g["sl"]; nm = [s + k for s in ("left_", "right_") for k in ("ftorso", "btorso", "sleeve_f", "sleeve_b")]; nm = [nm[i] for i in (order if order is not None else range(8))]
    V, F, UV, pid, sew, at = [], [], [], [], [], {}
    for k, n in enumerate(nm):
        s = 1 if n.startswith("left") else -1; y = (-0.15 if n.endswith(("ftorso", "_f")) else 0.17); slv = "sleeve" in n
        P, f, i = grid(sl, sw, sp) if slv else grid(W / 2, H, sp)
        X = np.c_[s * (P[:, 0] + (W / 2 - 0.08 if slv else 0)), np.full(len(P), y + (np.sign(y) * 0.02 if slv else 0)), P[:, 1] + (g["top"] - sw if slv else g["top"] - H)]
        f = f if s > 0 else f[:, [0, 2, 1]]; uv = np.c_[s * P[:, 0], P[:, 1]]; o = sum(map(len, V)); V.append(X); F.append(f + o); UV.append(uv); pid.append(np.full(len(P), k)); at[n] = i + o
    j = lambda a, b: sew.append(np.c_[a, b])
    for s in ("left_", "right_"):
        a, b = at[s + "ftorso"], at[s + "btorso"]; n = int(round(g["sw"] / g["H"] * (a.shape[0] - 1))); j(a[:a.shape[0] - n, -1], b[:a.shape[0] - n, -1]); j(a[-1, a.shape[1] // 2:], b[-1, a.shape[1] // 2:]); c, d = at[s + "sleeve_f"], at[s + "sleeve_b"]; j(c[0], d[0]); j(c[-1], d[-1])
    for k in ("ftorso", "btorso"):
        j(at["left_" + k][:, 0], at["right_" + k][:, 0])
    sew = np.vstack(sew); N = sum(map(len, V)); return dict(V=np.vstack(V), F=np.vstack(F), UV=np.vstack(UV), pid=np.concatenate(pid), names=np.array(nm), sew=sew, shrink=np.zeros(N))


def tube(a, b, r, n=14, m=14):
    """closed tube from a to b"""
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, [0.3, 1, 0.2]); u /= np.linalg.norm(u); v = np.cross(d, u); t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.vstack([a + (b - a) * s + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) for s in np.linspace(0, 1, m)] + [a[None], b[None]]); F = []
    for i in range(m - 1):
        for k in range(n):
            p, q_, e, f = i * n + k, i * n + (k + 1) % n, (i + 1) * n + k, (i + 1) * n + (k + 1) % n; F += [[p, q_, f], [p, f, e]]
    for k in range(n):
        F += [[n * m, (k + 1) % n, k], [n * m + 1, (m - 1) * n + k, (m - 1) * n + (k + 1) % n]]
    return V, np.array(F)


def body(g):
    z = g["top"]; parts = [tube((0, 0, 0), (0, 0, 0.1), 0.08), tube((0, 0, z + 0.01), (0, 0, g["tall"]), 0.06)] + [tube((0, 0, 0.3), (0, 0, z - 0.06), 0.12, 24, 40)] + [tube((s * 0.16, 0.02, z - 0.1), (s * 0.75, -g["fwd"], z - 0.1 - g["drop"]), 0.035, 12, 60) for s in (1, -1)]
    o, V, F = 0, [], []
    for v, f in parts:
        tip = np.abs(v[:, 0]).max(); v[:, 2] -= g["droop"] * np.clip((np.abs(v[:, 0]) - tip + 0.1 * g["tall"]) / (0.1 * g["tall"]), 0, 1) if tip > 0.5 else 0      # the hand hangs lower than the arm
        V.append(v); F.append(f + o); o += len(v)
    return np.vstack(V), np.vstack(F)


for case in range(6):
    r = np.random.default_rng(1000 * seed + case); g = dict(W=r.uniform(0.42, 0.62), H=r.uniform(0.5, 0.75), sw=r.uniform(0.17, 0.24), sl=r.uniform(0.15, 0.5), top=r.uniform(1.32, 1.4), tall=1.6, fwd=r.uniform(0, 0.2), drop=r.uniform(0.0, 0.1), droop=r.uniform(0.0, 0.05)); g["tall"] = r.uniform(1.5, 1.9); g["top"] *= g["tall"] / 1.6; tag = f"seed {seed} case {case} " + str({k: round(v, 3) for k, v in g.items()})
    tmp = tempfile.mkdtemp(); C, G = garment(g, 0.03), garment(g, 0.013, r.permutation(8)); BV, BF = body(g); np.savez(tmp + "/f.npz", **G); np.savez(tmp + "/c.npz", **C); np.savez(tmp + "/b.npz", V=BV, F=BF); BV2 = BV + np.where(np.abs(BV[:, :1]) > 0.2, [0, 0, -0.05], 0); np.savez(tmp + "/b2.npz", V=BV2, F=BF)
    pack = HERE + "/pack_job.py"
    if FAULT == "open":      # the arm's height read wrong by 6 cm
        src = open(pack, encoding="utf-8").read(); old = src.replace('for b in B]), H)[0]', 'for b in B]), H)[0] - [0, 0, 0.06]'); assert old != src; pack = tmp + "/pack.py"
        open(pack, "w", encoding="utf-8").write(old.replace("os.path.abspath(__file__)", repr(HERE + "/pack_job.py")))
    kind = ["tee", "knit"][case % 2]
    creases = [None, round(float(r.uniform(0, 1)), 2), "none", 0.0][case % 4]      # the product's worn.json: without the share, with it, not there
    if creases != "none":
        with open(tmp + "/worn.json", "w", encoding="utf-8") as h:
            json.dump({"worn": []} if creases is None else {"worn": [], "creases": creases}, h)
    p = subprocess.run([sys.executable, "-W", "ignore", pack, tmp + "/f.npz", tmp + "/c.npz", f"{tmp}/b.npz;{tmp}/b2.npz", tmp + "/j.npz", tmp + "/worn.json", kind], capture_output=True, text=True)
    if p.returncode:
        bad.append(f"(4) {tag}: pack_job stopped: {p.stderr.strip().splitlines()[-1][:150]}"); continue
    J = dict(np.load(tmp + "/j.npz"))
    if FAULT == "creases":
        J.pop("memory", None)
    if ("memory" in J) != isinstance(creases, float) or isinstance(creases, float) and float(J["memory"]) != creases:
        bad.append(f"{tag}: the job does not carry the worn photo's creases {creases}")
    if (float(J["hem"]) if "hem" in J else None) != (0.0 if kind == "knit" else None):
        bad.append(f"{tag}: a {kind}'s hem is {J.get('hem')} deep")
    # (7)
    if FAULT == "pose":
        J["body"] = J["body"][::-1]
    if J["body"].shape[0] != 2 or any(np.abs(J["body"][i] - b[J["body_idx"]]).max() > 1e-9 for i, b in enumerate((BV, BV2))) or abs(float(J["height"]) - np.ptp(BV[:, 2])) > 1e-9 or J["body"][0][:, 2].max() < g["top"]:
        bad.append(f"(7) {tag}: the body in the job is not the poses given")
    # (4) lengths unchanged; between a sleeve's two panels: the arm, no torso
    E = C["F"][:, [0, 1]]; L = lambda V: np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    if FAULT == "sleeve":
        J["c_V"] = C["V"]
    part = np.array(["sleeve" in n for n in C["names"]])[C["pid"]][E[:, 0]]; was, now = L(C["V"]), L(J["c_V"])      # a rolled sleeve's edges are chords
    if np.abs(now - was)[~part].max() > 1e-9 or (now - was)[part].max() > 1e-9 or (now / was)[part].min() < 0.98:
        bad.append(f"(4) {tag}: a panel changed shape")
    slv = np.array(["sleeve" in n for n in C["names"]])[C["pid"]]; s = np.sign(C["V"][:, 0] + np.where(np.array([n.startswith("left") for n in C["names"]])[C["pid"]], 1e-6, -1e-6))
    for d in (1, -1):
        a, t = J["c_V"][slv & (s == d)], J["c_V"][~slv & (s == d)]
        if ((t[:, 0] * d > (a[:, 0] * d).min()) & (t[:, 2] > a[:, 2].min()) & (t[:, 2] < a[:, 2].max())).any():
            bad.append(f"(4) {tag}: torso between the sleeve's front and back")
        arm = BV[(BV[:, 0] * d > (a[:, 0] * d).min() + 0.02) & (BV[:, 0] * d < (a[:, 0] * d).max() - 0.02) & (BV[:, 2] > 1)]
        if len(arm) and not ((arm[:, 1] > a[:, 1].min()) & (arm[:, 1] < a[:, 1].max())).all():
            bad.append(f"(4) {tag}: the arm is not between the sleeve's front and back")
        # (11)
        hem = C["sew"][slv[C["sew"]].all(1) & (s[C["sew"][:, 0]] == d)]
        hem = hem[C["UV"][hem[:, 0], 1] > C["UV"][hem[:, 0], 1].mean()]
        sewn = gs.small_hands(np.stack([BV, BV2]), float(J["height"]))[0]
        sewn = sewn[(sewn[:, 0] * d > 0.2) & (sewn[:, 2] > 1)]
        bad += [f"(11) {tag}: {w}" for w in start_faults(J["c_V"][hem[:, 0]], J["c_V"][hem[:, 1]], a, sewn)]
    if len(q.crossings(J["c_V"], C["F"])):
        bad.append(f"(11) {tag}: the cloth starts crossing itself")
    # (1)
    if FAULT == "winding":
        J["c_V"] = J["c_V"] * [1, 0, 1]
    try:
        c, f = gs.Cloth(J, "c_"), gs.Cloth(J, "")
    except AssertionError as e:
        bad.append(f"(1) {tag}: {e}"); continue
    for o, G_ in ((c, C), (f, G)):
        a = o.uv[:, 1] - o.uv[:, 0]; b = o.uv[:, 2] - o.uv[:, 0]; ar = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        n = np.cross(o.V[o.F[:, 1]] - o.V[o.F[:, 0]], o.V[o.F[:, 2]] - o.V[o.F[:, 0]]); back = o.V[o.F][:, :, 1].mean(1) > 0
        if not (ar > 0).all() and not (ar < 0).all():
            bad.append(f"(1) {tag}: pattern triangles turned over: {int((ar > 0).sum())} of {len(ar)}")
        if len(set(np.sign(n[back, 1]))) != 1 or np.sign(n[back, 1])[0] == np.sign(n[~back, 1])[0]:
            bad.append(f"(1) {tag}: front and back do not both face outwards")
    # (6) edges of the solver's rest shape against the flat panels as they were made
    Jr = dict(J); rb = r.uniform(0.05, 0.3); sc_ = np.array(["sleeve" in n for n in C["names"]])[C["pid"]]; Jr["c_shrink"] = np.where(C["V"][:, 2] < g["top"] - g["H"] + 0.07, rb, 0.0) * ~sc_; u6 = gs.Cloth(Jr, "c_"); rest = u6.uv
    if FAULT == "grain":
        rest = np.where(sc_[u6.F[:, 0]][:, None, None], rest[..., ::-1], rest)
    if FAULT == "rib":
        s6 = 1 - Jr["c_shrink"][u6.F].min(1)[:, None]; rest = np.stack([rest[..., 0] / s6, rest[..., 1] * s6], -1)
    d0, d1 = (np.abs(C["V"][u6.F[:, (k + 1) % 3]] - C["V"][u6.F[:, k]]) for k in (0, 1)); e6 = 0      # made standing: x sideways, z up
    for k, d_ in ((0, d0), (1, d1)):
        sl6 = sc_[u6.F[:, 0]]; s6 = 1 - Jr["c_shrink"][u6.F].min(1); want = np.where(sl6[:, None], d_[:, [2, 0]], np.c_[d_[:, 0] * s6, d_[:, 2]]); e6 = max(e6, np.abs(np.abs(rest[:, (k + 1) % 3] - rest[:, k]) - want).max())
    if e6 > 1e-6:
        bad.append(f"(6) {tag}: the cloth's own shape is off by {e6 * 1000:.1f} mm on an edge")
    # (2) an affine placement is followed exactly; a bent one (radius 15 cm) to within the coarse mesh's own sag
    A = r.normal(size=(3, 2)); to = lambda o, U: U @ A.T + np.array([np.arange(8) * 0.1]).T[o.pid]
    if FAULT == "refine":
        c.pid = np.roll(c.pid, 1)
    try:
        e1 = np.abs(gs.refine(to(c, c.UV), c, f) - to(f, f.UV)).max(); R = 0.15; bend = lambda U: np.c_[R * np.sin(U[:, 0] / R), R * np.cos(U[:, 0] / R), U[:, 1]]; e2 = np.linalg.norm(gs.refine(bend(c.UV), c, f) - bend(f.UV), axis=1).max()
        if e1 > 1e-9 or e2 > 0.032 ** 2 / 8 / R * 1.6:
            bad.append(f"(2) {tag}: off by {e1 * 1000:.3g} mm on a flat placement, {e2 * 1000:.2f} mm on a bent one")
    except AssertionError as e:
        bad.append(f"(2) {tag}: {e}")
    # (3) a welded torso tube; then a patch pushed through the other side
    P, Fg, i = grid(0.6, 0.4, 0.02); ph = P[:, 0] / 0.6 * 2 * np.pi * 0.93; T = np.c_[0.12 * np.cos(ph), 0.05 * np.sin(ph), 1.0 + P[:, 1]]; far = np.array([[5, 5, 5], [5.1, 5, 5], [5, 5.1, 5], [5, 5, 5.1]], float); bf = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    same = gs.untangle(T, Fg, far, bf); k = np.argmin(np.abs(P - [r.uniform(0.1, 0.2), r.uniform(0.15, 0.25)]).sum(1)); w = np.exp(-(np.linalg.norm(P - P[k], axis=1) / r.uniform(0.03, 0.05)) ** 2); X = T + w[:, None] * np.array([0, -0.13, 0]); n0 = len(q.crossings(X, Fg))
    if FAULT == "untangle":
        gs_un = lambda *a: a[0]
    else:
        gs_un = gs.untangle
    try:
        Y = gs_un(X, Fg, far, bf)
        if np.abs(same - T).max() > 0 or n0 == 0 or len(q.crossings(Y, Fg)):
            bad.append(f"(3) {tag}: {n0} crossings made, {len(q.crossings(Y, Fg))} left, clean cloth moved {np.abs(same - T).max():.2g}")
    except AssertionError as e:
        bad.append(f"(3) {tag}: {e}")
    # (3) the same tube with a body close inside, pushed into it
    b3, f3 = tube((0, 0, 0.95), (0, 0, 1.45), 0.02, 24, 30); k3 = np.argmin(np.abs(P - [0.6 / 4 / 0.93, r.uniform(0.15, 0.25)]).sum(1)); w3 = np.exp(-(np.linalg.norm(P - P[k3], axis=1) / r.uniform(0.04, 0.06)) ** 2); X3 = T + w3[:, None] * np.array([0, -r.uniform(0.033, 0.045), 0]); n3 = len(q.crossings(np.r_[X3, b3], np.r_[Fg, f3 + len(X3)]))
    try:
        Y3 = gs.untangle(X3, Fg, far, bf) if FAULT == "near" else gs.untangle(X3, Fg, b3, f3); l3 = len(q.crossings(np.r_[Y3, b3], np.r_[Fg, f3 + len(Y3)]))
        if n3 == 0 or l3:
            bad.append(f"(3) {tag}: {n3} crossings with the body made, {l3} left")
    except AssertionError as e:
        bad.append(f"(3) {tag}, near a body: {e}")
    # (3) cloth lying 1 mm over a ball, as over a shoulder, with a point or two pushed into it; the rest must stay where it is
    import trimesh; ball = trimesh.creation.icosphere(4, 0.08); b4, f4 = np.asarray(ball.vertices), np.asarray(ball.faces); G4, g4, _ = grid(0.2, 0.2, 0.008); X4 = np.c_[G4 - 0.1, np.zeros(len(G4))]; X4[:, 2] = np.sqrt(np.maximum(0.081 ** 2 - (X4[:, :2] ** 2).sum(1), 0)); X4 = X4 * np.r_[1, 1, 1]; k4 = np.argsort(np.linalg.norm(X4[:, :2] - r.uniform(-0.03, 0.03, 2), axis=1))[:2]; Z4 = X4.copy(); Z4[k4] *= 1 - r.uniform(0.02, 0.05)
    n4 = len(q.crossings(np.r_[Z4, b4], np.r_[g4, f4 + len(Z4)])); n40 = len(q.crossings(np.r_[X4, b4], np.r_[g4, f4 + len(Z4)]))
    try:
        Y4 = gs.untangle(Z4, g4, b4, f4[:, ::-1] if FAULT == "inward" else f4, rounds=30); l4 = len(q.crossings(np.r_[Y4, b4], np.r_[g4, f4 + len(Y4)])); far4 = np.linalg.norm(Y4 - X4, axis=1).max()
        if n4 <= n40 or l4 or far4 > 0.006:
            bad.append(f"(3) {tag}: over a ball, {n40} crossings, {n4} made, {l4} left, cloth up to {far4 * 1000:.1f} mm from where it lay")
    except AssertionError as e:
        bad.append(f"(3) {tag}, over a ball: {e}")
    # (3) a body whose own surface crosses itself (an arm pit), cloth through which only those very edges stick
    if case == 0:
        b5 = np.array([[0, 0, -0.02], [0.1, 0, -0.02], [0.05, 0, 0.004], [0.05, 0.02, -0.03], [0.05, -0.02, -0.03], [0.05, 0.0, 0.2]], float); b5 = b5 + [0, 0, 0]; f5 = np.array([[0, 1, 2], [3, 4, 5]]); G5, g5, _ = grid(0.3, 0.3, 0.03); Z5 = np.c_[G5 - 0.137, np.zeros(len(G5))]; own5 = q.crossings(b5, f5); hit5 = [e for e in own5.tolist() if gs.cuts(b5[e[0]], b5[e[1]], Z5[g5])] if FAULT != "both" else []
        if not len(own5) or not hit5:
            bad.append(f"(3) {tag}: {len(own5)} body edges cross the body, {len(hit5)} of them the cloth too: should be seen")
    # (12) two edges 3 to 8 mm apart along x, a stick of 2 mm across them between x0 and x1 (a thumb's tip), or beside them
    m12, gap12 = int(r.integers(30, 60)), r.uniform(0.003, 0.008)
    x12 = np.linspace(0, 0.2, m12)
    X12 = np.r_[np.c_[x12, np.full(m12, -gap12 / 2), 0 * x12], np.c_[x12, np.full(m12, gap12 / 2), 0 * x12]]
    s12 = np.c_[np.arange(m12), np.arange(m12) + m12]
    x0, x1 = np.sort(r.uniform(0.02, 0.18, 2)) + [-0.01, 0.01]
    b12, f12 = tube((x0, 0, 0), (x1, 0, 0), 0.001, 8, 12)
    for lift in (0.0, 0.0015):
        got12 = gs.caught(X12, s12, b12 + [0, 0, lift], f12) if FAULT != "unseen" else np.zeros(0, int)
        sure = (x12 > x0 + 0.001) & (x12 < x1 - 0.001) if lift == 0 else np.zeros(m12, bool)
        may = (x12 > x0 - 0.001) & (x12 < x1 + 0.001) if lift == 0 else np.zeros(m12, bool)
        if not set(np.nonzero(sure)[0]) <= set(got12) <= set(np.nonzero(may)[0]):
            bad.append(f"(12) {tag}: stick from {x0:.3f} to {x1:.3f}, {1000 * lift:.1f} mm above: caught {len(got12)} points, {sure.sum()} there")
    if case == 0:
        try:
            gs.untangle(Z4, g4, b4, f4, seconds=-1)
            bad.append("(12) untangle went on after its time was over")
        except AssertionError:
            pass
    # (5) two tube arms with a flat hand each
    h, ah = r.uniform(1.5, 1.9), r.uniform(0.025, 0.035); L = 0.108 * h; P5, F5 = [], []
    for d in (1, -1):
        v, f_ = tube((d * 0.2, 0, 1.3), (d * 0.75, 0, 1.3), ah, 24, 90); v[-1, 0] *= 1.01; u = np.clip((np.abs(v[:, 0]) - (0.75 - L + 0.03)) / 0.02, 0, 1); v[:, 1] *= 1 + u * r.uniform(0.3, 0.8); v[:, 2] = 1.3 + (v[:, 2] - 1.3) * (1 - 0.5 * u); th5 = np.exp(-((np.abs(v[:, 0]) - 0.75 + 0.5 * L) / 0.012) ** 2) * (v[:, 1] > 0); v[:, 1] += 0.05 * th5 * (case % 2); F5.append(f_ + sum(map(len, P5))); P5.append(v)
    P5 = np.vstack(P5); Q5, _ = np.linalg.qr(r.normal(size=(3, 3))); Q5 *= np.sign(np.linalg.det(Q5)); mv5 = r.normal(size=3); B5 = np.stack([P5, P5 @ Q5.T + mv5]); S5 = gs.small_hands(B5, h, **({"k": 1.0} if FAULT == "hands" else {}))
    hand = np.array([np.linalg.norm(P5 - P5[np.argmax(P5[:, 0] * d)], axis=1) < L for d in (1, -1)]).any(0); still = np.abs(S5[0] - P5)[~hand].max()
    len_ = lambda X: np.ptp(X[hand & (P5[:, 0] > 0)][:, 0]); wide = lambda X: np.ptp(X[hand & (P5[:, 0] > 0.75 - 0.03)][:, 1]); E5 = np.vstack(F5)[:, [0, 1]]; jump = (np.linalg.norm(S5[0][E5[:, 0]] - S5[0][E5[:, 1]], axis=1) - np.linalg.norm(P5[E5[:, 0]] - P5[E5[:, 1]], axis=1)).max()
    if still > 0 or np.abs(S5[1] - (S5[0] @ Q5.T + mv5)).max() > 1e-9 or len_(S5[0]) > 0.6 * len_(P5) or wide(S5[0]) > 0.5 * wide(P5) or jump > 0.004 or len(q.crossings(S5[0], np.vstack(F5))):
        bad.append(f"(5) {tag}: arm moved {still:.2g}, hand {len_(P5):.3f} -> {len_(S5[0]):.3f} long, {wide(P5):.3f} -> {wide(S5[0]):.3f} wide, longest edge growth {jump * 1000:.1f} mm, or not the same in a turned pose")
    # (5) a hand hanging by some degrees goes on straight from the forearm in the first pose, and hangs as it did in the last
    down5 = np.radians(r.uniform(8, 20)); D5 = P5.copy(); d5 = np.abs(D5[:, 0]) - (0.75 - L + 0.015)      # bent just past the wrist
    D5[hand, 2] -= np.maximum(d5[hand], 0) * np.tan(down5)
    Z5_ = gs.small_hands(np.stack([D5, D5, D5]), h)
    if FAULT == "hang":      # as it was until 2026-12-16
        Z5_ = np.stack([Z5_[2]] * 3)
    tip5 = hand & (np.abs(P5[:, 0]) > 0.75 - 0.03); hangs = [1.3 - X5[tip5, 2].mean() for X5 in Z5_]
    if abs(hangs[0]) > 0.25 * hangs[2] or not hangs[0] < hangs[1] < hangs[2] or np.abs(Z5_[0] - D5)[d5 < -0.03].max() > 0:
        bad.append(f"(5) {tag}: a hand hanging {np.degrees(down5):.0f} deg ends {100 * hangs[0]:.1f}, {100 * hangs[1]:.1f}, {100 * hangs[2]:.1f} cm below the arm in the three poses")
    if case % 2:      # the thumb: laid in, or the sleeve's lower seam closes on it
        if FAULT == "caught":      # as it was until 2026-12-16
            keep, gs.thumb_in = gs.thumb_in, lambda a, r, L, tuck: r
            S5 = gs.small_hands(B5, h)
            gs.thumb_in = keep
        past = (np.abs(P5[:, 0]) > 0.75 - L + 0.045) & hand
        poke5 = past & (np.abs(np.abs(P5[:, 0]) - 0.75 + 0.5 * L) < 0.035) & (P5[:, 1] > 0)
        out5 = lambda m: np.linalg.norm(S5[0][m][:, 1:] - [0, 1.3], axis=1).max()
        if out5(poke5) > 1.25 * out5(past & ~poke5):
            bad.append(f"(5) {tag}: the thumb stands {100 * out5(poke5):.1f} cm out, the rest of the hand {100 * out5(past & ~poke5):.1f}")
    if FAULT == "wall":      # as it was until 2026-12-13
        gs.RAMP = 0.01
    if FAULT == "pushed":      # as it was until 2026-12-13
        exec(compile(SRC_[SRC_.index("def open_hands"):].split("\n\n\n")[0].replace("0.14 * height, NECK, 0.3", "0.14 * height, 0.005, 0.3"), "old", "exec"), gs.__dict__)
    # (8) while the wide palm is out on its stem it does not grow: it would do so inside a cuff and stretch it
    n8 = 20; HOME = gs.NECK + 0.015; O8 = [(X - mv5) @ Q5 for X in gs.open_hands(B5, h, n8)]
    for d in (1, -1):
        tip8 = np.argmax(P5[:, 0] * d); dist8 = np.linalg.norm(P5 - P5[tip8], axis=1); hd = dist8 < L; w8 = P5[np.abs(dist8 - L) < 0.012].mean(0); ax8 = (P5[tip8] - w8) / np.linalg.norm(P5[tip8] - w8)
        go8 = lambda X: (X[hd] - w8) @ ax8; off8 = lambda X: np.linalg.norm(X[hd] - w8 - go8(X)[:, None] * ax8, axis=1)
        if FAULT in ("grow", "thumb"):      # as it was before: the hand stays and a wave of width runs down it; or the thumb never goes in
            O8 = [X.copy() for X in O8]; side_ = P5[hd] - w8 - go8(P5)[:, None] * ax8; poke = (np.abs(go8(P5) - 0.5 * L) < 0.035) & (P5[hd][:, 1] > 0)
            for i in range(6, 14):
                at_, wd = (go8(P5), 0.3 + 1.05 * np.clip((go8(P5) - L * (13 - i) / 8) / 0.03, 0, 1)) if FAULT == "grow" else (go8(O8[i]), np.where(poke, 3.0, off8(O8[i]) / np.maximum(off8(P5), 1e-9)))
                O8[i][hd] = w8 + at_[:, None] * ax8 + wd[:, None] * side_
        a8, own = go8(P5), off8(P5); palm, thin_ = a8 > 0.037, (a8 > 0.015) & (a8 < 0.024); wrist8 = own[np.abs(a8) < 0.015].max(); out8 = [go8(X)[palm].min() for X in O8]; wide8 = [off8(X)[palm].max() > 1.05 * wrist8 for X in O8]
        thumb = palm & (np.abs(a8 - 0.5 * L) < 0.035) & (P5[hd][:, 1] > 0) if case % 2 else palm & False; why = ""
        for X in O8[5:14]:      # while it is carried back: nothing hollow behind a flat face, where the cuff's edge could roll over
            at_, wd_ = go8(X), off8(X); deep_ = at_[palm].min(); far_ = at_[palm][wd_[palm] > 0.95 * wd_[palm].max()].min(); st_ = wd_[thin_].max()
            if wd_[palm].max() > 1.2 * wrist8 and (st_ < 0.6 * wrist8 or far_ - deep_ < 0.5 * (wd_[palm].max() - st_)):
                why = why or f"the palm is a wall: {1000 * (wd_[palm].max() - st_):.0f} mm higher than its stem ({100 * st_ / wrist8:.0f} % of the wrist) within {1000 * (far_ - deep_):.0f} mm"
        for i in range(n8 - 1):
            if wide8[i] and min(o for o, b in zip(out8[:i + 2], wide8) if b) > HOME:      # not once it has been in its own place
                X, Y = O8[i], O8[i + 1]; grew = np.abs(off8(Y) - off8(X))[palm].max()
                why = why or (f"the palm grows {grew * 1000:.0f} mm, {out8[i] * 100:.0f} cm from the wrist" if grew > 1e-3 and out8[i] < L else "the palm goes away from the wrist" if (go8(Y) - go8(X))[palm].max() > 1e-9 else "the stem is thicker than the wrist" if off8(X)[thin_].max(initial=0) > wrist8
                              else "the thumb is out" if thumb.any() and off8(X)[thumb].max() > 1.6 * off8(X)[palm & ~thumb].max() else "")
                why = why and f"step {i + 1} of {n8}: {why}" if "step" not in why else why
        why = why or ("the last step is not the hand" if np.abs(O8[-1] - P5).max() > 1e-9 else "the arm moved" if max(np.abs(X - P5)[~hand].max() for X in O8) > 1e-9 else "the wide palm was not carried from beyond the fingers to the wrist" if not (max(o for o, b in zip(out8, wide8) if b) > L and min(o for o, b in zip(out8, wide8) if b) < HOME) else "the palm went past its own place, towards the wrist" if min(out8) < gs.NECK - 0.002 else "")
        if why:
            bad.append(f"(8) {tag}: {why}")
# (9) what the program printed on Kaggle and Colab, 2026-12-12
import types, ppf_cloth
if FAULT == "cpu":
    ppf_cloth.usable = lambda p: None
for out_, code_, ok_ in (("backend: cuda\nlinked: cuda\nstamp: 75cc\n", 0, True), ("backend: cuda\nlinked: cuda\nunusable: nvidia-smi failed. An NVIDIA GPU with CUDA support is required.\n", 0, False),
                         ("backend: cuda\nunusable: CUDA device 0 cannot be identified from CUDA_VISIBLE_DEVICES='' on this multi-GPU machine.\n", 0, False), ("", 127, False), ("backend: cpu\n", 0, False)):
    try:
        ppf_cloth.usable(types.SimpleNamespace(stdout=out_, stderr="", returncode=code_)); got_ = True
    except AssertionError:
        got_ = False
    if got_ != ok_:
        bad.append(f"(9) goes on: {got_}, should: {ok_}, for a program that answers {out_[:60]!r} (exit {code_})")
if FAULT == "stay":
    gs.sway = lambda B, up=0.5, n=40, f=gs.sway: f(B, up, n)[:n // 2 + 1] * 2
for case in range(20):
    r = np.random.default_rng(10000 + 100 * seed + case); k = int(r.integers(2, 6)); up = r.uniform(0.2, 1); n = 2 * int(r.integers(16, 30)); P = np.cumsum(np.r_[r.normal(0, 1, (1, 30, 3)), np.repeat(r.normal(0, 0.1, (1, 30, 3)), k - 1, 0)], 0); A = np.array(gs.sway(P, up, n)); d = np.linalg.norm(A - P[-1], axis=(1, 2)) / np.linalg.norm(P[0] - P[-1])
    if max(d[0], d[-1]) > 1e-9 or abs(d.max() - up) > 1e-6 or np.abs(d - d[::-1]).max() > 1e-9 or np.abs(np.diff(d)).max() > 0.1 * up or np.abs(np.diff(A, axis=0)).max() > 0.2 * np.abs(P[0] - P[-1]).max():
        bad.append(f"(10) seed {seed} case {case}: from the last pose {d[0]:.2f}, {d.max():.2f} of the way back (told {up:.2f}), ends {d[-1]:.2f} off")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
