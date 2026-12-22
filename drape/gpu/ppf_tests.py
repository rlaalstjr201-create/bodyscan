"""The solver against physics it did not get from us, on the GPU host. All strips and discs fall in one scene.
  fit    the one number BEND_B, on one strip length
  units  which of three ways of writing a hinge's energy SEDDI's bending numbers are in: its 13 jerseys that are not in
         fabrics.json, each way, against the drape of SEDDI's own disc
  test   [seed]: random strips (stretch under own weight = rho g L^2 / 2E within 15 %; cantilever angle by Peirce within
         6 deg, along both threads of a cloth stiffer one way), and the five cotton
         jerseys of fabrics.json (not used in units) on the drape disc against SEDDI's simulated disc (mean |error|
         of the drape coefficient within 10 points). Mutants: FAULT=bend (bending x 8) or FAULT=stretch (x 3) must fail.
         Remembered folds: a flat strip whose reference shape is an arc turns by 0.35 of it, within 12 % (FAULT=memory: the whole of it).
         Two layers held together: a strip of them droops as Peirce says and within 1 deg of a strip of a cloth with 8 times the bending and twice the weight,
         along the soft and the stiff thread (FAULT=hem: one layer). A fold sharper than 1.6 rad is remembered as 1.6."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ppf_cloth as P
mode = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0; rng = np.random.default_rng(seed); FAULT = os.environ.get("FAULT", ""); T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fabrics.json"), encoding="utf-8"))
objs, want = {}, {}


def par(f):
    p = P.params(f, 0.0)
    for k in p:
        if (FAULT == "bend" and k.startswith("bend")) or (FAULT == "stretch" and k == "young-mod"):
            p[k] *= 8 if FAULT == "bend" else 3
    return p


def angle(l, c):
    th = np.radians(np.linspace(0.2, 89, 2000)); return np.degrees(th[np.argmin(np.abs(np.tan(th) / np.cos(th / 2) - l ** 3 / (8 * c ** 3)))])


def cantilever(k, c, l, rho, other=1.0, way=0, n=14):
    """way 0: the strip lies along UV x, 1: along UV y. other: how much stiffer the cloth bends across the strip"""
    h = l / n; g, F = P.strip(l + 6 * h, 0.04, h); B = rho * P.G * c ** 3; f = dict(Ew=150, Ef=150, Eb=110, rho=rho, Bw=B, Bf=B * other) if way else dict(Ew=150, Ef=150, Eb=110, rho=rho, Bf=B, Bw=B * other)
    objs[k] = dict(V=np.c_[g, np.zeros(len(g))] + [0, len(objs) * 0.5, 0], F=F, UV=g if way == 0 else np.c_[-g[:, 1], g[:, 0]], pin=g[:, 0] < 6 * h + 1e-9, par=par(f)); want[k] = ("droop", angle(l, c), (g, 6 * h, l))


if mode == "fit":
    for i, (c, l) in enumerate(((0.015, 0.02), (0.015, 0.03), (0.02, 0.03), (0.02, 0.04), (0.025, 0.04))):
        cantilever(f"c{i}", c, l, 0.17)
def disc(k, f, q, conv=None):
    n, m = 30, 96; gd = np.array([[0, 0]] + [[0.15 * a / n * np.cos(2 * np.pi * j / m), 0.15 * a / n * np.sin(2 * np.pi * j / m)] for a in range(1, n + 1) for j in range(m)]); Fd = [(0, 1 + j, 1 + (j + 1) % m) for j in range(m)]
    for i in range(1, n):
        for j in range(m):
            a, b, c, d = 1 + (i - 1) * m + j, 1 + (i - 1) * m + (j + 1) % m, 1 + i * m + j, 1 + i * m + (j + 1) % m; Fd += [(a, c, d), (a, d, b)]
    z = np.random.default_rng(q).normal(0, 1e-4, len(gd)); r = np.hypot(*gd.T); par_ = par(f) if conv is None else P.params(f, 0.0, conv)
    objs[k] = dict(V=np.c_[gd, np.where(r > 0.0901, z, 0)] + [3 + 0.5 * (q // 8), (q % 8) * 0.5, 0], F=np.array(Fd, np.int32), UV=gd, pin=r < 0.0901, par=par_); want[k] = ("disc", f["dc"], conv)


if mode == "units":
    O = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seddi_other_jerseys.json")))
    for q, (conv, k) in enumerate((c, k) for c in (0.75, 2.25, 4.5) for k in O):
        disc(f"{k}x{conv}", O[k], q, conv)
elif mode == "test":
    for i in range(3):
        Ew = rng.uniform(70, 240); Ef = Ew; Eb = rng.uniform(0.55, 0.9) * Ew; L = rng.uniform(0.2, 0.3); h = rng.uniform(0.008, 0.012); rho = 0.03 * 2 * Eb / (P.G * L)
        for way, a, E in (("thread", 0, Ew), ("bias", 45, Eb)):
            g, F = P.strip(L, 0.12, h); a = np.radians(a); k = f"hang{i}{way}"
            objs[k] = dict(V=np.c_[g[:, 1], np.full(len(g), len(objs) * 0.5), -g[:, 0]], F=F, UV=g @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]), pin=g[:, 0] < 1e-9, par=par(dict(Ew=Ew, Ef=Ef, Eb=Eb, Bw=1e-6, Bf=1e-6, rho=rho)))
            want[k] = ("grow", 100 * rho * P.G * L / (2 * E), (g, L))
            if way == "bias":      # the same strip, started pulled 12 % long and 5 % narrow: it must come back to the same length
                o = dict(objs[k]); o["V"] = o["V"] * [0.95, 1, 1.12] + [0, 20, 0]; o["UV"] = (g * [1.12, 0.95] if FAULT == "rest" else g) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); objs[f"pulled{i}"] = o; want[f"pulled{i}"] = want[k]
    for i in range(4):
        c = rng.uniform(0.012, 0.03); cantilever(f"cant{i}", c, c * rng.uniform(1.4, 2.3), rng.uniform(0.14, 0.3), other=1 if i < 2 else 4, way=i % 2)
    for i in range(2):      # a hem: Peirce's length grows by (8 / 2) ** (1 / 3)
        c = rng.uniform(0.011, 0.016); long = c * 4 ** (1 / 3); l = long * rng.uniform(1.4, 2.3); k = f"hem{i}"; rho = rng.uniform(0.14, 0.3); other = (4, 0.25)[i]
        cantilever(f"as{k}", long, l, 2 * rho, other=other, way=seed % 2)      # the same strip as one cloth: 2 rho g long^3 = 8 rho g c^3
        cantilever(k, c, l, rho, other=other, way=seed % 2); want[k] = ("droop", angle(l, long), want[k][2]); objs[k]["two"] = np.full(len(objs[k]["V"]), 0.0 if FAULT == "hem" else 1.0)
    for q, (k, f) in enumerate((k, f) for k, f in T.items() if "dc" in f and k[0] != "_"):      # only those whose disc is known
        disc(k, f, q)
    MEM = 0.35      # a flat strip, its width upright so that its weight does not bend it, whose reference shape is an arc: it must bend to MEM of the arc
    open("bend_memory.txt", "w").write(str(1.0 if FAULT == "memory" else MEM))      # read through host.sh's link
    y = len(objs) * 0.5; g, F = P.strip(0.1, 0.03, 0.005); s = np.maximum(g[:, 0] - 0.05, 0); rough = rng.normal(0, 1e-4, len(g)) * (g[:, 0] > 0.0201); B = 0.02 * P.G * 0.15 ** 3; turn = rng.uniform(2.0, 2.8)      # one sharp fold
    objs["sharp"] = dict(V=np.c_[g[:, 0], y + rough, g[:, 1]], F=F, UV=g, pin=g[:, 0] < 0.0201, par=par(dict(Ew=150, Ef=150, Eb=110, rho=0.02, Bw=B, Bf=B)), ref=np.c_[np.minimum(g[:, 0], 0.05) + s * np.cos(turn), s * np.sin(turn), g[:, 1]]); want["sharp"] = ("fold", np.degrees(1.6) * MEM, g)
    for i in range(3):
        L, h, turn = rng.uniform(0.08, 0.12), 0.005, rng.uniform(0.8, 2.2); c = rng.uniform(1.3, 1.8) * L; rho = 0.02; hold = 4 * h      # light and stiff: its weight does not count
        g, F = P.strip(L + hold, 0.03, h); s = np.maximum(g[:, 0] - hold, 0); r = L / turn; B = rho * P.G * c ** 3; y = len(objs) * 0.5
        rough = rng.normal(0, 1e-4, len(g)) * (g[:, 0] > hold + 1e-9)      # at a fold of exactly 0 deg the solver gives the force without the stiffness: a perfectly flat strip was thrown metres in one step
        objs[f"fold{i}"] = dict(V=np.c_[g[:, 0], y + rough, g[:, 1]], F=F, UV=g, pin=g[:, 0] < hold + 1e-9, par=par(dict(Ew=150, Ef=150, Eb=110, rho=rho, Bw=B, Bf=B)),
                                ref=np.c_[np.minimum(g[:, 0], hold) + r * np.sin(s / r), r * (1 - np.cos(s / r)), g[:, 1]]); want[f"fold{i}"] = ("fold", np.degrees(turn) * MEM, g)
P.patched(); t = time.time(); X, fs = P.solve("fabric_" + mode, objs, 400); print(f"{time.time() - t:.0f} s, {sum(len(o['V']) for o in objs.values())} points"); bad, dcs, by = [], [], {}


def shadow(P2, F):
    from PIL import Image, ImageDraw
    im = Image.new("1", (1400, 1400)); d = ImageDraw.Draw(im)
    for t_ in (P2[F] / 0.36 + 0.5) * 1400:
        d.polygon([tuple(p) for p in t_], fill=1)
    return np.asarray(im).sum() * (0.36 / 1400) ** 2


droops = {}
for k, (what, w, inf) in want.items():
    x = X[k]
    if what == "droop":
        g, x0, l = inf; e = g[:, 0] > g[:, 0].max() - 1e-9; a = np.degrees(np.arctan2(-x[e, 2].mean(), x[e, 0].mean() - x0)); droops[k] = a; one = droops.get('as' + k, a); ok = abs(a - w) <= 6 and abs(a - one) <= 1; print(f"{k}: droops {a:.1f} deg, should {w:.1f}", "" if ok else "  FAIL")
    elif what == "fold":
        last = np.unique(inf[:, 0].round(9))[-2:]; e = np.subtract(*(x[np.abs(inf[:, 0] - a) < 1e-8].mean(0) for a in last[::-1])); a = np.degrees(np.arctan2(e[1], e[0])); ok = abs(a / w - 1) <= 0.12; print(f"{k}: remembers {a:.1f} deg, should {w:.1f}", "" if ok else "  FAIL")
    elif what == "grow":
        g, L = inf; e = (g[:, 0] > L - 1e-9) & (np.abs(g[:, 1] - 0.06) < 0.02); a = 100 * (-x[e, 2].mean() / L - 1); ok = abs(a / w - 1) <= 0.15; print(f"{k}: grew {a:.2f} %, should {w:.2f} %", "" if ok else "  FAIL")
    else:
        p = x[:, :2] - objs[k]["V"][0, :2]; a = 100 * (shadow(p, objs[k]["F"]) - np.pi * 0.0081) / (np.pi * (0.0225 - 0.0081)); dcs.append(a - w); by.setdefault(inf, []).append(a - w); ok = True; print(f"{k}: drape coefficient {a:.0f}, published {w}")
    bad += [] if ok else [k]
if mode == 'units':
    for c, e in by.items():
        print(f'B = {c} k: mean error {np.mean(e):+.1f}, mean |error| {np.abs(e).mean():.1f}, worst {np.abs(e).max():.1f}')
elif dcs:
    dcs = np.array(dcs); ok = np.abs(dcs).mean() <= 10; bad += [] if ok else ["discs"]; print(f"discs: mean error {dcs.mean():+.0f}, mean |error| {np.abs(dcs).mean():.0f} points, worst {np.abs(dcs).max():.0f}")
print("PASS" if not bad else "FAIL " + ", ".join(bad))
import hashlib, ppf_cloth as P_; h = hashlib.sha256()      # what was tested, for gates.py gpu
for f_ in ("ppf_cloth.py", "ppf_tests.py", "fabrics.json", "build_solver.py"):
    h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f_), "rb").read().replace(b"\r\n", b"\n"))
print("no evidence: set by hand:", P_.SET_BY_HAND) if P_.SET_BY_HAND else print("EVIDENCE", h.hexdigest()[:16], mode, seed, FAULT or "none", "PASS" if not bad else "FAIL")
np.savez("fabric_" + mode + ".npz", **X); sys.exit(1 if bad else 0)
