"""Property tests of quality_gate.py on made-up cloth (random sizes, meshes, stretches):
  (1) stretch is what was put in: a cloth at its pattern's size reads 0, ribbed hem included; pulled by s % round or
      lengthwise it reads s; bending it into a tube or turning it in space changes nothing
  (2) in_body finds every point of a patch pushed into the body, however deep, and none of a cloth that stands off it
  (3) crossings equals the plain all-against-all answer, whatever the chunk size
  (4) a texture whose picture is missing fails
  (5) a point at the middle of the neckline is a fault on a crew neck, is none on a V-neck cut to the chart's depth and
      width, and is one again when the V is cut 1.8 times as deep as the chart says, or its sides bow where the chart's do not, or the other way round
  (7) weld_pairs never makes one point of two places of one panel that only touch in a fold, and does of a corner where
      different panels meet
  (9) turned_up reads the share of a hem or a cuff that is folded back, wherever it stands in space and however it waves, and 0 when none is
  (10) two seams that lie close together, as under an arm, are no crossing; the same cloth pushed through itself is one
  (8) a fabric passes as measured exactly when it is an entry of fabrics.json, value for value under its own name
Run: PYTHONPATH=".pylib;drape" python drape/test_quality_gate.py [seed]     FAULT=rib|deep|chunk|picture|neck|straight|stain|fold|fabric|short|joined plants a fault"""
import sys, os, json, tempfile
import numpy as np, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import quality_gate as q
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []


if FAULT == "straight":
    pa = q.point_angle; q.point_angle = lambda neck: pa({**neck, "bow_cm": 0.0})


def sheet(w, h, sp):
    nx, ny = max(int(w / sp), 3), max(int(h / sp), 3); x, y = np.meshgrid(np.linspace(0, w, nx + 1), np.linspace(0, h, ny + 1)); i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(); return np.c_[x.ravel(), y.ravel()], np.r_[np.c_[a, b, d], np.c_[a, d, c]]


def run(V, F, UV, body, shrink=None, sleeve=False, tex=None):
    d = tempfile.mkdtemp(); np.savez(d + "/draped.npz", V=V, F=F); np.savez(d + "/b.npz", V=body.vertices, F=body.faces)
    np.savez(d + "/box_mesh.npz", UV=UV, pid=np.zeros(len(V), int), sew=np.zeros((0, 2), int), names=np.array(["left_sleeve_f" if sleeve else "left_ftorso"]), shrink=np.zeros(len(V)) if shrink is None else shrink)
    if tex:
        np.savez(d + "/a_uv.npz", uv=UV / UV.max(0))
        if tex == "both":
            from PIL import Image; Image.new("RGB", (64, 64), (90, 20, 30)).save(d + "/a.png")
    return q.run("x", d + "/draped.npz", d + "/b.npz", d + "/a_uv.npz" if tex else None)


even = trimesh.sample.sample_surface_even; trimesh.sample.sample_surface_even = lambda m, n, seed: even(m, 3000 if m.area < 0.2 else 60000, seed=seed)      # small bodies here: fewer samples, the same spacing
if FAULT == "short":      # as it was: only the last centimetre and a half
    ar_ = np.arange; q.np = type("N", (), {"__getattr__": lambda s, k: (lambda *a: ar_(0.01, 0.016, 0.005) if a[:1] == (0.01,) else ar_(*a)) if k == "arange" else getattr(np, k)})()
if FAULT == "rib":
    q.rest_uv = lambda uv, sleeve, shrink: uv * (1 - shrink.min(1)[:, None, None])
if FAULT == "deep":
    q.inside = lambda X, V, F: np.zeros(len(X), bool)
for case in range(3):
    r = np.random.default_rng(1000 * seed + case); w, h, sp = r.uniform(0.3, 0.6), r.uniform(0.3, 0.6), r.uniform(0.015, 0.025); P, F = sheet(w, h, sp); tag = f"seed {seed} case {case} w {w:.2f} h {h:.2f}"
    far = trimesh.creation.icosphere(2, 0.1); far.apply_translation([9, 9, 9]); Q, _ = np.linalg.qr(r.normal(size=(3, 3))); Q *= np.sign(np.linalg.det(Q)); R = w / (2 * np.pi) * 1.2; tube = lambda U: np.c_[R * np.cos(U[:, 0] / R), R * np.sin(U[:, 0] / R), U[:, 1]] @ Q.T
    # (1) the cloth's rest shape with a ribbed hem: the rib's rows are narrower by its shrink; here the whole sheet is rib or none
    for slv in (False, True):
        for s in (0.0, r.uniform(0.05, 0.3)):
            a, b = r.uniform(0.02, 0.25, 2) * [1, 0] if r.random() < 0.5 else r.uniform(0.02, 0.25, 2) * [0, 1]; k = 1 if slv else 0; sc = np.ones(2); sc[k] = 1 - s      # a sleeve goes round along the pattern's y
            for e in (np.zeros(2), np.array([a, b])):
                got = run(tube(P * sc * (1 + e)), F, P, far, shrink=np.full(len(P), s), sleeve=slv)["stretch"][0]; want = 100 * e.max(); curve = 100 * (1 - np.sinc(sp * 1.5 / R / 2 / np.pi)) + 0.15
                if abs(got - want) > curve * 1.3 + 0.1:
                    bad.append(f"(1) {tag} sleeve {slv} rib {s:.2f} pulled {np.round(e, 3)}: reads {got}, should {want:.1f}")
    # (9) the garment's end, waving, with a share of its last 1.2 to 10 cm folded back over the outside
    for slv in (False, True):
        share = r.uniform(0.15, 0.6) if r.random() < 0.7 else 0.0; fold9 = r.choice([0.012, 0.02, 0.03, 0.05, 0.1]); U9, _ = sheet(w, max(h, 0.4), 0.005); along, up = U9[:, 0], U9[:, 1]; wave = r.uniform(0, 0.01) * np.sin(along * 2 * np.pi / r.uniform(0.04, 0.1)); back = (along < share * w) & (up < fold9) & (share > 0)
        V9 = np.c_[along, wave + 0.004 * back, np.where(back, 2 * fold9 - up, up)] @ Q.T; uv9 = U9 if not slv else np.c_[-up, along]
        got9 = (lambda t: t(V9, uv9, np.zeros(len(V9), int), ["right_sleeve_f" if slv else "left_ftorso"]))(q.turned_up)[0]
        if abs(got9 - 100 * share) > 6:
            bad.append(f"(9) {tag} sleeve {slv}: {100 * share:.0f} % of the edge is folded back by {100 * fold9:.1f} cm, read as {got9:.0f} %")
    # (2) a sheet before a ball; a patch pushed in
    ball = trimesh.creation.icosphere(4, 0.25); D = r.uniform(0.01, 0.2); V = np.c_[P[:, 0] - w / 2, np.full(len(P), -0.26), P[:, 1] - h / 2]; hit = np.linalg.norm(V[:, [0, 2]], axis=1) < 0.06; V2 = V.copy(); V2[hit, 1] += 0.01 + D; n0, n1 = (run(v, F, P, ball)["in_body"][0] for v in (V, V2)); deep = (np.linalg.norm(V2, axis=1) < 0.247).sum(); most = (np.linalg.norm(V2, axis=1) < 0.25).sum()
    if n0 or not deep <= n1 <= most:
        bad.append(f"(2) {tag}: patch {D * 100:.1f} cm deep: {n1} points found of {deep}; standing off: {n0}")
    # (3)
    X = r.normal(size=(60, 3)) * 0.1; T = r.permuted(np.tile(np.arange(60), (40, 1)), axis=1)[:, :3]; E = np.unique(np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1), axis=0); want = set()
    for e in E:
        for t in T:
            if not set(e) & set(t):
                M = np.c_[X[e[0]] - X[e[1]], X[t[1]] - X[t[0]], X[t[2]] - X[t[0]]]; x = np.linalg.solve(M, X[e[0]] - X[t[0]])
                if 0 < x[0] < 1 and x[1] > 0 and x[2] > 0 and x[1] + x[2] < 1:
                    want.add(tuple(e))
    got = set(map(tuple, q.crossings(X, T, chunk=int(r.integers(3, 50))).tolist())); got = set(list(got)[1:]) if FAULT == "chunk" else got
    if got != want:
        bad.append(f"(3) {tag}: {len(got ^ want)} edges differ of {len(want)}")
    # (4)
    g1, g2 = run(V, F, P, far, tex="both"), run(V, F, P, far, tex="uv only"); g2 = {k: v for k, v in g2.items() if k != "tex_shade"} if FAULT == "picture" else g2
    if g1["tex_shade"][0] > q.LIMITS["tex_shade"] or g2.get("tex_shade", (0,))[0] <= q.LIMITS["tex_shade"]:
        bad.append(f"(4) {tag}: picture there {g1['tex_shade'][0]}, missing {g2.get('tex_shade')}")
    # (6) a plain cloth's texture, thread noise and a small label on it, and the same with a band of shade painted on
    from PIL import Image
    d = tempfile.mkdtemp(); T6 = np.clip(np.array([90, 20, 30]) * r.uniform(0.7, 2) * (1 + r.normal(0, 0.08, (900, 900, 1))), 0, 255); T6[40:100, 50:120] = 235; wd = r.uniform(0.02, 0.05); x6 = int(r.integers(200, 700)); T7 = T6.copy(); T7[:, x6:x6 + int(900 * wd)] *= r.uniform(0.3, 0.6); n6 = []
    for T_ in (T6, T7):
        Image.fromarray(T_.astype(np.uint8)).save(d + "/a.png"); tuv6 = P / P.max(0); n6.append((lambda *a: 0.0 if FAULT == "stain" else q.tex_stain(*a)[0])(d + "/a.png", tuv6, P, F, np.zeros(len(P), int), str))
    if n6[0] > q.LIMITS["tex_stain"] or n6[1] <= q.LIMITS["tex_stain"] or abs(n6[1] - n6[0] - 100 * wd) > 1.5:
        bad.append(f"(6) {tag}: stain {n6}, should be under 1 and {100 * wd:.1f} more")
    # (5) two front halves joined at the centre, the neckline a straight V
    W_, D_, H_ = r.uniform(0.12, 0.2), r.uniform(0.12, 0.2), 0.6; xs = np.linspace(0, 0.25, 40); U, f5 = [], []
    for s in (1, -1):
        g_ = np.array([[x, y * (H_ - max(0, D_ * (1 - x / (W_ / 2))))] for x in xs for y in np.linspace(0, 1, 20)]); i = np.arange(800).reshape(40, 20); t = np.r_[np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]]; U.append(g_ * [s, 1]); f5.append(t + 800 * (s < 0))
    U, f5 = np.vstack(U), np.vstack(f5); d = tempfile.mkdtemp(); np.savez(d + "/draped.npz", V=np.c_[U[:, 0], np.zeros(1600), U[:, 1]], F=f5); np.savez(d + "/b.npz", V=far.vertices, F=far.faces); np.savez(d + "/box_mesh.npz", UV=U, pid=np.repeat([0, 1], 800), sew=np.c_[np.arange(20), np.arange(20) + 800], names=np.array(["left_ftorso", "right_ftorso"]))
    nk = lambda shape, k=1.0, b=0.0: q.run("x", d + "/draped.npz", d + "/b.npz", neck={"shape": shape, "front_depth_cm": 100 * D_ / k, "width_cm": 100 * W_, "bow_cm": b})["notch"][0]; b5 = 0.12 * 100 * np.hypot(W_ / 2, D_)
    n5 = [nk("CircleNeckHalf"), nk("CircleNeckHalf" if FAULT == "neck" else "VNeckHalf"), nk("VNeckHalf", 1.8), nk("VNeckHalf", 1.0, b5)]
    L5 = np.hypot(W_ / 2, D_); t5 = np.linspace(0, 1, 400); o5 = 4 * b5 / 100 * t5 * (1 - t5); cx, cy = t5 * W_ / 2 + o5 * D_ / L5, H_ - D_ + t5 * D_ - o5 * W_ / 2 / L5      # from the point up, pushed out square to the straight side
    UVb = U.copy(); s5 = np.abs(UVb[:, 0]); top = H_ - np.maximum(0, D_ * (1 - s5 / (W_ / 2))); UVb[:, 1] *= np.interp(s5, cx, cy, right=H_) / top
    np.savez(d + "/draped.npz", V=np.c_[UVb[:, 0], np.zeros(1600), UVb[:, 1]], F=f5); np.savez(d + "/box_mesh.npz", UV=UVb, pid=np.repeat([0, 1], 800), sew=np.c_[np.arange(20), np.arange(20) + 800], names=np.array(["left_ftorso", "right_ftorso"])); n5 += [nk("VNeckHalf", 1.0, b5), nk("VNeckHalf")]
    if n5 != [1, 0, 1, 1, 0, 1]:
        bad.append(f"(5) {tag}: faults for a crew neck, a V as the chart, a V too deep, a straight V where the photo's bows, a bowed V as the chart, a bowed V where the photo's is straight: {n5}, should be 1, 0, 1, 1, 0, 1")
# (7)
if FAULT == "fold":
    wp = q.weld_pairs; q.weld_pairs = lambda n, sew, V=None, dist=0.006, pid=None: wp(n, sew, V, dist)
for case in range(20):
    r = np.random.default_rng(7000 + 1000 * seed + case); n = int(r.integers(4, 12)); L = np.c_[np.arange(n) * 0.02, np.zeros((n, 2))]; V = np.vstack([L, L, L + [0, 0.003, 0], L + [0, 0.003, 0]]); pid = np.repeat([0, 1, 0, 2], n); sew = np.vstack([np.c_[np.arange(n), n + np.arange(n)], np.c_[2 * n + np.arange(n), 3 * n + np.arange(n)]])      # two seams of panel 0, 3 mm apart in a fold
    inv = q.weld_pairs(4 * n, sew, V, pid=pid); far = q.weld_pairs(4 * n, sew, V, pid=np.repeat([0, 1, 3, 2], n))
    if (inv[:n] == inv[2 * n:3 * n]).any() or (inv[:n] != inv[n:2 * n]).any() or (far[:n] != far[2 * n:3 * n]).any():
        bad.append(f"(7) seed {seed} case {case}: two places of one panel became one point, or a corner of four panels did not")
    o = r.permutation(3); M = np.vstack([np.vstack([L, L]) + [0, 0.005 * k, 0] for k in o]); inv = q.weld_pairs(6 * n, np.c_[np.arange(6 * n).reshape(3, 2, n)[:, 0].ravel(), np.arange(6 * n).reshape(3, 2, n)[:, 1].ravel()], M, pid=np.concatenate([np.repeat([(0, 1), (2, 3), (0, 4)][k], n) for k in o])).reshape(3, 2, n)      # three seams side by side, the outer two both of panel 0
    if (inv[list(o).index(0), 0] == inv[list(o).index(2), 0]).any():
        bad.append(f"(7) seed {seed} case {case}: two places of one panel became one point through a third")
# (10)
if FAULT == "joined":      # the points other measures join are joined here too
    def joined(V, F, sew):
        inv = q.weld_pairs(len(V), sew, V)
        P = np.zeros((inv.max() + 1, 3))
        np.add.at(P, inv, V)
        Fw = inv[F]
        Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
        return q.crossings(P / np.bincount(inv)[:, None], Fw)[:, 0]
    q.cloth_crossings = joined


def two_seams(r, through):
    """two pairs of sewn strips, one 4 to 5.5 mm above the other, bent down over it like a roof and turned against it;
    through: pushed below it from the third point on"""
    n, gap, turn, roof = 14, r.uniform(0.004, 0.0055), r.uniform(0.2, 0.5), r.uniform(0.3, 0.45)
    V, F, sew = [], [], []
    for up in (0, 1):
        for side in (-1, 1):
            at = len(V) * 2 * n
            x = np.repeat(np.arange(n) * 0.005, 2)
            y = np.tile([0.0, side * 0.006], n)
            a = turn * up
            z = up * (gap - roof * np.abs(y) - through * 2 * gap * (x > 0.0075))
            V.append(np.c_[np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y, z])
            quad = at + 2 * np.arange(n - 1)[:, None]
            F += [quad + [0, 1, 2], quad + [1, 3, 2]]
            sew.append(at + 2 * np.arange(n))
    return np.concatenate(V), np.concatenate(F), np.concatenate([np.c_[sew[0], sew[1]], np.c_[sew[2], sew[3]]])


for case in range(30):
    r = np.random.default_rng(10000 + 1000 * seed + case)
    clean, pushed = (len(q.cloth_crossings(*two_seams(r, t))) for t in (False, True))
    if clean or not pushed:
        bad.append(f"(10) seed {seed} case {case}: two seams close together read {clean} crossings, pushed through each other {pushed}")
# (8)
tab = json.load(open(os.path.join(os.path.dirname(os.path.abspath(q.__file__)), "fabrics.json"), encoding="utf-8")); fabs = [k for k in tab if k[0] != "_"]; r = np.random.default_rng(8000 + seed); ask = (lambda u: u.get("name") in tab) if FAULT == "fabric" else (lambda u: q.measured(u, tab))
for k in fabs:
    f = dict(tab[k], name=k); v = r.choice([x for x in f if isinstance(f[x], (int, float))]); wrong = {"nothing": {}, "only a name": {"name": k}, f"{v} changed": {**f, v: f[v] * (1 + r.choice([-1, 1]) * r.uniform(0.001, 0.5))}, f"{v} left out": {x: y for x, y in f.items() if x != v}, "a value more": {**f, "damp": 1.0}, "another's name": {**f, "name": fabs[fabs.index(k) - 1]}, "no name": dict(tab[k]), "unknown name": {**f, "name": k + "x"}}
    bad += [f"(8) seed {seed} {k}: taken as measured: {w}" for w, u in wrong.items() if ask(u)] + ([] if ask(f) else [f"(8) seed {seed} {k}: refused as it is in the table"])
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:8])); sys.exit(1 if bad else 0)
