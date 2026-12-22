"""The three cuts make_tee.py makes into GarmentCode's pattern, on random sizes:
(1) cut_cap: the sleeve's armhole edge is exactly as long as the body's, and the under-arm side shorter than the over-arm by the cap;
(2) crew_depth: the front neckline is as deep and as wide as the chart says, level at the centre, and nothing else moves;
(3) smooth_neck: front and back neckline run on in one line over the shoulder seam, the back one level at the centre, as deep and wide as before, never turning back.
(4) bow_neck: a V's side lies b cm outside the straight line at its middle and nowhere further, its ends and the rest of the panel stay.
(5) true_armhole: where armhole, cap, shoulder and side seams meet the corners make 180 degrees in pairs (360 round the point), cap and armhole are one length, the armhole
stays inside the straight panel and above the under-arm, the cap keeps its height, and only the sleeve's under-arm corner moves.
(6) join_armhole: an armhole cut in two at a random place near its end comes back as it was, with every seam between the same edges as before; a whole one is not touched.
(7) to_chart: shoulder and chest come out as the chart says, the shoulder's tip on its own line, the under-arm corner straight out, nothing else moved.
(8) with the sleeve's width given, cut_cap and true_armhole make it that wide, cap and armhole still one length and their corners square, only the under-arm corner moved.
(9) raise_armhole: after it true_armhole gives the sleeve the width and the cap asked for; the under-arm corners moved straight up or down, all by the
same, so that front and back side seam stay as long as each other, and nothing else moved.
(10) sleeve_edge: a sleeve the photo shows can be cut whatever arm hole the body still has, wider than it too, and has the photo's width and cap;
where the photo shows none its edge is the arm hole's.
(11) as (9) for a short sleeve, whose cap takes up half to nearly all of its length; where the photo shows none, a short sleeve's cap is half
its arm hole (0.45 to 0.6) and a long one's a quarter.
Run: PYTHONPATH=".pylib;drape" python drape/test_make_tee.py [seed]     FAULT=stays|front|flat|deep|peak|inward|chord|short|split|seam|narrow|level|twice|ratio|default|past|oneshare plants a fault"""
import sys, os, ast, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from prep_panels_lib import sample_edge, panel_outline
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_tee.py"), encoding="utf-8").read(); ns = {"np": np, "copy": copy, "sample_edge": sample_edge, "panel_outline": panel_outline}      # the file is a script: only these are taken
for x in ast.parse(src).body:
    if (isinstance(x, ast.FunctionDef) and x.name in ("cut_cap", "crew_depth", "smooth_neck", "bow_neck", "true_armhole", "join_armhole", "as_cut", "to_chart", "raise_armhole", "sleeve_edge", "cap_share")) or (isinstance(x, ast.Assign) and (getattr(x.targets[0], "id", "") == "CAP_SHARE" or "SHORT_SHARE" in ast.dump(x.targets[0]) or "SEAM_SHARE" in ast.dump(x.targets[0]))):
        exec(ast.get_source_segment(src, x), ns)
if FAULT == "flat":
    ns["CAP_SHARE"] = 0.0
for case in range(40):
    r = np.random.default_rng(1000 * seed + case); L, ah, s = r.uniform(16, 60), r.uniform(18, 30), r.choice([-1, 1]); V = np.array([[0, 0], [s * L, 0], [s * L, -ah], [0, -r.uniform(8, 18)]]); W = V.copy(); ns["cut_cap"](W, 1, 2, ah); cap = L - abs(W[2, 0])
    if abs(np.linalg.norm(W[2] - W[1]) - ah) > 1e-9 or not 5 * ah / 28 - 1e-9 <= cap <= 9 * ah / 25 or W[2, 1] >= 0 or (W[[0, 1, 3]] != V[[0, 1, 3]]).any():
        bad.append(f"(1) seed {seed} case {case}: sleeve {L:.1f}, armhole {ah:.1f}: edge {np.linalg.norm(W[2] - W[1]):.2f} long, cap {cap:.1f}")
    w, d0, d1, H = r.uniform(6, 11), r.uniform(8, 12), r.uniform(4, 11), r.uniform(50, 75); d0 = max(d0, w * 1.05); pat = {"panels": {}}
    for n, k in (("left_ftorso", 1), ("right_ftorso", -1), ("left_btorso", 1)):
        rev = r.random() < 0.5; e = [1, 2] if rev else [2, 1]; pat["panels"][n] = {"vertices": [[0, 0], [0, H - d0], [k * w, H], [k * 25, H - 6], [k * 25, 0]], "edges": [{"endpoints": [0, 1]}, {"endpoints": e, "label": "left_collar", "curvature": {"type": "circle", "params": [(w ** 2 + d0 ** 2) / 2 / d0, 0, int((k > 0) == rev)]}}]}
    old = copy.deepcopy(pat); ns["crew_depth"](pat, d1) if FAULT != "deep" else None
    for n, pn in pat["panels"].items():
        want = d1 if "ftorso" in n else d0; P = np.array(pn["vertices"]); c = sample_edge(P, pn["edges"][1], 200); c = c if abs(c[0, 0]) < 1e-9 else c[::-1]; t = c[1] - c[0]; level = abs(np.degrees(np.arctan2(t[1], abs(t[0])))); same = np.abs(np.delete(P - np.array(old["panels"][n]["vertices"]), 1, 0)).max()
        if abs(np.ptp(c[:, 1]) - want) > 1e-6 or abs(c[-1, 1] - H) > 1e-9 or level > 1.5 or same > 0 or np.abs(c[:, 0]).max() > max(w, (w ** 2 + want ** 2) / 2 / want) + 1e-6:
            bad.append(f"(2) seed {seed} case {case} {n}: depth {np.ptp(c[:, 1]):.2f} should be {want:.2f}, {level:.1f} deg off level at the centre, other corners moved {same:.2g}")
for case in range(40):
    r = np.random.default_rng(7000 + 1000 * seed + case); w, df, db, sl, v, H = r.uniform(7, 10), r.uniform(6, 18), r.uniform(1.5, 4), r.uniform(0.2, 0.45), bool(case % 2), 60.0; pat = {"panels": {}}; arc = lambda d: max((w ** 2 + d ** 2) / (2 * d), w * 1.001)
    for n, k, d in (("left_ftorso", 1, df), ("right_ftorso", -1, df), ("left_btorso", 1, db), ("right_btorso", -1, db)):
        rev = r.random() < 0.5; e = {"endpoints": [1, 2] if rev else [2, 1], "label": "x_collar"}; e.update({} if v and "f" in n[-7:-5] else {"curvature": {"type": "circle", "params": [arc(d), 0, int((k > 0) == rev)]}}); pat["panels"][n] = {"vertices": [[0, 0], [0, H - d], [k * w, H], [k * 24, H - sl * (24 - w)], [k * 24, 0]], "edges": [{"endpoints": [0, 1]}, e, {"endpoints": [2, 3]}, {"endpoints": [3, 4]}, {"endpoints": [4, 0]}]}
    old = copy.deepcopy(pat); ns["smooth_neck"](pat) if FAULT != "peak" else None; way = lambda q: (q[2] - q[0]) / np.linalg.norm(q[2] - q[0])
    for side, k in (("left", 1), ("right", -1)):
        turn = []
        for kind in ("ftorso", "btorso"):
            pn = pat["panels"][f"{side}_{kind}"]; P = np.array(pn["vertices"], float); q = sample_edge(P, pn["edges"][1], 400); q = q if np.allclose(q[0], P[2]) else q[::-1]; s = P[3] - P[2]; turn.append(np.degrees(np.arccos(np.clip(way(q) @ s / np.linalg.norm(s), -1, 1))))
        step = np.diff(q, axis=0); end = abs(np.degrees(np.arctan2(step[-1, 1], abs(step[-1, 0]))))
        if abs(sum(turn) - 180) > 4 or end > 3 or (step[:, 1] > 1e-9).any() or (step[:, 0] * k > 0.02).any() or P.tolist() != old["panels"][f"{side}_btorso"]["vertices"]:
            bad.append(f"(3) seed {seed} case {case} {side}, {'V' if v else 'round'} {df:.1f} deep: {sum(turn):.0f} deg over the shoulder (180), {end:.1f} deg off level at the back, rises {step[:, 1].max():.4f}, turns out {(step[:, 0] * k).max():.4f}; neck {w:.1f} wide, back {db:.1f} deep")
for case in range(40):
    r = np.random.default_rng(9000 + 1000 * seed + case); w, dv, b, H = r.uniform(7, 11), r.uniform(9, 22), r.uniform(0.2, 2.5), 60.0; pat = {"panels": {}}
    for n, k in (("left_ftorso", 1), ("right_ftorso", -1)):
        pat["panels"][n] = {"vertices": [[0, 0], [0, H - dv], [k * w, H], [k * 24, H - 6], [k * 24, 0]], "edges": [{"endpoints": [0, 1]}, {"endpoints": [1, 2] if r.random() < 0.5 else [2, 1], "label": "x_collar"}, {"endpoints": [2, 3]}]}
    old = copy.deepcopy(pat); ns["bow_neck"](pat, -b if FAULT == "inward" else b)
    for n, k in (("left_ftorso", 1), ("right_ftorso", -1)):
        pn = pat["panels"][n]; q = sample_edge(np.array(pn["vertices"], float), pn["edges"][1], 401); A, B = np.array([0, H - dv]), np.array([k * w, H]); d = (B - A) / np.linalg.norm(B - A); off = (q - A) @ np.array([k * d[1], -k * d[0]])      # positive: away from the neck hole
        if abs(off.max() - b) > 0.01 or abs(off[len(off) // 2] - b) > 0.01 or off.min() < -1e-6 or pn["vertices"] != old["panels"][n]["vertices"] or [pn["edges"][0], pn["edges"][2]] != [old["panels"][n]["edges"][0], old["panels"][n]["edges"][2]]:
            bad.append(f"(4) seed {seed} case {case} {n}: bowed by {off.min():.2f}..{off.max():.2f} cm, should be {b:.2f}")
def corner(pn, i):
    """the panel's angle at its vertex i, degrees"""
    V = np.array(pn["vertices"], float); d = []
    for e in pn["edges"]:
        if i in e["endpoints"]:
            q = sample_edge(V, e, 800); q = q if np.allclose(q[0], V[i]) else q[::-1]; d.append((q[2] - q[0]) / np.linalg.norm(q[2] - q[0]))
    return np.degrees(np.arccos(np.clip(d[0] @ d[1], -1, 1)))


for case in range(40):
    r = np.random.default_rng(11000 + 1000 * seed + case); sh, ch, H, ah, sl, L, op = r.uniform(19, 28), r.uniform(23, 30), 60.0, r.uniform(20, 28), r.uniform(0.15, 0.45), r.uniform(16, 60), r.uniform(9, 19); ch = max(ch, sh + r.uniform(-1, 4)); pat = {"panels": {}}; ring = lambda m: [{"endpoints": [i, (i + 1) % m]} for i in range(m)]
    for n, k in (("left_ftorso", 1), ("right_btorso", -1)):
        y = H - sl * (sh - 8); E = ring(6); E[3]["label"] = "x_armhole"; pat["panels"][n] = {"vertices": [[0, 0], [0, H - 5], [k * 8, H], [k * sh, y], [k * ch, y - ah], [k * (ch + r.uniform(-2, 1)), 0]], "edges": E}
        if r.random() < 0.5:
            E[3]["endpoints"] = E[3]["endpoints"][::-1]
        cap = 7 / 26.5 * ah; w = np.sqrt(ah ** 2 - cap ** 2); pat["panels"][n.replace("torso", "sleeve")] = {"vertices": [[0, 0], [k * L, 0], [k * (L - cap), -w], [0, -min(op, w)]], "edges": ring(4)}
    old = copy.deepcopy(pat); src_ = ast.get_source_segment(src, next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "true_armhole"))
    if FAULT == "chord":
        src_ = src_.replace('e["curvature"] = {', 'e["kept"] = {'); exec(src_, ns)
    if FAULT == "short":
        src_ = src_.replace("lo, hi = 0.6 * want, want\n", "lo, hi = 0.6 * want, 0.8 * want\n"); exec(src_, ns)
    if FAULT == "narrow":
        ns["as_cut"] = lambda q: {"어깨너비": 2 * sh + 1.9, "가슴단면": 2 * ch, "밑단단면": 0, "총장": H}
    half = [abs(x["vertices"][5][0]) for n, x in pat["panels"].items() if "torso" in n]; cut_, want_ = ns["as_cut"]({"panels": {m + n[n.index("_"):]: x for n, x in pat["panels"].items() for m in ("left", "right")}}), {"어깨너비": 2 * sh, "가슴단면": 2 * ch, "밑단단면": sum(half), "총장": H}      # (5) its sizes are read as it was drawn
    if any(abs(cut_[k] - want_[k]) > 0.15 for k in want_):
        bad.append(f"(5) seed {seed} case {case}: drawn {({k: round(float(v), 1) for k, v in want_.items()})}, read {({k: round(float(v), 1) for k, v in cut_.items()})}")
    ns["true_armhole"](pat)
    for a, b in (("left_ftorso", "left_fsleeve"), ("right_btorso", "right_bsleeve")):
        T, S = pat["panels"][a], pat["panels"][b]; V, W = np.array(T["vertices"]), np.array(S["vertices"]); q, c = sample_edge(V, T["edges"][3], 800), sample_edge(W, S["edges"][1], 800); ln = lambda z: np.linalg.norm(np.diff(z, axis=0), axis=1).sum(); ang = [corner(T, 3), corner(S, 1), corner(T, 4), corner(S, 2)]; mean = np.mean([ln(sample_edge(np.array(pat["panels"][x]["vertices"]), pat["panels"][x]["edges"][3], 800)) for x in ("left_ftorso", "right_btorso")])
        moved = np.abs(V - np.array(old["panels"][a]["vertices"])).max() + np.abs(np.delete(W - np.array(old["panels"][b]["vertices"]), 2, 0)).max() + abs(W[2, 0] - old["panels"][b]["vertices"][2][0]); out_ = (np.abs(q[:, 0]) - max(sh, ch)).max()
        if max(abs(z - 90) for z in ang) > 1.5 or abs(ln(c) - mean) > 0.05 or moved > 1e-9 or out_ > 0.05 or q[:, 1].min() < V[4, 1] - 0.6 or (np.abs(q[:, 0]) < 0.6 * sh).any():
            bad.append(f"(5) seed {seed} case {case} {a}: corners {np.round(ang)} (90 each), armhole {mean:.2f}, cap {ln(c):.2f} cm, other corners moved {moved:.2g}, {out_:.2f} cm outside, {V[4, 1] - q[:, 1].min():.2f} below the under-arm, narrowest {np.abs(q[:, 0]).min():.1f} of {sh:.1f}")
if FAULT in ("split", "seam"):
    src_ = ast.get_source_segment(src, next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "join_armhole")); was = src_
    src_ = src_.replace("if len(es) < 2:", "if True:") if FAULT == "split" else src_.replace('whole[x["panel"]].index(x["edge"])', 'x["edge"]'); assert src_ != was; exec(src_, ns)
for case in range(60):
    r = np.random.default_rng(13000 + 1000 * seed + case); pat = {"panels": {}, "stitches": []}
    def ring_(V, shift):      # the same outline, its corners numbered from another one
        m = len(V); V = np.roll(np.array(V, float), shift, 0); return {"vertices": V.tolist(), "edges": [{"endpoints": [i, (i + 1) % m]} for i in range(m)]}
    cut = {}; roll = {}
    for s_, k in (("left", 1), ("right", -1)):
        sh, ah, L = r.uniform(19, 28), r.uniform(20, 30), r.uniform(18, 60); cut[s_] = [None, "f", "b"][r.integers(3)]; t = r.uniform(0.002, 0.2)
        for h in "fb":
            T = [[0, 0], [0, 55], [k * 8, 60], [k * sh, 55], [k * (sh + 2), 55 - ah], [k * (sh + 1), 0]]; S = [[0, 0], [-k * L, 0], [-k * (L - 6), -ah], [0, -10]]
            if cut[s_] == h:
                T.insert(4, (np.array(T[3]) + t * np.subtract(T[4], T[3])).tolist())
            elif cut[s_]:
                S.insert(2, (np.array(S[1]) + t * np.subtract(S[2], S[1])).tolist())
            for n, V in ((f"{s_}_{h}torso", T), (f"{s_}_sleeve_{h}", S)):
                roll[n] = int(r.integers(len(V))); pat["panels"][n] = ring_(V, roll[n])
        at = lambda n, e: {"panel": n, "edge": (e + roll[n]) % len(pat["panels"][n]["edges"])}; g = {"f": "b", "b": "f"}
        for h in "fb":
            me, other = cut[s_] == h, cut[s_] == g[h]      # this torso is cut, or the other one (then this one's sleeve is)
            pat["stitches"].append([at(f"{s_}_{h}torso", 4 if me else 3), at(f"{s_}_sleeve_{h}", 2 if other else 1)])
            if me:
                pat["stitches"].append([at(f"{s_}_{h}torso", 3), at(f"{s_}_sleeve_{g[h]}", 1)])
        nb = {n: len(pat["panels"][n]["edges"]) for n in pat["panels"]}; pat["stitches"].append([at(f"{s_}_ftorso", 2), at(f"{s_}_btorso", 2)]); pat["stitches"].append([at(f"{s_}_ftorso", nb[f"{s_}_ftorso"] - 2), at(f"{s_}_btorso", nb[f"{s_}_btorso"] - 2)])
    ends = lambda x: np.array(pat["panels"][x["panel"]]["vertices"])[pat["panels"][x["panel"]]["edges"][x["edge"]]["endpoints"]]; line = lambda x: (x["panel"], tuple(sorted(tuple(np.round(q, 6)) for q in ends(x))))
    before = {frozenset(line(x) for x in st) for st in pat["stitches"]}; n0 = copy.deepcopy(pat); ns["join_armhole"](pat); after = {frozenset(line(x) for x in st) for st in pat["stitches"]}; wrong = []
    for s_ in ("left", "right"):
        for h in "fb":
            T, S = pat["panels"][f"{s_}_{h}torso"], pat["panels"][f"{s_}_sleeve_{h}"]; arm = [st for st in pat["stitches"] if {x["panel"] for x in st} == {f"{s_}_{h}torso", f"{s_}_sleeve_{h}"}]; cross = [st for st in pat["stitches"] if {x["panel"] for x in st} == {f"{s_}_{h}torso", f"{s_}_sleeve_{g[h]}"}]
            if len(T["vertices"]) != 6 or len(S["vertices"]) != 4 or len(T["edges"]) != 6 or len(S["edges"]) != 4 or len(arm) != 1 or cross:
                wrong.append(f"{s_} {h}: {len(T['vertices'])} and {len(S['vertices'])} corners (6, 4), {len(arm)} armhole seams (1), {len(cross)} across"); continue
            a = {x["panel"]: ends(x) for x in arm[0]}; y = np.sort(a[f"{s_}_{h}torso"][:, 1]); z = np.sort(a[f"{s_}_sleeve_{h}"][:, 1])
            if abs(y[1] - 55) > 1e-6 or y[0] > 36 or abs(z[1]) > 1e-6 or z[0] > -19 or "armhole" not in (T["edges"][next(x["edge"] for x in arm[0] if "torso" in x["panel"])].get("label") or ""):
                wrong.append(f"{s_} {h}: the armhole runs from {y[1]:.1f} to {y[0]:.1f}, the cap from {z[1]:.1f} to {z[0]:.1f}")
    body = {q for q in before if not any("sleeve" in x[0] for x in q)}
    if not body <= after or len(pat["stitches"]) != 8 or (cut == {"left": None, "right": None} and (before != after or [p_["vertices"] for p_ in pat["panels"].values()] != [p_["vertices"] for p_ in n0["panels"].values()])):
        wrong.append(f"{len(body - after)} of the body's seams lie elsewhere, {len(pat['stitches'])} seams (8)")
    bad += [f"(6) seed {seed} case {case} cut {cut}: {w_}" for w_ in wrong]
for case in range(60):
    r = np.random.default_rng(17000 + 1000 * seed + case); sh, ch, H, ah = r.uniform(19, 28), r.uniform(23, 30), 60.0, r.uniform(20, 28); pat = {"panels": {}}; want = {"어깨너비": 2 * sh + r.uniform(-4, 4), "가슴단면": 2 * ch + r.uniform(-4, 4), "총장": H, "밑단단면": 1.0}
    for n, k in (("left_ftorso", 1), ("right_ftorso", -1), ("left_btorso", 1), ("right_btorso", -1)):
        y = H - r.uniform(0.15, 0.45) * (sh - 8); m = int(r.integers(6)); V = np.roll(np.array([[0, 0], [0, H - 5], [k * 8, H], [k * sh, y], [k * ch, y - ah], [k * ch, 0]], float), m, 0); E = [{"endpoints": [i, (i + 1) % 6][:: r.choice([-1, 1])]} for i in range(6)]; E[(3 + m) % 6]["label"] = "x_armhole"; pat["panels"][n] = {"vertices": V.tolist(), "edges": E, "m": m}
    pat["panels"]["left_sleeve_f"] = {"vertices": [[0, 0], [40, 0], [34, -22], [0, -12]], "edges": [{"endpoints": [1, 2], "label": "x_armhole"}]}; old = copy.deepcopy(pat)
    src_ = ast.get_source_segment(src, next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "to_chart")); was = src_; src_ = src_.replace("(V[tip] - neck) * side", "np.array([V[tip, 0] - neck[0], 0]) * side") if FAULT == "level" else src_.replace("(C[k] - cut[k]) / 2", "(C[k] - cut[k])") if FAULT == "twice" else src_; assert FAULT not in ("level", "twice") or src_ != was; exec(src_, ns); ns["to_chart"](pat, want); got = ns["as_cut"](pat)
    if any(abs(got[k] - want[k]) > 0.21 for k in ("어깨너비", "가슴단면")):
        bad.append(f"(7) seed {seed} case {case}: the chart says {want['어깨너비']:.1f} and {want['가슴단면']:.1f}, cut {got['어깨너비']:.1f} and {got['가슴단면']:.1f}")
    for n, pn in pat["panels"].items():
        A, B_ = np.array(old["panels"][n]["vertices"]), np.array(pn["vertices"]); m = pn.get("m", 0); d = B_ - A; tip, arm, nk = (3 + m) % 6, (4 + m) % 6, (2 + m) % 6; rest = [i for i in range(len(A)) if "torso" not in n or i not in (tip, arm)]; a, b = A[tip] - A[nk], B_[tip] - A[nk]
        if np.abs(d[rest]).max() > 0 or ("torso" in n and (abs(a[0] * b[1] - a[1] * b[0]) > 1e-6 * np.linalg.norm(a) ** 2 or d[arm, 1] != 0)):
            bad.append(f"(7) seed {seed} case {case} {n}: another corner moved by {np.abs(d[rest]).max():.2f}, the shoulder's tip left its line by {abs(a[0] * b[1] - a[1] * b[0]) / np.linalg.norm(a):.2f}, the under-arm corner rose {d[arm, 1]:.2f}" if "torso" in n else f"(7) {n} moved")
def worn_sleeve(r):
    """(8): one side of a garment with a sleeve cut to a width, and what is wrong with it"""
    sh, ah, L = r.uniform(19, 28), r.uniform(20, 28), r.uniform(40, 60)
    width, k = r.uniform(0.55, 0.85) * ah, r.choice([-1, 1])
    ring = lambda m: [{"endpoints": [i, (i + 1) % m]} for i in range(m)]
    edges = ring(6)
    edges[3]["label"] = "x_armhole"
    body = [[0, 0], [0, 55], [k * 8, 60], [k * sh, 56], [k * (sh + 1), 56 - ah], [k * (sh + 1), 0]]
    S = np.array([[0, 0], [k * L, 0], [k * L, -ah], [0, -10]], float)
    given = None if FAULT == "ratio" else width
    ns["cut_cap"](S, 1, 2, ah, given)
    chord = np.linalg.norm(S[2] - S[1])
    pat = {"panels": {"x_ftorso": {"vertices": body, "edges": edges}, "x_sleeve_f": {"vertices": S.tolist(), "edges": ring(4)}}}
    want = ns["true_armhole"](pat, given)
    pn = pat["panels"]["x_sleeve_f"]
    V = np.array(pn["vertices"])
    q = sample_edge(V, pn["edges"][1], 800)
    long_ = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    square = [corner(pn, 1), corner(pn, 2)]
    wrong = abs(chord - ah) > 1e-6 or abs(V[2, 1] + width) > 1e-6 or abs(np.ptp(q[:, 1]) - width) > 0.5
    wrong = wrong or abs(long_ - want) > 0.05 or max(abs(a - 90) for a in square) > 1.5 or np.abs(V[[0, 1, 3]] - S[[0, 1, 3]]).max() > 1e-9
    return f"{width:.1f} wide asked, {-V[2, 1]:.1f} cut, cap {long_:.2f} on {want:.2f}, corners {np.round(square)}" if wrong else None


for case in range(40):
    got = worn_sleeve(np.random.default_rng(19000 + 1000 * seed + case))
    if got:
        bad.append(f"(8) seed {seed} case {case}: {got}")
def photo_sleeve(r, short=False):
    """(9): a garment whose arm hole is made to fit a sleeve's width and cap, and what is wrong with it"""
    sh, ah, L = r.uniform(22, 28), r.uniform(21, 28), r.uniform(44, 56)
    angle, hole = np.radians(r.uniform(60, 80)), r.uniform(19, 25)
    width, cap = hole * np.sin(angle), hole * np.cos(angle)
    if short:
        L, width = r.uniform(19, 26), r.uniform(18.5, 22.5)
        cap = r.uniform(0.5, 0.85) * L
    ring = lambda m: [{"endpoints": [i, (i + 1) % m]} for i in range(m)]
    pat = {"panels": {}}
    for n, k, d in (("left_ftorso", 1, 0.0), ("left_btorso", 1, 1.0), ("right_ftorso", -1, 0.0), ("right_btorso", -1, 1.0)):
        edges = ring(6)
        edges[3]["label"] = "x_armhole"
        out_ = k * (sh + 1 - d)
        pat["panels"][n] = {"vertices": [[0, 0], [0, 55], [k * 8, 60], [k * sh, 56], [out_, 56 - ah], [out_, 0]], "edges": edges}
        S = [[0, 0], [k * L, 0], [k * (L - 6), -width], [0, -10]]
        pat["panels"][n.replace("torso", "sleeve")] = {"vertices": S, "edges": ring(4)}
    old = copy.deepcopy(pat)
    if FAULT != "stays":
        ns["raise_armhole"](pat, width, cap)
    if FAULT == "front":
        pat["panels"]["left_ftorso"]["vertices"][4][1] += 1.0
    d = {n: np.subtract(pn["vertices"], old["panels"][n]["vertices"]) for n, pn in pat["panels"].items()}
    ups = [v[4, 1] for n, v in d.items() if "torso" in n]
    other = max(np.abs(np.delete(v, 4, 0)).max() if "torso" in n else np.abs(v).max() for n, v in d.items())
    side = max(abs(v[4, 0]) for n, v in d.items() if "torso" in n)
    ns["true_armhole"](pat, width)
    got = [(-pn["vertices"][2][1], L - abs(pn["vertices"][2][0])) for n, pn in pat["panels"].items() if "sleeve" in n]
    off = max(max(abs(w - width), abs(c - cap)) for w, c in got)
    wrong = off > 0.05 or np.ptp(ups) > 1e-9 or other > 0 or side > 0
    return f"{width:.1f} wide and cap {cap:.1f} asked, {off:.2f} off; under-arms moved {np.round(ups, 2)}, others {other:.2g}" if wrong else None


for case in range(6):
    got = photo_sleeve(np.random.default_rng(23000 + 1000 * seed + case))
    if got:
        bad.append(f"(9) seed {seed} case {case}: {got}")
def wide_sleeve(r):
    """(10)"""
    L, ah, width, cap = r.uniform(44, 60), r.uniform(20, 28), r.uniform(14, 30), r.uniform(4, 10)
    C = {"소매폭": width, "소매산": cap}
    S = np.array([[0, 0], [L, 0], [L, -ah], [0, -10]], float)
    edge = ah if FAULT == "default" else ns["sleeve_edge"](C, ah)
    try:
        ns["cut_cap"](S, 1, 2, edge, width)
    except AssertionError as e:
        return str(e)
    off = max(abs(-S[2, 1] - width), abs(L - S[2, 0] - cap), abs(ns["sleeve_edge"]({}, ah) - ah))
    return f"{width:.1f} wide, cap {cap:.1f} asked: {off:.2f} off" if off > 1e-6 else None


for case in range(20):
    got = wide_sleeve(np.random.default_rng(29000 + 1000 * seed + case))
    if got:
        bad.append(f"(10) seed {seed} case {case}: {got}")
if FAULT == "past":       # the search for the cap's height goes past the cuff, as until 2026-12-23
    text = ast.get_source_segment(src, next(x for x in ast.parse(src).body if getattr(x, "name", "") == "true_armhole"))
    assert "min(want, abs(V[top, 0]) - 1)" in text
    exec(text.replace("min(want, abs(V[top, 0]) - 1)", "want"), ns)
if FAULT == "oneshare":
    ns["SHORT_SHARE"] = ns["CAP_SHARE"]
for case in range(8):
    try:
        got = photo_sleeve(np.random.default_rng(31000 + 1000 * seed + case), short=True)
    except AssertionError as e:
        got = str(e)
    if got:
        bad.append(f"(11) seed {seed} case {case}: {got}")
for long_, low, high in ((np.random.default_rng(seed).uniform(21, 30), 0.45, 0.6), (55.0, 0.2, 0.3)):
    S = np.array([[0, 0], [long_, 0], [long_, -25], [0, -10]], float)
    ns["cut_cap"](S, 1, 2, 25.0, None, ns["cap_share"]({"소매길이": long_}, 25.0))
    if not low < (long_ - S[2, 0]) / 25 < high:
        bad.append(f"(11) a sleeve {long_:.0f} long: cap {long_ - S[2, 0]:.1f} on an arm hole of 25")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
