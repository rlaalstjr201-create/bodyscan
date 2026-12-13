"""quality_gate.py run as the program gates.py runs (outside code review, 2026-12-13: its functions were tested, its pass or fail was not). On a made-up
shirt of random size, a tube of two panels round a body:
  (1) a sound one passes: exit 0, "pass": true, every check in the answer
  (2) spoiled in one way, for every check that can fail a garment, it fails: exit 1, "pass": false, and that check named
  (3) what only shows how the cloth folds (a spike at the hem) is counted and fails nothing
  (4) quality_gate.before, asked of the flat panels lying apart before any cloth is computed, gives the same size and notch as the gate does of the worn garment, and refuses a
      fabric that is not in the table
Run: PYTHONPATH=".pylib;drape;drape/gpu" python drape/test_gate_program.py [seed]     FAULT=<name of a check> makes the gate blind to it, FAULT=exit makes it always leave with 0"""
import sys, os, json, tempfile, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, trimesh
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "gpu")]; import quality_gate as q; from garment_steps import stamp
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []; GATE = os.path.join(HERE, "quality_gate.py"); TAB = json.load(open(os.path.join(HERE, "fabrics.json"), encoding="utf-8"))
src = open(GATE, encoding="utf-8").read(); was = src
if FAULT == "exit":
    src = src.replace("sys.exit(1 if fail else 0)", "sys.exit(0)")
elif FAULT:
    src = src.replace('LOOK = {', f'LOOK = {{"{FAULT}", ')
assert src != was or not FAULT


def shirt(r, how):
    """the files of one garment, spoiled as `how` says; the gate's arguments"""
    rb, off, H, sp = r.uniform(0.13, 0.17), r.uniform(0.010, 0.016), r.uniform(0.35, 0.5), 0.008; R = rb + off; W = np.pi * R; nx, ny = int(W / sp), int(H / sp); d = tempfile.mkdtemp(); z0 = -H / 2
    x, y = np.meshgrid(np.linspace(0, W, nx + 1), np.linspace(0, H, ny + 1)); i = np.arange(x.size).reshape(x.shape); a, b, c, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(); f = np.r_[np.c_[a, b, e], np.c_[a, e, c]]; n = x.size
    UV = np.tile(np.c_[x.ravel(), y.ravel()], (2, 1)); pid = np.repeat([0, 1], n); F = np.r_[f, f + n]; sew = np.r_[np.c_[i[:, -1], i[:, 0] + n], np.c_[i[:, 0], i[:, -1] + n]]; names = ["left_ftorso", "left_btorso"]; th0 = r.uniform(0, 6)
    if how == "notch":      # the hem cut down to a point at one side seam
        low = r.uniform(0.35, 0.6) * np.clip(0.05 - np.where(pid == 0, W - UV[:, 0], UV[:, 0]), 0, None); UV[:, 1] -= low * (1 - UV[:, 1] / H)
    th = th0 + UV[:, 0] / R + pid * np.pi; rad, z = np.full(len(UV), R), UV[:, 1].copy()
    if how == "turned_up":
        D = r.uniform(0.02, 0.08); k = z < D; rad[k] += np.minimum(D - z[k], 0.004); z[k] = 2 * D - z[k]
    if how == "stretch":
        z *= r.choice([0.85, 1.15])
    mid = int(np.argmin((UV[:, 0] - r.uniform(0.3, 0.7) * W) ** 2 + (UV[:, 1] - r.uniform(0.3, 0.7) * H) ** 2)); near = (pid == pid[mid]) & (np.linalg.norm(UV - UV[mid], axis=1) < 0.012)
    if how == "in_body":
        rad[near] = rb - r.uniform(0.003, 0.009)
    if how == "spike":
        rad[i[0, nx // 2]] += 0.015
    V = np.c_[rad * np.cos(th), rad * np.sin(th), z + z0]; T = np.c_[(UV[:, 0] / W * 0.96 + 0.02 + pid) / 2, np.clip(UV[:, 1] / H, 0, 1) * 0.96 + 0.02]
    if how == "off_body":       # it hangs beside the body, or over its head
        V = V + r.uniform(0.5, 3) * (lambda q: q / np.linalg.norm(q))(r.normal(size=3))
    if how == "seam_open":      # one panel stands off the other along the seams
        V[pid == 1] += r.uniform(0.003, 0.3) * np.array([np.cos(th0 + 1.5 * np.pi), np.sin(th0 + 1.5 * np.pi), 0])
    if how == "crossing":       # a pocket's edge runs through the cloth
        s = np.linspace(0, 0.02, 4); u, v = np.meshgrid(s, s); j = np.arange(16).reshape(4, 4); a, b, c, e = j[:-1, :-1].ravel(), j[:-1, 1:].ravel(), j[1:, :-1].ravel(), j[1:, 1:].ravel(); er, et = np.array([np.cos(1), np.sin(1), 0]), np.array([-np.sin(1), np.cos(1), 0])
        F = np.r_[F, np.r_[np.c_[a, b, e], np.c_[a, e, c]] + len(V)]; V = np.r_[V, (R - 0.007 + u.ravel())[:, None] * er + v.ravel()[:, None] * et + [0, 0, 0.0013]]; UV = np.r_[UV, np.c_[u.ravel(), v.ravel()]]; pid = np.r_[pid, np.full(16, 2)]; names = names + ["pocket"]; T = np.r_[T, np.c_[u.ravel(), v.ravel()] + 0.3]
    if how == "tex_stretch":    # the photo drawn out lengthwise on a tenth of the cloth
        t = UV[:, 1] / H; T[:, 1] = 0.02 + 0.96 * np.where(t < 0.1, t * 0.3, 0.03 + (t - 0.1) * 0.97 / 0.9)
    if how == "one_point":      # no picture laid on: a panel, or all of it, on one point of the photo
        T[pid == 1 if r.random() < 0.5 else pid >= 0] = T[int(r.integers(len(T)))]
    if how == "pulled":         # the photo pulled evenly one way, on a panel or on all of it
        k, c = pid == 1 if r.random() < 0.5 else pid >= 0, int(r.integers(2)); T[k, c] = T[k, c].mean() + (T[k, c] - T[k, c].mean()) / r.uniform(2.0, 4)
    if how == "shrunk":         # a panel on a few px of the photo
        k = pid == 1; T[k] = T[k].mean(0) + (T[k] - T[k].mean(0)) * 10 ** r.uniform(-4, -1.3)
    im = np.clip(np.array(r.uniform(60, 180, 3)) + r.normal(0, 4, (int(1000 * H / W), 2000, 1)), 0, 255); ih, iw = im.shape[:2]; dark = r.uniform(0.55, 0.7)
    if how == "tex_shade":      # a dark band across the cloth, a fifth of its length
        im[int(0.4 * ih):int(0.6 * ih)] *= dark
    if how == "tex_stain":      # one blot, some 2 % of the cloth
        im[int(0.4 * ih):int(0.58 * ih), int(0.15 * iw):int(0.37 * iw)] *= dark
    Image.fromarray(im.astype(np.uint8)).save(d + "/tex.png"); np.savez(d + "/tex_uv.npz", uv=T) if how != "picture" else None
    body = trimesh.creation.cylinder(rb, 1.2, sections=200); B = np.array(body.vertices); np.savez(d + "/body.npz", V=B, F=body.faces); fab = dict(TAB[(nm := sorted(k for k in TAB if not k.startswith("_"))[int(r.integers(len([k for k in TAB if not k.startswith("_")])))])], name=nm)
    if how == "fabric":
        k = next(k for k, v in fab.items() if isinstance(v, float) and v); fab[k] *= 1.01
    json.dump({"fabric": fab, "body_stamp": stamp(B * 1.001 if how == "body" else B)}, open(d + "/fabric_used.json", "w")); np.savez(d + "/draped.npz", V=V, F=F); np.savez(d + "/box_mesh.npz", UV=UV, pid=pid, sew=sew, names=names)
    chart = {"총장": 100 * H, "밑단단면": 200 * W}; k = [*chart][int(r.integers(2))]; chart[k] += r.choice([-1, 1]) * r.uniform(3 if how == "size" else 0, 30 if how == "size" else 0.3); json.dump({"sizes": {"M": chart}}, open(d + "/chart.json", "w"))      # cut to another size than the chart's; the panels are a garment's left half (the names say so): its hem is twice as wide
    return d


def gate(how):
    d = shirt(np.random.default_rng([seed, len(how), *how.encode()]), how); cmd = [sys.executable, "-W", "ignore", *(["-c", "import sys; s = sys.stdin.read(); exec(compile(s, 'gate', 'exec'), {'__name__': '__main__', '__file__': %r})" % GATE] if FAULT else [GATE])]
    p = subprocess.run(cmd + ["no_such_product", d + "/draped.npz", d + "/body.npz", d + "/tex_uv.npz", "--json", d + "/o.json", "--chart", d + "/chart.json"], input=src if FAULT else None, capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    G = dict(np.load(d + "/box_mesh.npz")); G["F"] = np.load(d + "/draped.npz")["F"]; G["V"] = np.c_[G["UV"][:, 0], G["pid"] * 0.4 - 0.2, G["UV"][:, 1]]; known = [k for k in TAB if not k.startswith("_")]
    b = {k: q.before(G, json.load(open(d + "/chart.json")), k, TAB) for k in (known[0], "COTTON-GUESS")}; return how, p, json.load(open(d + "/o.json", encoding="utf-8")) if os.path.exists(d + "/o.json") else {}, b


FAULTS = [k for k in [*q.LIMITS, *q.AT_LEAST] if k not in q.LOOK]; AS = {"one_point": "tex_stretch", "shrunk": "tex_stretch", "pulled": "tex_stretch"}      # spoiled another way, the same check names it
known0 = next(k for k in TAB if not k.startswith("_"))
with ThreadPoolExecutor(3) as ex:
    for how, p, o, b in ex.map(gate, ["sound", "spike"] + FAULTS + list(AS)):
        line = next((x for x in p.stdout.splitlines() if x.startswith("GATE")), "no answer: " + p.stderr[-300:]); named = line[11:].split(", ") if line.startswith("GATE FAIL") else []; want = how in FAULTS or how in AS
        if (p.returncode != 0) != want or o.get("pass") is not (not want) or want and AS.get(how, how) not in named:
            bad.append(f"seed {seed} {how}: exit {p.returncode}, pass {o.get('pass')}, {line}" + ("" if want else " " + "; ".join(f"{k} {v['value']} {v['where']}" for k, v in o.get("checks", {}).items() if k in named)))
        for k in ("size", "notch"):
            if (b[known0][k][0], b[known0][k][0] > q.LIMITS[k]) != ((v := o.get("checks", {}).get(k, {}).get("value")), v is not None and v > q.LIMITS[k]):
                bad.append(f"(4) seed {seed} {how}: {k} {b[known0][k]} before, {v} after")
        if b[known0]["fabric"][0] or not b["COTTON-GUESS"]["fabric"][0]:
            bad.append(f"(4) seed {seed} {how}: fabric {b[known0]['fabric']}, made up {b['COTTON-GUESS']['fabric']}")
        if set(o.get("checks", {})) != set(q.LIMITS) | set(q.AT_LEAST) | {"fabric", "body"} or how == "spike" and not o["checks"]["spike"]["value"]:
            bad.append(f"seed {seed} {how}: checks missing {sorted((set(q.LIMITS) | set(q.AT_LEAST) | {'fabric', 'body'}) ^ set(o.get('checks', {})))}, spike {o.get('checks', {}).get('spike')}")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:14])); sys.exit(1 if bad else 0)
