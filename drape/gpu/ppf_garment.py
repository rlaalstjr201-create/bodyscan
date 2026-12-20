"""A garment from flat panels to worn, on the GPU host. Only the fabric's measured values and the pattern decide the
folds; nothing here flattens or makes one.
  1 sew     the coarse panels stand flat in front of and behind the body (their lengths there are the pattern's); the
            seams pull them together, without gravity
  2 weld    the two sides of a seam become one line of points. Left as two, the solver keeps them 1 mm apart and they
            slide past each other. Every triangle keeps its own pattern shape. Where the joined cloth then cuts through
            itself, the points there are evened out until it does not: only the starting position of the next step
  3 wear    gravity, the arms come down, the cloth comes to rest
            In 1 and 3 the cloth slides easily (friction SLIP) and the hands are drawn together until the arms are down
            and the sleeves have slid into place: that is how clothes are put on and pulled straight. (Opened before the
            arms moved, the hands caught the cuffs of the knit and dragged its back with 3.3 N, twice its weight.) They
            push the cuffs back to the wrists and open (open_hands).
            Both are over before 4, where the folds come to rest.
  4 settle  the fine mesh of the same pattern takes that shape over, point by point through the flat pattern; with the fabric's own friction the arms are lifted
            half way and let down once (sway), and it comes to rest by itself: the folds the coarse mesh is too coarse for. (Sewing the fine mesh directly took 6 times
            longer and left a stitch 3 cm open, caught in the crumpled cloth.)
python ppf_garment.py <job.npz> <fabric name> <out.npz> [seconds of rest in 3 and 4 = 3]
job.npz (drape/gpu/pack_job.py): V F UV sew pid sleeve(face) shrink(point), the same with c_, body (poses x points x 3), BF"""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]; import ppf_cloth as P
from garment_steps import Cloth, untangle, refine, small_hands, open_hands, sway, caught, rest_on, code_stamp, file_stamp, STEPS
from frontend import App
job, fabric, out = sys.argv[1:4]; rest_s = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
J = np.load(job); fab = json.load(open(next(p for p in (os.path.join(d, "fabrics.json") for d in sys.path[:2]) if os.path.exists(p)), encoding="utf-8"))[fabric]; par = P.params(fab); assert not P.SET_BY_HAND, f"{P.SET_BY_HAND} set by hand"; P.patched()
B, BF = J["body"].astype(float), J["BF"].astype(np.int32); FPS = 30; name = os.path.splitext(os.path.basename(out))[0]


SLIP = 0.05; last = {}


def solve(tag, V, F, uv, seconds, gravity, dt, body, sew=None, moves=(), friction=par["friction"]):
    app = App.create(f"{name}_{tag}_{int(time.time())}"); app.asset.add.tri("cloth", V, F.astype(np.int32)); app.asset.add.tri("body", body, BF); sc = app.scene.create(); c = sc.add("cloth")
    if sew is not None:
        app.asset.add.stitch("seam", (np.c_[sew[:, 0], sew[:, 1], sew[:, 1], sew[:, 1]].astype(np.int64), np.tile([1.0, 1.0, 0.0, 0.0], (len(sew), 1)))); c.stitch("seam")
    c.set_uv([u for u in uv.astype(np.float32)])
    for k, v in par.items():
        c.param.set(k, friction if k == "friction" else v)
    b = sc.add("body"); b.param.set("friction", friction); pin = b.pin()
    for X, t0, t1 in moves:
        pin.move_to(X, t0, t1)
    sc = sc.build(); se = app.session.create(sc); n = int(seconds * FPS); p = se.param.set("frames", n).set("fps", FPS).set("dt", dt).set("gravity", [0.0, 0.0, -P.G if gravity else 0.0])
    if not gravity:
        p.set("inactive-momentum")
    t = time.time(); fs = se.build(); fs.start(blocking=True); got = fs.get.vertex(); assert got is not None, tag + ": no result"; X, fr = np.asarray(got[0], float), got[1]
    ci = np.asarray(sc._map_by_name["cloth"]); old = fs.get.vertex(max(fr - FPS // 2, 0)); mv = np.linalg.norm(X[ci] - np.asarray(old[0], float)[ci], axis=1)
    print(f"{tag}: {len(V)} points, {time.time() - t:.0f} s, frame {fr} of {n}, moved in the last 0.5 s: max {mv.max() * 1000:.1f} mm, mean {mv.mean() * 1000:.2f}"
          f" (fastest at {X[ci][mv.argmax()].round(3)})", flush=True)
    if tag in ("sew", "wear"):
        # How the garment got there, five times a second: for finding out, not for the result. An open seam is found in the sewing's.
        film = [np.asarray(fs.get.vertex(i)[0], np.float32) for i in sorted({*range(0, fr + 1, 6), fr})]      # the last one too: it is what the checks judge
        where = sc._map_by_name
        still = np.asarray(body, np.float32)      # a body that does not move is not in the solver's list
        bodies = [x[np.asarray(where["body"])] if "body" in where else still for x in film]
        file = name + ("_film.npz" if tag == "wear" else "_sew_film.npz")
        np.savez_compressed(file, cloth=np.stack([x[ci] for x in film]), body=np.stack(bodies), fps=5)
    assert fr >= n - 1, tag + " stopped early"      # after the film: it is needed most then
    last[tag] = float(mv.mean()); return X[ci]


print("params", {k: round(v, 5) if isinstance(v, float) else v for k, v in par.items()}, flush=True)
c, f, S = Cloth(J, "c_"), Cloth(J, ""), small_hands(B, float(J["height"]))
X = solve("sew", c.V, c.F, c.uv, 0.8, False,4e-3, S[0], sew=c.sew, friction=SLIP); g = np.linalg.norm(X[c.sew[:, 0]] - X[c.sew[:, 1]], axis=1); print(f"seams open max {g.max() * 1000:.1f} mm, mean {g.mean() * 1000:.1f}"); assert g.max() < 0.008, "a seam is open"
stuck = caught(X, c.sew, S[0], BF); assert not len(stuck), f"a seam has closed on the body: {len(stuck)} of its points, up to {g[stuck].max() * 1000:.1f} mm open, round {X[c.sew[stuck, 0]].mean(0).round(2)}"
T0, MOVE, HANG, OPEN, n, mv = 0.3, 1.6, 1.2, 3.0, 24, []
for i in range(n):                                    # arms: through every pose given, slow at both ends
    a, b = [(len(B) - 1) * (0.5 - 0.5 * np.cos(np.pi * x / n)) for x in (i, i + 1)]; k = min(int(b - 1e-9), len(B) - 2); mv.append((S[k] + (b - k) * (S[k + 1] - S[k]), T0 + MOVE * i / n, T0 + MOVE * (i + 1) / n))
H = open_hands(B, float(J["height"]), 40)
for i, X_ in enumerate(H):                            # the hands open
    mv.append((X_, T0 + MOVE + HANG + OPEN * i / len(H), T0 + MOVE + HANG + OPEN * (i + 1) / len(H)))
W = solve("wear", untangle(c.weld(X), c.Fw, S[0], BF), c.Fw, c.uv, T0 + MOVE + HANG + OPEN+1.0, True,1e-2, S[0], moves=mv, friction=SLIP)
np.savez_compressed(name + "_coarse.npz", V=W[c.inv].astype(np.float32), body=B[-1].astype(np.float32), fabric=fabric)
A = sway(B, float(os.environ.get("SWAY", 0.5))); T1 = 2.4; up = [(A[i + 1], 0.2 + T1 * i / (len(A) - 1), 0.2 + T1 * (i + 1) / (len(A) - 1)) for i in range(len(A) - 1)]
Wf = solve("settle", untangle(f.weld(refine(W[c.inv], c, f)), f.Fw, B[-1], BF), f.Fw, f.uv, 0.2 + T1 + rest_s, True,1e-2, B[-1], moves=up)
Wf, _ = rest_on(lambda W: (solve("settle", W, f.Fw, f.uv, 2.0, True, 1e-2, B[-1]), last["settle"]), Wf, last["settle"])
np.savez_compressed(out, V=Wf[f.inv].astype(np.float32), body=B[-1].astype(np.float32), fabric=json.dumps(dict(fab, name=fabric), sort_keys=True), code=code_stamp(HERE), steps=code_stamp(HERE, STEPS), job=file_stamp(job), mesh=J["mesh"], worn_on=J["worn_on"], moving=last["settle"], coarse=W[c.inv].astype(np.float32), sewn=X.astype(np.float32)); print("done", out)
