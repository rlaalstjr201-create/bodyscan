"""Why does a strip with remembered folds blow up in ppf_tests.py? The strip alone, one condition changed at a time, its shape kept
at every frame: fold_probe.npz <case>_<frame>. Run beside host.sh on the GPU host (fold_probe.sh)"""
import sys
import time

import numpy as np

import ppf_cloth as P
from frontend import App

# Every case stands on a strip roughened by 0.1 mm: at a fold of exactly 0 deg the solver gives the force but no stiffness
# (shell_bend.kernel.cpp returns before the Hessian), and the perfectly flat strip was thrown metres in one step
CASES = dict(g05=dict(c=0.05), g07=dict(c=0.07), g10=dict(c=0.1), full05=dict(c=0.05, memory=1.0), back05=dict(c=0.05, turn=-2.0),
             short05=dict(c=0.05, turn=0.8), stiff=dict(c=0.15, gravity=P.G), garment=dict(c=0.0265, rho=0.2, gravity=0.0))
out = {}
for name, o in CASES.items():
    open("bend_memory.txt", "w").write(str(o.get("memory", 0.35)))
    L, h, rho, turn = 0.1, 0.005, o.get("rho", 0.02), o.get("turn", 2.0)
    c, hold, r = o.get("c", 0.15), 4 * h, L / turn
    g, F = P.strip(L + hold, 0.03, h)
    s = np.maximum(g[:, 0] - hold, 0)
    B = rho * P.G * c ** 3
    par = P.params(dict(Ew=150, Ef=150, Eb=110, rho=rho, Bw=B, Bf=B), o.get("friction", 0.0))
    V, ref = np.c_[g[:, 0], 0 * s, g[:, 1]], np.c_[np.minimum(g[:, 0], hold) + r * np.sin(s / r), r * (1 - np.cos(s / r)), g[:, 1]]
    if o.get("arc"):      # nothing remembered: a flat pattern, let go from an arc
        V = ref
    if o.get("lying"):
        V, ref = V[:, [0, 2, 1]], ref[:, [0, 2, 1]]
    V = V + np.random.default_rng(0).normal(0, 1e-4, V.shape) * (g[:, :1] > hold + 1e-9)
    app = App.create(f"probe_{name}_{int(time.time())}")
    app.asset.add.tri("s", V, F)
    sc = app.scene.create()
    ob = sc.add("s")
    ob.set_uv(list(g.astype(np.float32)[F]))
    for a, b in par.items():
        ob.param.set(a, b)
    if o.get("ref", True):
        ob.set_bend_rest_vert(ref)
    ob.pin([int(i) for i in np.nonzero(g[:, 0] < hold + 1e-9)[0]])
    sc = sc.build()
    se = app.session.create(sc)
    se.param.set("frames", 800).set("dt", 0.01).set("fps", 100).set("gravity", [0.0, 0.0, -o.get("gravity", 0.0)])
    fs = se.build()
    try:
        fs.start(blocking=True)
        how = "ok"
    except Exception as e:
        how = str(e)[:80]
    idx, last = np.asarray(sc._map_by_name["s"]), -1
    for k in list(range(0, 801, 10)):
        try:
            out[f"{name}_{k}"] = np.asarray(fs.get.vertex(k)[0], np.float32)[idx]
            last = max(last, k)
        except Exception:
            pass
    got = fs.get.vertex()
    if got is not None:
        X, last = np.asarray(got[0], float)[idx], got[1]
        out[f"{name}_last"] = X.astype(np.float32)
        end = X[g[:, 0] > g[:, 0].max() - 1e-9] - X[(g[:, 0] > g[:, 0].max() - 1.5 * h) & (g[:, 0] < g[:, 0].max() - 1e-9)]
        d = end.mean(0)
        print(f"{name}: {how}; frame {last}; the end turned {np.degrees(np.arctan2(d[1], d[0])):.1f} deg, it should {np.degrees(turn) * o.get('memory', 0.35):.1f}; spread {np.ptp(X, 0).round(3)}", flush=True)
    else:
        print(f"{name}: {how}; no frame", flush=True)
np.savez_compressed(sys.argv[1], g=g, F=F, **out)
