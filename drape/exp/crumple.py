"""Experiment: a worn tee remembers having been crumpled. On the GPU host, from the solver's folder:
  python crumple.py <job.npz> <worn.npz> <fabric> <out folder> <radius:memory> [<radius:memory> ...]
  1 crumple  the worn tee without the body is pressed into a ball by a closing hollow sphere
  2 wear     back on the body from the worn shape; every fold line's unbent angle is `memory` times its angle in the
             ball when the ball had `radius` (m); the arms are lifted half way and let down (sway), then rest
Needs the solver built by build_memory.py (reads the memory from /content/bend_memory.txt)."""
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import ppf_cloth as P
from frontend import App
from garment_steps import Cloth, sway, untangle

job, worn, fabric, out = sys.argv[1:5]
runs = [tuple(map(float, a.split(":"))) for a in sys.argv[5:]]
J, R = np.load(job), np.load(worn)
par = P.params(json.load(open(os.path.join(HERE, "fabrics.json"), encoding="utf-8"))[fabric])
B, BF, FPS = J["body"].astype(float), J["BF"].astype(np.int32), 30
f = Cloth(J, "")
W0 = f.weld(R["V"].astype(float))
R0, R1, CLOSE = 0.62, 0.13, 2.4


def frames(fs, sc, last):
    """every third frame of the cloth that was written"""
    ci, got = np.asarray(sc._map_by_name["cloth"]), {}
    for i in sorted({*range(0, last + 1, 3), last}):
        x = fs.get.vertex(i)
        if x is not None:
            got[i] = np.asarray(x[0], np.float32)[ci]
    return got


def solve(tag, V, seconds, gravity, limit, body=None, moves=(), ball=None, ref=None):
    app = App.create(f"{tag}_{int(time.time())}")
    app.asset.add.tri("cloth", V, f.Fw.astype(np.int32))
    sc = app.scene.create()
    c = sc.add("cloth")
    c.set_uv(list(f.uv.astype(np.float32)))
    for k, v in par.items():
        c.param.set(k, v)
    if ref is not None:
        c.set_bend_rest_vert(ref)
    if body is not None:
        app.asset.add.tri("body", body, BF)
        b = sc.add("body")
        b.param.set("friction", par["friction"])
        pin = b.pin()
        for X, t0, t1 in moves:
            pin.move_to(X, t0, t1)
    if ball is not None:
        s = sc.add.invisible.sphere(list(ball), R0).invert()
        s.transform_to(list(ball), R1, CLOSE)
    sc = sc.build()
    se = app.session.create(sc)
    n = int(seconds * FPS)
    p = se.param.set("frames", n).set("fps", FPS).set("dt", 1e-2).set("gravity", [0.0, 0.0, -P.G if gravity else 0.0])
    if not gravity:
        p.set("inactive-momentum")
    fs, t = se.build(), time.time()

    def stop(*_):
        subprocess.run("pkill -f release/ppf-contact-solver", shell=True)
        raise TimeoutError

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(limit))
    try:
        fs.start(blocking=True)
    except BaseException as e:      # what was computed before is still used
        print(f"{tag}: stopped: {type(e).__name__} {str(e)[:200]}", flush=True)
    signal.alarm(0)
    got = fs.get.vertex()
    assert got is not None, tag + ": no result"
    print(f"{tag}: {time.time() - t:.0f} s, frame {got[1]} of {n}", flush=True)
    return frames(fs, sc, got[1])


ball = solve("crumple", W0, CLOSE + 0.3, False, 1200, ball=0.5 * (W0.min(0) + W0.max(0)))
np.savez_compressed(f"{out}/crumple.npz", frame=list(ball), V=np.stack(list(ball.values())), F=f.Fw, inv=f.inv)
A = sway(B, 0.5)
T1 = 2.4
up = [(A[i + 1], 0.2 + T1 * i / (len(A) - 1), 0.2 + T1 * (i + 1) / (len(A) - 1)) for i in range(len(A) - 1)]
start = untangle(W0, f.Fw, B[-1], BF)
for r, m in runs:
    at = min(ball, key=lambda i: abs(R0 + (R1 - R0) * min(i / FPS / CLOSE, 1) - r))
    open("bend_memory.txt", "w").write(str(m))      # the solver reads it through a link: Python here may write only in its own folder
    X = solve(f"wear_{r}_{m}", start, 0.2 + T1 + 3.0, True, 900, body=B[-1], moves=up, ref=ball[at].astype(float))
    X = X[max(X)]
    np.savez_compressed(f"{out}/m_{r}_{m}.npz", V=X[f.inv], ball_frame=at, radius=r, memory=m)
