"""Last step of a garment on the GPU host: it has been folded and worn before. Cloth that has never been creased hangs like
a curtain: the worn photos of three tees show folds of 1 cm all over that no fabric value gave (2026-12-22).
  5 crumple  the worn garment, without the body, is pressed into a ball of 13 cm by a closing hollow sphere
  6 wear     back on the body from the shape it was worn in; every fold line's unbent angle is now MEMORY times its angle in
             the ball. The arms are lifted half way and let down (sway), and it comes to rest by itself
In both the edges at the openings (hem, cuffs, neck) are what they are sewn as, two layers held together by the stitches: twice the
weight and pull, and like any plate twice as thick 8 times the bending. As one layer the cuff bent into a step at its seam (2026-12-22)
How much of its folds a garment remembers is how it was kept, not what it is made of: the green tee's worn photo shows it creased
(0.35 gave 55-95 % of its folds), the SPAO tee's freshly pressed (0.3 gave 89-236 %, none 30-76 %). So the job says it (`memory`, from
the worn photo); MEMORY is for a garment without one. Where the folds come to lie is the cloth's doing.
python ppf_crumple.py <job.npz> <fabric name> <worn.npz of ppf_garment.py, written over: V, moving; before = V as it was>"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
MEMORY, OPEN, BALL, CLOSE = 0.15, 0.62, 0.13, 2.4      # the sphere's radius at first and at last (m), seconds between
READ = "/content/bend_memory.txt"      # where the solver looks for the share (build_solver.py), 1 when it is not there; host.sh links it to the file written here
HEM = 0.022      # how deep the second layer is: the stitches are 2.0 and 2.2 cm from the edge in the flat photos of two tees. A sweater's ribs are not turned over: its job says 0 (pack_job.py)
FPS, UP = 30, 2.4


def lifts(A):
    """(pose, from, to) for the solver's pin: the arms up and down again, over UP seconds"""
    n = len(A) - 1
    return [(A[i + 1], 0.2 + UP * i / n, 0.2 + UP * (i + 1) / n) for i in range(n)]


def doubled(f, deep):
    """1 at the welded points less than `deep` from an opening, on the flat pattern; else 0"""
    e = np.r_[f.F[:, [0, 1]], f.F[:, [1, 2]], f.F[:, [2, 0]]]
    _, k, n = np.unique(np.sort(f.inv[e], 1), axis=0, return_inverse=True, return_counts=True)
    e = e[n[k.ravel()] == 1]      # the edges of one triangle only: no other cloth is sewn on there
    t = np.linspace(0, 1, 5)[:, None, None]
    line, of = ((1 - t) * f.UV[e[:, 0]] + t * f.UV[e[:, 1]]).reshape(-1, 2), np.tile(f.pid[e[:, 0]], len(t))
    out = np.zeros(f.inv.max() + 1)
    for p in np.unique(of):
        at = np.nonzero(f.pid == p)[0]
        np.maximum.at(out, f.inv[at], (cKDTree(line[of == p]).query(f.UV[at])[0] < deep).astype(float))
    return out


class Host:
    """the solver, with this garment's cloth"""

    def __init__(self, f, par, BF, name, two, memory):
        self.f, self.par, self.BF, self.name, self.two, self.memory = f, par, BF, name, two, memory

    def solve(self, tag, V, seconds, body=None, moves=(), ref=None, at=None):
        """points at the end (or at the frame `at`), and how far they moved in the last half second (m, mean)"""
        import ppf_cloth as P
        from frontend import App
        app = App.create(f"{self.name}_{tag}_{int(time.time())}")
        app.asset.add.tri("cloth", V, self.f.Fw.astype(np.int32))
        sc = app.scene.create()
        c = sc.add("cloth")
        c.set_uv(list(self.f.uv.astype(np.float32)))
        for k, v in self.par.items():
            c.param.set(k, v)
        P.two_layers(c, self.par, self.two)
        if ref is not None:
            c.set_bend_rest_vert(ref)
            with open(READ) as h:      # by hand without the link, or written over by another run: the folds would be kept whole, the result would say otherwise
                share = float(h.read())
            assert share == self.memory, f"{READ} says {share}, not {self.memory}: start through host.sh, one garment at a time"
        if body is None:
            mid = list(0.5 * (V.min(0) + V.max(0)))
            sc.add.invisible.sphere(mid, OPEN).invert().transform_to(mid, BALL, CLOSE)
        else:
            app.asset.add.tri("body", body, self.BF)
            b = sc.add("body")
            b.param.set("friction", self.par["friction"])
            pin = b.pin()
            for X, t0, t1 in moves:
                pin.move_to(X, t0, t1)
        sc = sc.build()
        se = app.session.create(sc)
        n = int(seconds * FPS)
        p = se.param.set("frames", n).set("fps", FPS).set("dt", 1e-2).set("gravity", [0.0, 0.0, 0.0 if body is None else -P.G])
        if body is None:
            p.set("inactive-momentum")
        fs, t = se.build(), time.time()
        fs.start(blocking=True)
        X, last = fs.get.vertex()
        assert last >= n - 1, tag + " stopped early"
        ci = np.asarray(sc._map_by_name["cloth"])
        X, old = (np.asarray(x, float)[ci] for x in (X, fs.get.vertex(last - FPS // 2)[0]))
        moved = float(np.linalg.norm(X - old, axis=1).mean())
        print(f"{tag}: {time.time() - t:.0f} s, frame {last} of {n}, moved in the last 0.5 s: mean {moved * 1000:.2f} mm", flush=True)
        return (X if at is None else np.asarray(fs.get.vertex(at)[0], float)[ci]), moved


def main(job, fabric, worn):
    import ppf_cloth as P
    from garment_steps import Cloth, rest_on, sway, untangle
    P.patched()
    with np.load(job) as J, np.load(worn) as R:
        J, R = dict(J), dict(R)
    with open(next(p for d in sys.path[:2] if os.path.exists(p := os.path.join(d, "fabrics.json"))), encoding="utf-8") as h:
        par = P.params(json.load(h)[fabric])
    for k, a, b in (("fabric", json.loads(str(R["fabric"])).get("name"), fabric), ("mesh", str(R["mesh"]), str(J["mesh"])), ("body", str(R["worn_on"]), str(J["worn_on"]))):
        assert a == b, f"{worn} was worn with another {k} ({a}) than this job's ({b})"
    if "crumple" in R:      # creased before: from the cloth as it was then, not creased twice (code review, 2026-12-23)
        R["V"] = R["before"]
    f, B, BF = Cloth(J, ""), J["body"].astype(float), J["BF"].astype(np.int32)
    memory, deep = float(J.get("memory", MEMORY)), float(J.get("hem", HEM))
    host, W = Host(f, par, BF, os.path.splitext(os.path.basename(worn))[0], doubled(f, deep), memory), f.weld(R["V"].astype(float))
    ball, _ = host.solve("crumple", W, CLOSE + 0.3, at=round(CLOSE * FPS))
    with open("bend_memory.txt", "w") as h:      # the solver reads it through host.sh's link
        h.write(str(memory))
    start = untangle(W, f.Fw, B[-1], BF)
    X, moved = host.solve("wear again", start, 0.2 + UP + 3.0, body=B[-1], moves=lifts(sway(B, 0.5)), ref=ball)
    X, moved = rest_on(lambda x: host.solve("wear on", x, 2.0, body=B[-1], ref=ball), X, moved)
    R.update(V=X[f.inv].astype(np.float32), before=R["V"], moving=moved, crumple=json.dumps({"memory": memory, "ball": BALL, "hem": deep}))
    np.savez_compressed(worn, **R)
    print("done crumple", worn)


if __name__ == "__main__":
    main(*sys.argv[1:4])
