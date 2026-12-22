"""ppf_crumple.py without a GPU: python drape/gpu/test_ppf_crumple.py [seed]     made-up cloth, a made-up solver
(1) first a crumple without a body, taken at the moment the ball is smallest; only then is the share written for the solver
    to read, then the cloth goes back on the last pose, from the shape it was worn in, its folds taken from the ball;
(2) the arms go up and down once, without a gap or a jump back in time, and end where they began, before the rest begins;
(3) what still moves is rested on, with the same folds, no more than twice;
(4) the result is the last cloth, seams still on one point; what it was made from is kept, as is the cloth before.
(5) the edges of the openings, HEM deep on the pattern and no seam's, weigh twice and bend 8 times (per weight 4) as hard; the rest
    of the cloth is the fabric as measured, on the body and in the ball.
(7) what reaches the solver is this cloth, pattern and fabric, the ball's folds, the body and its moves; weight on the body and none
    in the ball; the points taken back are the cloth's. It does not start when the solver would read another share of the folds.
(6) the solver in results/ was built with the very changes build_solver.py names (without them it forgets pattern or folds).
Each of FAULTS planted in the file's own text must be caught."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tarfile
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import build_solver
import garment_steps
import ppf_cloth
import ppf_crumple

FAULTS = (("at=round(CLOSE * FPS))", "at=round((CLOSE + 0.3) * FPS))"), ("body=B[-1], moves=lifts(sway(B, 0.5)), ref=ball", "body=B[-1], moves=lifts(sway(B, 0.5))"),
          ("2.0, body=B[-1], ref=ball", "2.0, body=B[-1]"), ("start = untangle(W,", "start = untangle(ball,"), ("h.write(str(memory))", "h.write('1')"), ("J.get(\"memory\", MEMORY)", "MEMORY"),
          ("before=R[\"V\"]", "before=X[f.inv]"), ("V=X[f.inv]", "V=W[f.inv]"), ("0.2 + UP * i / n", "0.2 + UP * i / n * 0.9"),
          ("body=B[-1], moves", "body=B[0], moves"), ("0.2 + UP + 3.0", "UP"), ("crumple=json", "crumbs=json"), ("n[k.ravel()] == 1]", "n[k.ravel()] > 0]"), ("< deep)", "< 2 * deep)"), ("of == p]", "of >= 0]"), ("P.two_layers(c, self.par, self.two)", "pass"),
          ("c.set_bend_rest_vert(ref)", "pass"), ("c.set_bend_rest_vert(ref)", "c.set_bend_rest_vert(V)"), ("0.0 if body is None else -P.G", "0.0"), ("0.0 if body is None else -P.G", "-P.G"),
          ("pin.move_to(X, t0, t1)", "pass"), ("X if at is None else np.asarray(fs.get.vertex(at)[0], float)[ci]", "X"), ("float)[ci] for x in", "float)[:len(V)] for x in"),
          ("c.set_uv(list(self.f.uv.astype(np.float32)))", "pass"), ("invert().transform_to", "transform_to"), ("untangle(W, f.Fw, B[-1], BF)", "untangle(W, f.Fw, B[0], BF)"),
          ("assert share == self.memory", "assert True"), ("doubled(f, deep), memory)", "doubled(f, deep), 1.0)"), ("assert a == b", "assert True"), ("R[\"V\"] = R[\"before\"]", "pass"),
          ("\"fps\", FPS", "\"fps\", 2 * FPS"), ("\"dt\", 1e-2", "\"dt\", 5e-2"), ("p.set(\"inactive-momentum\")", "pass"), ("assert last >= n - 1", "assert last"), ("body, self.BF)", "body, self.BF[:, ::-1])"), ("/content/bend_memory.txt\"", "/content/bend.txt\""), ("float(J.get(\"hem\", HEM))", "HEM"), ("\"hem\": deep", "\"hem\": HEM"))


with open(os.path.join(os.path.dirname(HERE), "fabrics.json"), encoding="utf-8") as h:
    FAB = next(k for k in json.load(h) if k[0] != "_")


def job(r, d):
    """two squares sewn along one side, a body of three poses"""
    n = 6
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), 2).reshape(-1, 2) * 0.02
    q = np.arange(n * n).reshape(n, n)
    F = np.array([t for a in range(n - 1) for b in range(n - 1) for t in ((q[a, b], q[a + 1, b], q[a + 1, b + 1]), (q[a, b], q[a + 1, b + 1], q[a, b + 1]))])
    V = np.r_[np.c_[g[:, 0], 0 * g[:, 0], g[:, 1] + 1], np.c_[0.2 - g[:, 0], 0 * g[:, 0], g[:, 1] + 1]]
    sew = np.c_[q[-1], q[-1] + n * n]
    B = r.normal(size=(1, 30, 3)) * 0.05 - [0, 3, 0] + np.linspace(0, 1, 3)[:, None, None] * [0, 0, 0.2]
    J = dict(V=V, F=np.r_[F, F + n * n], UV=np.r_[g, g + [0.05, 0]], sew=sew, pid=np.repeat([0, 1], n * n), sleeve=np.zeros(2 * len(F), bool),
             shrink=np.ones(len(V)), body=B, BF=np.array([[0, 1, 2]]), back=np.arange(len(V)) >= n * n, height=1.8, mesh="m", worn_on="w")
    np.savez(f"{d}/j.npz", **J)
    f = garment_steps.Cloth(J, "")
    W = f.weld(V + r.normal(size=V.shape) * 1e-4)
    np.savez(f"{d}/j_worn.npz", V=W[f.inv].astype(np.float32), body=B[-1], fabric=json.dumps({"name": FAB}), code="c", steps="s", job="j", mesh="m", worn_on="w", moving=1.0)
    return f, W, B


def tried(pc, seed):
    """what is wrong, or None"""
    r = np.random.default_rng(seed)
    calls, made, freed, back = [], [], [], os.getcwd()
    slow = [float(x) for x in r.choice([1e-3, 1e-5], 3)]      # how much each rest still moves

    class Host:
        def __init__(self, *a):
            made.append(a[4])
            self.memory = a[5]

        def solve(self, tag, V, seconds, body=None, moves=(), ref=None, at=None):
            share = open("bend_memory.txt").read() if os.path.exists("bend_memory.txt") else "none"
            out = V + r.normal(size=V.shape) * (0.05 if body is None else 1e-4)
            calls.append(dict(V=V, seconds=seconds, body=body, moves=moves, ref=ref, at=at, share=share, told=self.memory, out=out))
            return out, 0.0 if body is None else slow[len(calls) - 2]

    fake = types.ModuleType("ppf_cloth")
    fake.patched, fake.params = lambda: None, lambda fab: {"friction": 0.3}
    sys.modules["ppf_cloth"] = fake
    real, pc.Host = pc.Host, Host
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        f, W, B = job(r, d)
        share = pc.MEMORY
        if seed % 2:      # a garment whose photo says how creased it is
            share = round(float(r.uniform(0.05, 0.5)), 2)
            with np.load(f"{d}/j.npz") as J:
                np.savez(f"{d}/j2.npz", **J, memory=share, hem=0.0)
            os.replace(f"{d}/j2.npz", f"{d}/j.npz")
        real_free = garment_steps.untangle
        garment_steps.untangle = lambda V, F, body, BF: (freed.append(body), real_free(V, F, body, BF))[1]
        os.chdir(d)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                for other in ({"fabric": json.dumps({"name": "another"})}, {"mesh": "n"}, {"worn_on": "x"}):      # not this job's garment
                    with np.load("j_worn.npz") as R:
                        np.savez("k_worn.npz", **{**R, **other})
                    try:
                        pc.main("j.npz", FAB, "k_worn.npz")
                        return f"a garment with another {next(iter(other))} was creased"
                    except AssertionError:
                        pass
                    calls.clear(), made.clear(), freed.clear()
                if seed % 3 == 0:      # creased once already
                    with np.load("j_worn.npz") as R:
                        np.savez("j_worn.npz", **{**R, "V": R["V"] + 1, "before": R["V"], "crumple": "{}"})
                pc.main("j.npz", FAB, "j_worn.npz")
            with np.load("j_worn.npz") as R:
                R = dict(R)
        finally:
            os.chdir(back)
            pc.Host, garment_steps.untangle = real, real_free
    deep = 0.0 if seed % 2 else pc.HEM
    if json.loads(str(R.get("crumple", "{}"))).get("hem") != deep or made[0].any() == (seed % 2 == 1):
        return "how deep the hem is"
    if len(freed) != 1 or not np.array_equal(freed[0], B[-1]):
        return "untangled from another pose than the last"
    ball, wear, more = calls[0], calls[1], calls[2:]
    if ball["body"] is not None or ball["share"] != "none" or abs(ball["at"] / pc.FPS - pc.CLOSE) > 0.02 or ball["seconds"] <= pc.CLOSE:
        return "the crumple"
    if any(c["share"] != str(share) or c["told"] != share or c["ref"] is not ball["out"] or not np.array_equal(c["body"], B[-1]) for c in (wear, *more)):
        return "worn again without its folds, their share or the last pose"
    if abs(wear["V"] - W).max() > 1e-3:
        return "not from the shape it was worn in"
    P, a, b = zip(*wear["moves"])
    if abs(P[-1] - B[-1]).max() > 1e-9 or not 0.4 < abs(np.array(P) - B[-1]).max() / 0.2 < 0.6:
        return "the arms do not go half way up and back"
    if a[0] < 0 or np.abs(np.array(a[1:]) - b[:-1]).max() > 1e-9 or (np.array(b) <= a).any() or wear["seconds"] - b[-1] < 2.9:
        return "the arms' times"
    want = 0 if slow[0] < 5e-4 else 1 if slow[1] < 5e-4 else 2
    if len(more) != want or (more and more[0]["V"] is not wear["out"]):
        return f"rested on {len(more)} times, not {want}"
    if abs(R["V"] - calls[-1]["out"][f.inv]).max() > 1e-6 or abs(R["before"] - W[f.inv]).max() > 1e-6 or json.loads(str(R.get("crumple", "{}"))).get("memory") != share:
        return "the result"
    if [str(R[k]) for k in ("code", "steps", "job", "mesh", "worn_on")] != list("csjmw") or float(R["moving"]) != slow[want]:
        return "what it was made from"


build_text = pathlib.Path(build_solver.__file__).read_text(encoding="utf-8")


class Solver:
    """keeps what it is given, and answers with frames of its own: the cloth's points lie after the body's in the scene"""

    def __init__(self, r, short=False):
        self.short = short
        self.r, self.tri, self.par, self.edge, self.set, self.moves, self.ball, self.how = r, {}, {}, {}, {}, [], [], []
        self.asset = types.SimpleNamespace(add=types.SimpleNamespace(tri=lambda k, V, F: self.tri.update({k: (np.array(V), np.array(F))})))
        self.scene = types.SimpleNamespace(create=lambda: self)
        self.session = types.SimpleNamespace(create=lambda sc: self)
        self.param = types.SimpleNamespace(set=self.said)
        self.get = types.SimpleNamespace(vertex=self.vertex)
        self.add = type("Add", (), {"__call__": lambda _, k: self.thing(k), "invisible": types.SimpleNamespace(sphere=self.sphere)})()

    def said(self, k, *v):
        self.set[k] = v[0] if v else True
        return self.param

    def thing(self, k):
        def put(name):
            return lambda v: self.par.setdefault(k, {}).update({name: v})
        return types.SimpleNamespace(set_uv=put("uv"), set_bend_rest_vert=put("ref"), param=types.SimpleNamespace(set=lambda a, b: self.par.setdefault(k, {}).update({a: b})),
                                     set_param_spatial=lambda a, w, target: self.edge.update({a: (np.array(w), target)}),
                                     pin=lambda: types.SimpleNamespace(move_to=lambda X, a, b: self.moves.append((k, X, a, b))))

    def sphere(self, mid, size):
        self.ball.append((mid, size))
        got = types.SimpleNamespace(invert=lambda: (self.how.append("hollow"), got)[1], transform_to=lambda *a: (self.how.append(a), got)[1])
        return got

    def build(self):
        n = len(self.tri["cloth"][0])
        shift = len(self.tri["body"][0]) if "body" in self.tri else 3
        self._map_by_name = {"cloth": shift + self.r.permutation(n)}
        return self

    def start(self, blocking):
        assert blocking
        self.film = self.r.normal(size=(self.set["frames"], max(self._map_by_name["cloth"]) + 1, 3))

    def vertex(self, at=None):
        at = len(self.film) - (5 if self.short else 1) if at is None else at
        return self.film[at], at


def handed(pc, seed):
    """what is wrong with what Host.solve gives the solver and takes from it, or None"""
    real_read = pc.READ
    if f'"{real_read}"' not in build_text:
        return "the share is read back from another file than the solver's"
    r = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        f, W, B = job(r, d)
        deep = float(r.choice([0.0, pc.HEM]))
        par = {"density": r.uniform(0.1, 0.3), "young-mod": r.uniform(100, 900), "bend": r.uniform(1, 9), "bend-warp": r.uniform(1, 9), "bend-weft": r.uniform(1, 9), "friction": r.uniform(0.2, 0.5)}
        BF = np.array([[0, 1, 2]], np.int32)
        ref, X = W + r.normal(size=W.shape), W + r.normal(size=W.shape)
        moves = [(B[0], 0.2, 0.5), (B[1], 0.5, 0.9)]
        front = types.ModuleType("frontend")
        sys.modules.update(frontend=front, ppf_cloth=ppf_cloth)
        back = os.getcwd()
        os.chdir(d)
        try:
            pc.READ = "seen.txt"
            for name, there in (("same", "0.2"), ("other", "1")):      # the solver reads another share: stop
                pathlib.Path("seen.txt").write_text(there)
                on = Solver(r)
                front.App = types.SimpleNamespace(create=lambda n: on)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        got, moved = pc.Host(f, par, BF, "x", pc.doubled(f, deep), 0.2).solve("wear", X, 2.0, body=B[-1], moves=moves, ref=ref)
                    if name == "other":
                        return "another share of the folds is waiting for the solver, and it was started"
                    worn = on
                except AssertionError:
                    if name == "same":
                        return "it does not start with the share it wrote"
            front.App = types.SimpleNamespace(create=lambda n: Solver(r, short=True))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    pc.Host(f, par, BF, "x", pc.doubled(f, deep), 0.2).solve("wear", X, 1.0, body=B[-1])
                return "a run that stopped early was taken as finished"
            except AssertionError:
                pass
            ball = Solver(r)
            front.App = types.SimpleNamespace(create=lambda n: ball)
            with contextlib.redirect_stdout(io.StringIO()):
                small, _ = pc.Host(f, par, BF, "x", pc.doubled(f, deep), 0.2).solve("crumple", W, 2.7, at=50)
        finally:
            os.chdir(back)
            pc.READ = real_read
    if any(on.set["fps"] != pc.FPS or on.set["dt"] != 1e-2 or on.set["frames"] != round(s * pc.FPS) for on, s in ((worn, 2.0), (ball, 2.7))) or "inactive-momentum" in worn.set or not ball.set.get("inactive-momentum"):
        return "the frames, their time or the steps"
    ci = worn._map_by_name["cloth"]
    if not np.array_equal(got, worn.film[-1][ci]) or abs(moved - np.linalg.norm(worn.film[-1][ci] - worn.film[-1 - pc.FPS // 2][ci], axis=1).mean()) > 1e-9:
        return "the points taken at the end are not the cloth's"
    if not np.array_equal(small, ball.film[50][ball._map_by_name["cloth"]]):
        return "the ball was not taken at its moment"
    for on, V in ((worn, X), (ball, W)):
        c = on.par["cloth"]
        if not np.array_equal(on.tri["cloth"][0], V) or not np.array_equal(on.tri["cloth"][1], f.Fw) or not np.allclose(np.array(c.get("uv", 0)), f.uv, atol=1e-6):
            return "the cloth, its triangles or its pattern"
        if any(c.get(k) != v for k, v in par.items()):
            return "the fabric's values"
        if e := edges(on.edge, f, par, deep):
            return e
    if worn.par["cloth"].get("ref") is not ref or "ref" in ball.par["cloth"]:
        return "the folds are not the ball's"
    if abs(worn.set["gravity"][2] + ppf_cloth.G) > 1e-9 or any(worn.set["gravity"][:2]) or any(ball.set["gravity"]):
        return "the weight"
    if not np.array_equal(worn.tri["body"][0], B[-1]) or not np.array_equal(worn.tri["body"][1], BF) or worn.par["body"]["friction"] != par["friction"] or [(k, a, b) for k, _, a, b in worn.moves] != [("body", *m[1:]) for m in moves] or any(x[1] is not m[0] for x, m in zip(worn.moves, moves)):
        return "the body, or how it moves"
    mid = 0.5 * (W.min(0) + W.max(0))
    if worn.ball or len(ball.ball) != 1 or "body" in ball.tri or not np.allclose(ball.ball[0][0], mid) or ball.ball[0][1] != pc.OPEN or ball.how[0] != "hollow" or not np.allclose(ball.how[1][0], mid) or ball.how[1][1:] != (pc.BALL, pc.CLOSE):
        return "the sphere"


def edges(got, f, par, deep):
    """what is wrong with the double edges, or None. The job's squares are 10 cm wide and sewn at u = 0.1: everything within
    `deep` of the three other sides, on either"""
    u = f.UV - np.where(f.pid[:, None] > 0, [0.05, 0.0], 0.0)      # the pieces lie over each other in the pattern, as real ones do
    near = (u[:, 0] < deep) | (u[:, 1] < deep) | (u[:, 1] > 0.1 - deep)
    if set(got) != {"density", "bend", "bend-warp", "bend-weft"}:
        return f"the values set at the edges: {sorted(got)}"
    for k, (w, target) in got.items():
        if abs(target / par[k] - (2 if k == "density" else 4)) > 1e-9 or not np.array_equal(w[f.inv] > 0, near | (np.bincount(f.inv, near) > 0)[f.inv]):
            return f"the edges' {k}"


def main(seed):
    with tarfile.open(os.path.join(HERE, "results", "solver_rest_from_uv.tgz")) as z:
        built = z.extractfile("rest_from_uv.txt").read().decode().split()[1]
    if built != build_solver.mark(__file__).split()[1]:
        sys.exit("(6) results/solver_rest_from_uv.tgz was built with other changes than build_solver.py's: build it again")
    for k in range(20):
        if e := handed(ppf_crumple, seed * 100 + k) or tried(ppf_crumple, seed * 100 + k):
            sys.exit(f"seed {seed}: {e}")
    text = pathlib.Path(ppf_crumple.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS:
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        m.__file__ = ppf_crumple.__file__
        exec(text.replace(a, b), m.__dict__)
        if not (any(handed(m, seed * 100 + k) for k in range(8)) or any(tried(m, seed * 100 + k) for k in range(8))):
            sys.exit(f"a planted fault went unseen: {a} -> {b}")
    print(f"seed {seed}: ok, {len(FAULTS)} planted faults caught")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
