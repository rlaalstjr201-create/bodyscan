"""make_garment.py with its stages faked: random garments, each stopping at stage 1, losing its GPU result, ending stage 3
ok, under review, or stopped short with its report left ok; a random Kaggle run (done, today's share too small: exit 3,
or raising as a failed upload does). Old results from earlier runs lie in the result folder.
  (1) property: stage 3 runs exactly for the garments that passed stage 1 and got a result fetched in this run (never an
      old one)
  (2) property: the exit is 0 only when every garment ended stage 3 ok with exit 0
  (3) property: one GPU run for all the garments that passed stage 1, none when no garment did
  (4) property: each garment's line says what happened: stopped at stage 1, ready for Colab, the GPU run failed, result
      not accepted, or stage 3's status; one product given twice is refused before anything runs
Planted faults that must fail: FAULT=label (Colab garments called not accepted), FAULT=stale (any result in the folder
taken, however old), FAULT=each (a GPU run per garment). Run: python drape/test_make_garment.py <seed>"""
import contextlib, io, os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_garment as mg

FAULT = os.environ.get("FAULT", "")
if FAULT == "label":
    src = open(mg.__file__, encoding="utf-8").read().replace('"ready for Colab', '"the GPU result was not accepted')
    exec(compile(src, mg.__file__, "exec"), mg.__dict__)


def outcome(fate, run):
    """what the garment's line must start with"""
    if fate == "stop":
        return "stopped after stage 1"
    if run != "ok":
        return {"short": "ready for Colab", "raise": "the GPU run failed"}[run]
    return "the GPU result was not accepted" if fate == "lost" else "stage 3: " + {"ok": "ok", "bad3": "review", "exit3": "ok (exit 1)"}[fate]


def one_case(r, case, t):
    for f in os.listdir(t):
        os.remove(os.path.join(t, f))
    names = [f"m{case}x{k}" for k in range(int(r.integers(1, 5)))]
    fate = {m: str(r.choice(["stop", "lost", "ok", "bad3", "exit3"])) for m in names}
    run = str(r.choice(["ok", "ok", "ok", "short", "raise"]))
    old = time.time() - 3600
    for m in names:
        if r.random() < 0.5:      # an old result from an earlier run
            p = os.path.join(t, m + "_worn.npz")
            open(p, "w").close()
            os.utime(p, (old, old))
    stage3, gpu_runs = [], []

    def build(d, size, body, result=None):
        m = os.path.basename(d)
        if result is None:
            return (0, {"status": "review"}) if fate[m] == "stop" else (0, {"status": "waiting for the GPU", "fabric": "SED-1044"})
        stage3.append(m)
        return (1 if fate[m] == "exit3" else 0), {"status": "review" if fate[m] == "bad3" else "ok"}      # exit3: stopped short

    def gpu(jobs, minutes):
        gpu_runs.append([j for j, _ in jobs])
        if run == "short":
            return 3
        if run == "raise":
            raise AssertionError("the upload failed: 500")
        for j, _ in jobs:
            if fate[j] != "lost":
                open(os.path.join(t, j + "_worn.npz"), "w").close()
        return 1 if any(fate[j] == "lost" for j, _ in jobs) else 0      # as kaggle_run: its worst fetch
    mg.build, mg.kaggle_run.main = build, gpu
    items = [(f"products/{m}", "M") for m in names]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = sum(mg.main([i], "b", 30) for i in items) if FAULT == "each" else mg.main(items, "b", 30)
    said = dict(line.split(": ", 1) for line in out.getvalue().splitlines() if line.split(": ", 1)[0] in names)
    passed = [m for m in names if fate[m] != "stop"]
    want3 = [m for m in passed if run == "ok" and fate[m] != "lost"]
    assert sorted(stage3) == sorted(want3), f"(1) case {case}: stage 3 for {stage3}, should be {want3} ({fate}, run {run})"
    assert (code == 0) == all(run == "ok" and fate[m] == "ok" for m in names), f"(2) case {case}: exit {code} ({fate}, run {run})"
    assert len(gpu_runs) == (1 if passed else 0), f"(3) case {case}: {len(gpu_runs)} GPU runs for {passed}"
    for m in names:
        assert said.get(m, "").startswith(outcome(fate[m], run)), f"(4) case {case}: {m} said {said.get(m)!r}, should start {outcome(fate[m], run)!r}"


def main(seed):
    r = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as t:
        mg.WORN = t
        if FAULT == "stale":
            mg.fresh = lambda name, since: os.path.join(t, name + "_worn.npz") if os.path.exists(os.path.join(t, name + "_worn.npz")) else None
        for case in range(200):
            one_case(r, case, t)
        ran = []
        mg.build = lambda *a: ran.append(a) or (0, {})
        with contextlib.redirect_stdout(io.StringIO()):
            twice = mg.main([("products/m1", "M"), ("products/m1", "L")], "b", 30)
        assert twice == 2 and not ran, f"(4) one product in two sizes: exit {twice}, {len(ran)} stages run"
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
