"""Properties of claude_read.py with a made-up reader in Claude's place (no call is made):

  (1) a point stands only when two of its answers lie within tol, and is then one of the answers given, never a mean
  (2) the photos stand only when two answers name the same one; a reader that says something else each time gives null
  (4) a call that fails or answers without JSON is an error, and nothing is written (FAULT=kept)
  (5) a rib the readers did not agree on stops the garment, one they agree is not there does not (FAULT=torn)
  (3) fill() answers what is left to do once, in the form product_build.py reads, and then has nothing left

    python drape/test_claude_read.py [seed]      FAULT=first|mean|near plants a fault it must catch
"""
import json, os, pathlib, sys, tempfile
import numpy as np
import claude_read as c

FAULT = os.environ.get("FAULT", "")
NAMES = ["neck_in_left", "shoulder_left", "cuff_rib_outer_left"]


def faults():
    settle = c.settle
    if FAULT == "first":      # the first answer whatever the others say
        c.settle = lambda A, n, tol: (A[0].get(n), True)
    if FAULT == "mean":
        c.settle = lambda A, n, tol: (np.mean([a[n] for a in A if a.get(n)], 0).tolist() if any(a.get(n) for a in A) else None, True)
    if FAULT == "near":      # answers far apart taken as the same
        c.settle = lambda A, n, tol: settle(A, n, 20 * tol)


def points(r):
    tol = 5.0
    true = r.uniform(100, 900, 2)
    far = lambda: (true + r.choice([-1, 1], 2) * r.uniform(20, 60, 2) * (1 + 3 * r.random())).tolist()
    close = lambda: (true + r.uniform(-1.5, 1.5, 2)).tolist()
    kind = int(r.integers(0, 4))
    given = [[close(), close()], [close(), far(), close()], [None, None], [close(), None]][kind]
    v, ok = c.settle([{"p": g} for g in given], "p", tol)
    assert ok == (kind != 3), f"(1) kind {kind}: agreed {ok} on {given}"
    assert v in given if ok else v is None, f"(1) kind {kind}: {v} is none of the answers {given}"
    if kind == 1:
        assert np.hypot(*(np.array(v) - true)) < tol, f"(1) the odd answer {v} stood, the point is {true}"
    apart = [[100, 100], [100 + 3 * tol, 100], [100, 100 + 3 * tol]]
    assert c.settle([{"p": g} for g in apart], "p", tol) == (None, False), "(1) three answers apart, one stood"


def folder(d):
    (d / "claude").mkdir()
    (d / "claude/pick.json").write_text(json.dumps({"candidates": ["a.png", "b.png", "c.png"]}), encoding="utf-8")


def reader(answers):
    left = list(answers)
    return lambda pictures, prompt: left.pop(0)


def picks(r):
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        folder(d)
        a, b = (int(v) for v in r.permutation(3)[:2])
        out = c.pick(d, reader([{"front": a, "back": b}, {"front": a, "back": None}, {"front": b, "back": b}]))
        assert (out["front"], out["back"]) == (a, b), f"(2) two of three said front {a}, back {b}: {out}"
        out = c.pick(d, reader([{"front": 0, "back": 1}, {"front": 1, "back": 2}, {"front": 2, "back": 0}]))
        assert (out["front"], out["back"]) == (None, None), f"(2) no two answers the same, yet {out}"
        out = c.pick(d, reader([None, None, None]))
        assert (out["front"], out["back"]) == (None, None), f"(2) no answer at all, yet {out}"


def filled(r):
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        folder(d)
        assert c.fill(d, lambda *q: {"front": 1, "back": 2}) == "pick"
        assert json.loads((d / "pick_claude.json").read_text(encoding="utf-8"))["_candidates"] == ["a.png", "b.png", "c.png"]
        assert c.fill(d, None) is None, "(3) nothing left, yet asked again"
        todo = {"_image": "a.png", "points": {n: {"what": n} for n in NAMES},
                "auto": {"hps_left": [1, 10], "hps_right": [9, 10], "hem_bottom_center": [5, 700]}}
        (d / "claude/todo.json").write_text(json.dumps(todo), encoding="utf-8")
        assert c.fill(d, lambda *q: {NAMES[0]: [3, 4], NAMES[1]: [30, 40], NAMES[2]: None}) == "points"
        got = json.loads((d / "points_claude.json").read_text(encoding="utf-8"))
        assert got["_image"] == "a.png" and got[NAMES[0]] == [3, 4] and got[NAMES[2]] is None and set(NAMES) <= set(got), f"(3) {got}"
        assert c.fill(d, None) is None, "(3) nothing left, yet asked again"


class Done:
    def __init__(self, code, said):
        self.returncode, self.stdout, self.stderr = code, said.encode(), b""


def unanswered():
    """(4) with a made-up `claude` program"""
    real, which = c.subprocess.run, c.shutil.which
    c.shutil.which = lambda name: name
    try:
        for code, said in ((1, "You've hit your limit"), (0, "I cannot see the pictures"), (1, '{"front": 1, "back": 2}')):
            c.subprocess.run = lambda *a, **k: Done(code, said)
            asked = c.ask if FAULT != "kept" else (lambda pictures, prompt: c.parse(said))
            with tempfile.TemporaryDirectory() as t:
                d = pathlib.Path(t)
                folder(d)
                (d / "claude/pick.png").write_bytes(b"")
                try:
                    c.fill(d, asked)
                except RuntimeError:
                    pass
                assert not (d / "pick_claude.json").exists(), f"(4) exit {code}, {said!r}: kept as an answer"
        c.subprocess.run = lambda *a, **k: Done(0, '{"front": 1, "back": 2}')
        assert c.ask([], "") == {"front": 1, "back": 2}, "(4) a good answer refused"
    finally:
        c.subprocess.run, c.shutil.which = real, which


def torn():
    """(5) at landmarks.torn_ribs, which reads what points() leaves in _open"""
    import landmarks
    look = landmarks.torn_ribs if FAULT != "torn" else (lambda q: [])
    apart = lambda k: {"cuff_rib_outer_left": [100, 100 + 40 * k], "neck_out_bottom": None, "neck_in_left": [5 + 40 * k, 5]}
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        (d / "claude").mkdir()
        todo = {"_image": "a.png", "points": {n: {"what": n} for n in apart(0)},
                "auto": {"hps_left": [1, 10], "hps_right": [9, 10], "hem_bottom_center": [5, 700]}}
        (d / "claude/todo.json").write_text(json.dumps(todo), encoding="utf-8")
        got = c.points(d, reader([apart(0), apart(1), apart(2)]))
        assert look(got) == ["cuff_rib_outer_left"], f"(5) readers apart on a cuff rib: {look(got)}"
        got = c.points(d, reader([apart(0), apart(0)]))
        assert look(got) == [], f"(5) agreed readings taken for torn: {look(got)}"


def main(seed):
    faults()
    unanswered()
    torn()
    assert c.parse('so {"front": 1}\n```json\n{"front": 3, "back": null}\n```') == {"front": 3, "back": None}
    assert c.parse("I cannot see it") is None
    for case in range(200):
        points(np.random.default_rng([seed, case]))
    for case in range(10):
        picks(np.random.default_rng([seed, case]))
    filled(None)
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
