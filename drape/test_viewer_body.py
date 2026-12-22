"""viewer_body.py: python drape/test_viewer_body.py [seed]   200 made-up bodies, with and without trousers:
(1) every triangle of skin and trousers is drawn where it was, none lost, none added, no point without a triangle's use added;
(2) skin is pale and red, trousers dark, no triangle has corners of both, and the page's colours are made from those;
(3) what the page reads is what it can read: whole numbers of 32 bits, the name it knows the figure by.
Each of FAULTS planted in the file's own text must be caught."""
import pathlib
import sys
import types

import numpy as np

import viewer_body

FAULTS = (("+ len(V)]", "]"), ("F.astype(np.uint32)", "F"), ("colour(own)", "own"), ('"몸"', '"body"'),
          ("np.tile(SKIN", "np.tile(TROUSERS"), ("np.tile(TROUSERS, (len(used)", "np.tile(SKIN, (len(used)"),
          ("to3(V)", "V"), ('B["show_V"][used]', 'B["show_V"][:len(used)]'), ("own=own", "own=own * 0 + own.mean(0)"))


def wrong(vb, B):
    m = vb.body_mesh(B, lambda v: v * 2, lambda c: (c * 200).astype(np.uint8))
    n, F = len(B["V"]), m["F"]
    want = B["V"][B["F"]]
    if "show_V" in B:
        want = np.r_[want, B["show_V"][B["show_F"]]]
    if F.dtype != np.uint32 or m["name"] != "몸" or m["col"].dtype != np.uint8:
        return "the page cannot read it"
    if F.shape != (len(want), 3) or not np.array_equal(m["V"][F], want * 2):
        return "a triangle is not where it was"
    if len(m["V"]) != n + len(np.unique(B.get("show_F", []))):
        return "points nothing uses"
    r, g, b = m["own"][F[:len(B["F"])]].reshape(-1, 3).T
    if not ((r > 0.3) & (r > g) & (g > b)).all():
        return "the skin has not its colour"
    if (m["own"][F[len(B["F"]):]] > 0.1).any():
        return "the trousers are not dark"
    if not np.array_equal(m["col"], (m["own"] * 200).astype(np.uint8)):
        return "the page's colours are others"


def tried(vb, seed):
    r = np.random.default_rng(seed)
    for k in range(200):
        a, b = r.integers(3, 40, 2)
        B = {"V": r.normal(size=(a, 3)), "F": r.integers(0, a, (r.integers(1, 50), 3))}
        if k % 2:
            B |= {"show_V": r.normal(size=(b, 3)), "show_F": r.integers(0, b, (r.integers(1, 50), 3))}
        if e := wrong(vb, B):
            return f"body {k}: {e}"


def main(seed):
    if e := tried(viewer_body, seed):
        sys.exit(f"seed {seed}, {e}")
    text = pathlib.Path(viewer_body.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS:
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        exec(text.replace(a, b), m.__dict__)
        try:
            e = tried(m, seed)
        except (IndexError, ValueError) as x:
            e = str(x)
        if not e:
            sys.exit(f"a planted fault went unseen: {a} -> {b}")
    print(f"seed {seed}: ok, {len(FAULTS)} planted faults caught")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
