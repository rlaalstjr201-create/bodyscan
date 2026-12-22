"""model_body.py: python drape/test_model_body.py [seed]     2 made-up people of a random height and build, as man and as woman,
through main() and read back from its files, as the other programs read them:
(1) height within 0.5 cm and weight within 0.5 kg of what was asked (the weight worked out here by another road), also of the
    body pose_set.py makes of fit_params2.json with no joint turned, which is the same body point for point (1 mm);
(2) feet on 0, trunk over the middle, triangles outwards, parts and triangles as Anny's, Korean and grown up;
(3) at the same height and weight a man's shoulders are broader for his hips than a woman's;
(4) a slim man and a heavy woman are made, one just past what Anny has is refused, and a number that is none; then nothing is written.
Each of FAULTS planted in the file's own text must be caught."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types

import numpy as np

import model_body
import pose_set

FAULTS = (('"man": 0.0, "woman": 1.0', '"man": 1.0, "woman": 0.0'), ("V = self.skinned()", "V = self.points()"), ("V=V, F=b.F", "V=V * 100, F=b.F"),
          ("F=b.F, lab", "F=b.F[:, ::-1], lab"), ("lab=b.lab)", "lab=b.lab * 0)"), ('{"phenotypes": b.ph, "local', '{"phenotypes": dict(b.ph, height=0.5), "local'),
          ("asian=1.0", "asian=0.0"), ("float(kg))\n    got", "float(kg) + 1)\n    got"), ("- np.r_[R[self.lab == 0, :2].mean(0)", "- np.r_[R[:, :2].max(0)"),
          ("off)) <= 0.5:      # nan", "off)) <= 50:      # nan"), ("(first / 2, 0.0, 1.0)", "((first + 1) / 2, 1.0)"))


def kilograms(V, F):
    """from the tetrahedra to a point inside; below 0 when the triangles face inwards"""
    a, b, c = (V[F[:, i]] - V.mean(0) for i in range(3))
    return np.linalg.det(np.stack([a, b, c], 1)).sum() / 6 * 1010


def build(V, lab):
    """shoulders for hips: the trunk at 0.80 of the height, and the widest of trunk and legs"""
    H, m = V[:, 2].max(), np.isin(lab, [0, 4, 5])
    at = lambda z: np.ptp(V[m & (abs(V[:, 2] - z * H) < 0.01), 0])
    return at(0.80) / max(at(z) for z in np.arange(0.47, 0.56, 0.01))


def made(mb, d, h, kg, sex):
    """(what is wrong or None, the build)"""
    with contextlib.redirect_stdout(io.StringIO()):
        mb.main(d, h, kg, sex)
    B, ref = np.load(f"{d}/fitted.npz"), np.load(model_body.REF)
    V, F, lab = (B[k] for k in ("V", "F", "lab"))
    with open(f"{d}/fit_params2.json") as f:
        ph = json.load(f)["phenotypes"]
    if not (np.array_equal(F, ref["F"]) and np.array_equal(lab, ref["lab"])):
        return "other triangles or parts", 0
    if abs(V[:, 2].min()) > 1e-6 or abs(V[lab == 0, :2].mean(0)).max() > 1e-6:
        return "it does not stand on the middle of the floor", 0
    if (ph["asian"], ph["african"], ph["caucasian"]) != (1, 0, 0) or abs(ph["age"] - 2 / 3) > 0.01:
        return "of another people or age", 0
    P = pose_set.Poser(d).turned({})[0]
    P -= np.r_[P[lab == 0, :2].mean(0), P[:, 2].min()]
    for who, X in (("the file's body", V), ("the posed one", P)):
        if abs(np.ptp(X[:, 2]) * 100 - h) > 0.5 or abs(kilograms(X, F) - kg) > 0.5:
            return f"{who}: {np.ptp(X[:, 2]) * 100:.1f} cm {kilograms(X, F):.1f} kg, asked {h:.1f} {kg:.1f}", 0
    return ("the posed body is another", 0) if abs(P - V).max() > 0.001 else (None, build(V, lab))


def refused(mb, d, h, kg, sex):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mb.main(d, h, kg, sex)
    except SystemExit:
        return not os.path.exists(d)
    return False


def tried(mb, seed, people):
    r = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as d:
        for n in range(people):
            h = r.uniform(155, 190)
            kg = r.uniform(19.5, 25) * (h / 100) ** 2
            got = {s: made(mb, f"{d}/{n}{s}", h, kg, s) for s in ("man", "woman")}
            for s, (e, _) in got.items():
                if e:
                    return f"{s}: {e}"
            if got["man"][1] < got["woman"][1] + 0.03:
                return "the man has a woman's build"
        for h, kg, s in ((180, 57, "man"), (165, 75, "woman")):
            e, _ = made(mb, f"{d}/{h}", h, kg, s)
            if e:
                return f"{h} cm {kg} kg {s}: {e}"
        for k, (h, kg, s) in enumerate(((160, 87, "woman"), (180, 400, "man"), (float("nan"), 64, "man"))):
            if not refused(mb, f"{d}/no{k}", h, kg, s):
                return f"not refused, or written all the same: {h} cm {kg} kg"


def main(seed):
    if e := tried(model_body, seed, 2):
        sys.exit(f"seed {seed}: {e}")
    text = pathlib.Path(model_body.__file__).read_text(encoding="utf-8")
    for a, b in FAULTS[seed % 2::2]:      # half of them with each seed
        assert text.count(a) == 1, f"no single place for the fault {a}"
        m = types.ModuleType("mutant")
        m.__file__ = model_body.__file__
        exec(text.replace(a, b), m.__dict__)
        try:
            e = tried(m, seed, 1)
        except (SystemExit, Exception) as x:
            e = str(x) or type(x).__name__
        if not e:
            sys.exit(f"a planted fault went unseen: {a} -> {b}")
        print("caught:", b, "|", e[:90], flush=True)
    print(f"seed {seed}: ok")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
