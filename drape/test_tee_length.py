"""make_tee.py run whole on charts as shops give them, with and without the hem's width:
  (1) property: the pattern is cut to the chart's length either way (70.5 cm for 74 on m7870287, whose chart has no hem width)
  (2) property: front and back are as wide as each other at the hem and under the arm: a tee laid flat has its side seam in
      the middle (the back was 53 cm and the front 59 on m7870287, and its back print looked too big: blind judges, 2026-12-20)
Run: PYTHONPATH=".pylib;drape" python drape/test_tee_length.py      about 15 s a chart
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SEED = int(os.environ.get("SEED", 0))
NAME = "test_tee_length"


def cut(chart):
    """make_tee's words about a chart of one size, and the pattern it cut"""
    with tempfile.TemporaryDirectory() as t:
        f = pathlib.Path(t) / "chart.json"
        f.write_text(json.dumps({"sizes": {"M": chart}}), encoding="utf-8")
        env = dict(os.environ, ARMHOLE_STRAIGHT="keep", RIB_CM="0", SLEEVE_OPEN="10", PYTHONIOENCODING="utf-8")
        cmd = [sys.executable, str(HERE / "make_tee.py"), "std", str(f), "M", NAME]
        r = subprocess.run(cmd, env=env, cwd=HERE.parent, capture_output=True, text=True, encoding="utf-8")
    out = HERE / f"{NAME}.json"
    pat = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    out.unlink(missing_ok=True)
    return r.stdout + r.stderr, pat


def widths(pat, side):
    """(hem, under the arm) width of the left torso panel of a side, cm: its widest at the bottom and below the shoulders"""
    V = np.array(pat["panels"][f"left_{side}torso"]["vertices"], float)
    low = V[V[:, 1] < V[:, 1].min() + 1, 0]
    arm = V[V[:, 1] < V[:, 1].max() - 15, 0]
    return float(np.ptp(low)), float(np.ptp(arm))


def main():
    bad = []
    for case in range(4):
        r = np.random.default_rng([SEED, case])
        chest = r.uniform(52, 60)
        chart = {"총장": r.uniform(62, 78), "어깨너비": chest - r.uniform(4, 7), "가슴단면": chest, "소매길이": r.uniform(20, 25),
                 "소매통단면": 18.0, "암홀": 24.5}
        if case % 2:
            chart["밑단단면"] = chest - r.uniform(0, 3)
        said, pat = cut(chart)
        if pat is None:
            bad.append(f"(2) case {case}: no pattern: {said[-200:]}")
        else:
            (fh, fa), (bh, ba) = widths(pat, "f"), widths(pat, "b")
            if abs(fh - bh) > 0.3 or abs(fa - ba) > 0.3:
                bad.append(f"(2) case {case}: front {fh:.1f} at the hem, {fa:.1f} under the arm; back {bh:.1f}, {ba:.1f}")
        got = re.search(r"'length': np\.float64\(([\d.]+)\)", said)
        if not got or abs(float(got.group(1)) - chart["총장"]) > 1:
            bad.append(f"(1) case {case}: {chart['총장']:.1f} cm on the chart, cut {got.group(1) if got else said[-200:]}")
    for b in bad:
        print("FAIL", b)
    print("PASS" if not bad else f"{len(bad)} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
