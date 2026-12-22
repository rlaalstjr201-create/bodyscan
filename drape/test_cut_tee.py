"""make_tee.py run whole, from the chart to the pattern's file, on random charts: how its sleeve comes out.
(1) a chart with the sleeve's width and cap (read off the photo): that wide and that high, to 0.3 cm;
(2) without them a sleeve of up to 35 cm: the cap of a tee, 0.42 to 0.6 of the arm hole, a long one's 0.2 to 0.3; just
    under 35 cm is a short one, just over it a long one;
(3) a sleeve of 10 to 15 cm is cut too, and keeps a third of its length under the arm.
Each chart is cut twice, as product_build.py does it: with an arm hole 2 cm too short on the chart, then with the one the pattern got.
Every fault in FAULTS is planted into the script after that and has to be caught. They all lie behind GarmentCode's part,
which takes nine tenths of the time: they get the patterns it made for the clean run.
Run: PYTHONPATH=".pylib;drape" python drape/test_cut_tee.py [seed]"""
import concurrent.futures
import contextlib
import copy
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = (HERE / "make_tee.py").read_text(encoding="utf-8")
os.environ.update(ARMHOLE_STRAIGHT="keep", RIB_CM="0", SLEEVE_OPEN="17")      # as product_build.py has a tee cut
FAULTS = [('C.get("소매폭"), cap_share(C, ch))', 'C.get("소매폭"))'),
          ('C.get("소매폭"), cap_share(C, C["암홀"]))', 'C.get("소매폭"))'),
          ("raise_armhole(pat, C['소매폭'], C['소매산'])", "raise_armhole(pat, C['소매산'], C['소매폭'])"),
          ("SHORT_SHARE, SHORT_CM = 0.53, 35", "SHORT_SHARE, SHORT_CM = 0.53, 31"),
          ("SHORT_SHARE, SHORT_CM = 0.53, 35", "SHORT_SHARE, SHORT_CM = 0.53, 50"),
          ("SHORT_SHARE, SHORT_CM = 0.53, 35", "SHORT_SHARE, SHORT_CM = 0.264, 35"),
          ("return min(SHORT_SHARE, (1 - SEAM_SHARE) * C[\"소매길이\"] / ah)", "return SHORT_SHARE")]


def charts(seed):
    """[(what is tried, the size's row)]"""
    r = np.random.default_rng(seed)
    def row(long_, **more):
        chest = r.uniform(50, 60)
        return dict(총장=r.uniform(66, 76), 어깨너비=chest - r.uniform(4, 8), 가슴단면=chest, 소매길이=long_,
                    암홀=r.uniform(23, 26), **more)
    long_ = r.uniform(19, 26)
    return [("photo", row(long_, 소매폭=r.uniform(20, 22.5), 소매산=long_ * r.uniform(0.5, 0.65))),
            ("short", row(r.uniform(20, 30))), ("short", row(34.5)), ("long", row(35.5)), ("long", row(r.uniform(45, 60))),
            ("tiny", row(r.uniform(10, 15)))]


def cut(text, row, made, replay):
    """((width, cap) of the four sleeve panels in the file the script writes, the body's arm hole as the script says it), cm. made: GarmentCode's patterns, in the order the
    script asked for them; replay: take them from there"""
    assert text.count("def build():") == 1
    text = text.replace("def build():", "@kept\ndef build():")
    left = iter(made)
    def kept(build):
        def again():
            if replay:
                return copy.deepcopy(next(left))
            made.append(copy.deepcopy(build()))
            return copy.deepcopy(made[-1])
        return again
    with tempfile.TemporaryDirectory() as t:
        chart, out = pathlib.Path(t) / "chart.json", pathlib.Path(t) / "cut"
        neck = {"shape": "CircleNeckHalf", "front_depth_cm": 8.5, "width_cm": 17.0, "rib_cm": 2.0, "back_depth_cm": 2.0}
        chart.write_text(json.dumps({"sizes": {"M": row}, "neck": neck}), encoding="utf-8")
        sys.argv = ["make_tee.py", "std", str(chart), "M", str(out)]
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            exec(compile(text, "make_tee.py", "exec"), {"__file__": str(HERE / "make_tee.py"), "__name__": "__main__", "kept": kept})
        pat = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    got = []
    for name, pn in pat["panels"].items():
        if "sleeve" in name:
            V = np.array(pn["vertices"])
            far = V[np.abs(V[:, 0]) > 1]
            got.append((float(-far[:, 1].min()), float(np.ptp(far[:, 0]))))
    return got, float(re.search(r"curve made straight ([\d.]+) cm", said.getvalue())[1])


def wrong(text, what, row, made, replay):
    try:
        got, _ = cut(text, row, made, replay)
    except (Exception, SystemExit) as e:
        return f"{what}, sleeve {row['소매길이']:.1f}: {type(e).__name__} {e}"
    for width, cap in got:
        share = cap / np.hypot(width, cap)
        ok = {"photo": lambda: abs(width - row["소매폭"]) < 0.3 and abs(cap - row["소매산"]) < 0.3,
              "short": lambda: 0.42 < share < 0.6, "long": lambda: 0.2 < share < 0.3,
              "tiny": lambda: row["소매길이"] - cap > 0.33 * row["소매길이"]}[what]()
        if not ok or len(got) != 4:
            return f"{what} {({k: round(v, 1) for k, v in row.items()})}: cut {width:.1f} wide, cap {cap:.1f}, share {share:.2f}"
    return None


def run(job):
    """what is wrong with one chart's garment, and with each fault planted"""
    (what, row), made, said = job, [], []
    _, hole = cut(SOURCE, row, made, False)
    for fault in [None, *FAULTS]:
        assert not fault or SOURCE.count(fault[0]) == 1, fault[0]
        text = SOURCE.replace(*fault) if fault else SOURCE
        said.append(wrong(text, what, dict(row, 암홀=hole - 2), made, True) or wrong(text, what, dict(row, 암홀=hole), made, True))
    return said


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        got = list(pool.map(run, charts(seed)))
    for said in got:
        if said[0]:
            sys.exit(f"seed {seed} {said[0]}")
    passed = False
    for f, said in zip(FAULTS, list(zip(*got))[1:]):
        first = next((x for x in said if x), None)
        passed = passed or not first
        print("caught:" if first else "NOT CAUGHT:", f[1][:60], "|", (first or "")[:120])
    if passed:
        sys.exit(f"seed {seed}: a planted fault passed")
    print(f"seed {seed}: ok")
