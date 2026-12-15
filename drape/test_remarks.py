"""remarks.py on random runs of judgings, held against a slow reading of the same rules, and on judges' own sentences:
(1) a remark's count is the number of judgings that called it serious; it stands unless the last two that both judges
    answered are without it; small remarks count for nothing;
(2) the two judges are not asked while one standing remark made twice has no cause measured since, one that fits no kind
    included; the GPU waits while that is so and none of them got its first cause after the last judging;
(3) a cause needs numbers that come nearer the photo, a remark that stands, and not the thing that was mended before;
    it lapses when the remark is made again, and nothing else does;
(4) judges' sentences about swollen sleeves, labels and cuffs are told apart, and one that fits nothing is shown.
Run: PYTHONPATH=drape python drape/test_remarks.py [seed]     FAULT=small|once|forever|stale|nearer|again|early|other|any|between plants a fault"""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remarks as rm

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
SAY = {
    "swollen sleeve": ("both sleeves, upper arm to cuff", "The sleeves balloon outward above tight cuffs, unlike the flat photo."),
    "label": ("back, upper back below the neck", "A dark label patch that looks pasted on."),
    "hem": ("hem rib at the side", "The ribs are wavy and broken at the side of the band."),
    "side seam": ("side seam below the sleeve", "The line wobbles in a small zigzag."),
    "other": ("trouser pocket", "It points the wrong way."),
}
REAL = [
    ("whole sleeve and sleeve-to-body join", "Sleeve forms a huge smooth balloon. It is stiff and tube-like.", {"swollen sleeve"}),
    ("sleeves and cuffs", "The sleeve is a large inflated barrel, and the cuff pinches in sharply at the wrist.", {"swollen sleeve"}),
    ("both sleeves, lower half", "Heavily gathered, with large dark pouches of fabric above the cuffs.", {"swollen sleeve"}),
    ("sleeves", "The sleeves are swollen, far wider than the arm.", {"swollen sleeve"}),
    ("sleeve", "It is cut far too large for the arm.", {"swollen sleeve"}),
    ("neckline", "The neck opening is far too wide; the sleeves are right.", {"neck"}),
    ("hem rib", "Rib stitches are much larger than on the cuffs in the photo.", {"hem"}),
    ("cuff nearest the viewer", "The cuff edge is jagged, with stepped notches underneath.", {"crumpled cuff"}),
    ("cuffs", "The cuffs flare out like a bell instead of gripping the wrist.", {"flared cuff"}),
    ("white chest badge", "The badge is skewed and bent into a wavy parallelogram.", {"label"}),
    ("the chest patch", "It is blurred and smeared where the cloth turns away.", {"label"}),
    ("upper centre back, below the collar", "A dark blurry rectangle with a ragged tab.", {"label"}),
    ("right underarm, between sleeve and body", "Lighter, blotchy reddish patches with hard edges.", {"under the arm"}),
    ("trouser pocket", "It points the wrong way.", {"other"}),
]
if FAULT == "once":
    rm.TWICE = 99
if FAULT == "forever":
    rm.CLEAR = 10 ** 6
if FAULT == "small":
    real_judgings = rm.judgings
    rm.judgings = lambda v: real_judgings(json.loads(json.dumps(v).replace('"serious": false', '"serious": true')))
if FAULT == "again":      # a thing mended before passes for a new cause
    real_cause, turn = rm.cause, iter(range(10 ** 6))
    rm.cause = lambda n, k, what, *a, **kw: real_cause(n, k, f"{what} ({next(turn)})", *a, **kw)
if FAULT == "early":      # a cause from before the last judging still opens the GPU (code review, 2026-12-16)
    rm.measured_since = lambda n, ev=None: len(rm.state(n, ev)[1]) < sum(v["times"] >= rm.TWICE for v in rm.state(n, ev)[0].values())
if FAULT == "any":        # any cause filed since opens it, of a remark made once too (the same review, second look)
    def any_cause(n, ev=None):
        last = rm.judgings(rm.load(ev / f"verdict_{n}.json"))[-1][0]
        return any(c["latest"] == last for old in rm.load(ev / f"causes_{n}.json").values() for c in old)
    rm.measured_since = any_cause
if FAULT == "other":      # what fits no kind is never held (the same review)
    real_state = rm.state
    rm.state = lambda n, ev=None: (real_state(n, ev)[0], real_state(n, ev)[1] - {"other"})
if FAULT == "stale":
    real_load = rm.load
    def load(p):
        d = real_load(p)
        if p.name.startswith("causes"):
            last = rm.standing(real_load(p.with_name(p.name.replace("causes", "verdict"))))
            d = {k: [dict(c, after_judging=last[k]["last"]) if k in last else c for c in v] for k, v in d.items()}
        return d
    rm.load = load

bad = []
tmp = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(seed)


def judging(i):
    """the one or two answers to one set of pictures"""
    out = []
    for j in range(1 if rng.random() < 0.15 else 2):
        faults = [{"where": w, "what": t, "serious": bool(rng.random() < 0.7)} for w, t in SAY.values() if rng.random() < 0.35]
        out.append({"pack": f"p{i}", "answer": {"judge": f"{i}{j}", "faults": faults}})
    return out


def slow(answers, k):
    """(times, stands, last) of one remark, read off the list by hand"""
    packs = list(dict.fromkeys(a["pack"] for a in answers))
    hit = [p for p in packs if any(f["serious"] and f["where"] == SAY[k][0] for a in answers if a["pack"] == p for f in a["answer"]["faults"])]
    if not hit:
        return 0, False, None
    after = packs[packs.index(hit[-1]) + 1:]
    both = [p for p in after if sum(a["pack"] == p for a in answers) == 2]
    return len(hit), len(both) < 2, hit[-1]


def refused(*a):
    try:
        rm.cause(*a, ev=tmp)
        return False
    except SystemExit:
        return True


for case in range(60):
    name = f"m{case}"
    answers, notes, filed, mended = [], {}, {}, {k: set() for k in SAY}
    (tmp / f"causes_{name}.json").unlink(missing_ok=True)
    for i in range(int(rng.integers(2, 9))):
        answers += judging(i)
        (tmp / f"verdict_{name}.json").write_text(json.dumps({"answers": answers}), encoding="utf-8")
        want = {k: slow(answers, k) for k in SAY}
        got = rm.counted({"answers": answers})
        for k, (n, stands, last) in want.items():
            g = got.get(k, {"times": 0, "stands": False, "last": None})
            if (g["times"], g["stands"], g["last"]) != (n, stands, last):
                bad.append(f"(1) seed {seed} case {case} judging {i}: {k} {n} times, stands {stands}; counted {g}")
        for k in SAY:
            if rng.random() < 0.4:
                n, stands, last = want[k]
                what, photo, before = f"width {rng.integers(3)}", 16.6, 24.6
                after = float(rng.choice([16.7, 25.0]))
                ok = stands and after < before and not any(w == what and p != last for w, p in mended[k])
                if FAULT == "nearer" and after > before:
                    after = 17.0
                if refused(name, k, what, photo, before, after) == ok:
                    bad.append(f"(3) seed {seed} case {case} judging {i}: {k}, {what} {before} -> {after} {'refused' if ok else 'taken'}")
                if ok:
                    filed[k] = filed[k] if notes.get(k) == last else i
                    notes[k] = last
                    mended[k].add((what, last))
        twice = {k for k, (n, stands, _) in want.items() if stands and n >= 2}
        open_ = {k for k in twice if notes.get(k) != want[k][2]}
        if bool(rm.before_judges(name, tmp)) != bool(open_):
            bad.append(f"(2) seed {seed} case {case} judging {i}: judges {'asked' if open_ else 'held up'}, without a cause: {open_}")
        wait = bool(open_) and not any(filed.get(k) == i for k in twice - open_)
        if bool(rm.before_gpu(name, tmp)) != wait:
            bad.append(f"(2) seed {seed} case {case} judging {i}: the GPU {'not ' if wait else ''}held up; {open_} of {twice}, last measured after {filed}")
for where, what, want in REAL:
    got = rm.kinds({"where": where, "what": what})
    if got != want:
        bad.append(f"(4) '{where}: {what}' is {got}, not {want}")
odd = {"where": "trouser pocket", "what": "It points the wrong way.", "serious": True}
(tmp / "verdict_x.json").write_text(json.dumps({"answers": [{"pack": "p", "answer": {"faults": [odd]}}]}))
with contextlib.redirect_stdout(io.StringIO()) as shown:
    rm.table("x", tmp)
if "wrong way" not in shown.getvalue():
    bad.append("(4) a remark that fits no kind is not shown")
# (3) a cause filed between the two judges' answers lapses when the second makes the remark too
for again in (False, True):
    both = [{"pack": p, "answer": {"faults": [dict(where=SAY["hem"][0], what=SAY["hem"][1], serious=True)]}} for p in ("a", "a", "b", "b")]
    (tmp / "causes_y.json").unlink(missing_ok=True)
    (tmp / "verdict_y.json").write_text(json.dumps({"answers": both[:3]}), encoding="utf-8")
    rm.cause("y", "hem", "width", 46, 52, 47, ev=tmp)
    both[3]["answer"]["faults"] *= again
    (tmp / "verdict_y.json").write_text(json.dumps({"answers": both}), encoding="utf-8")
    if FAULT == "between":
        rm.holds = lambda note, now: note["after_judging"] == now["last"]
    if bool(rm.before_gpu("y", tmp)) != again or bool(rm.before_judges("y", tmp)) != again:
        bad.append(f"(3) filed between two answers, the second {'says it again' if again else 'does not say it'}: {rm.before_gpu('y', tmp)}")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:6]))
sys.exit(1 if bad else 0)
