"""The three stages' answers, on a made-up project in a temporary folder:
(1) product_build.broken names the earliest stage with a failed check, and only what failed there; folds (LOOK) and passed checks name nothing;
(2) pair.py over random rounds of making a garment anew: judged better, the new files are the kept ones; worse, as good, or looking the same point for point, every file is the
    kept version's again, byte for byte, none of the new one's left over, and the new one lies in refused; the garment that lies there when nothing is kept yet is kept first;
(3) a copy broken off at any file, on the way to the kept version or back from it, leaves the kept version whole, and the same answer, or any other command, finishes it; a file of the
    kept version open in another program loses nothing; asked again after a refusal, the refused one stays in refused;
    cloth of another colour but the same grey is asked about; the inventory says the size of the version that lies there;
(4) an answer about a garment made anew since moves nothing, nor does one to an experiment (pair.make); a garment that did not pass the gate is never kept;
(5) product_build.bundle holds every file host.sh and the programs it starts need, and is made for no body but a made-up one;
(6) after a failure in the cloth the file is made anew, but not while the judges' remarks hold up the GPU: then none is left, and the answer says why.
Run: PYTHONPATH=".pylib;drape;drape/gpu" python drape/test_stages.py [seed]     FAULT=late|look|stay|left|torn|unmended|grey|twice|oldviews|oldsheet|keptfixed|newfixed|size|unfiled|halfmade|oldgate|anygarment|unpassed|anybody|unheld plants a fault"""
import sys, os, io, re, json, pathlib, shutil, tempfile, contextlib, zipfile
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "gpu")]; import pair, product_build as pb, quality_gate as q
g = pair.gates; seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []; N = "m1"; r = np.random.default_rng(seed)
# (1)
OF = {"size": "pattern", "notch": "pattern", "tex_stretch": "texture", "tex_shade": "texture", "tex_stain": "texture"}; HALF = {"worn cloth taken over": "cloth", "texture made": "texture", "3D viewer written": "texture", "points agree": "pattern", pb.SECOND: "pattern", "job packed for the GPU host": "pattern", "the file for the GPU host made": "upload", "before the GPU, 0.5 cm mesh: fabric within 0": "upload", "before the GPU, 0.5 cm mesh: size within 1.0": "pattern"}; order = ["pattern", "upload", "cloth", "texture"]
if FAULT == "late":
    real_b = pb.broken; pb.broken = lambda c, k: (lambda x: x and ("texture", x[1]))(real_b(c, k))
if FAULT == "look":
    q.LOOK = set()
LOOKS = {"crease", "seam_fold", "spike", "shear"}
for case in range(300):
    lim = {**q.LIMITS, **q.AT_LEAST}; fail = {k for k in lim if r.random() < 0.08}; off = lambda k: (-1 if k in q.AT_LEAST else 1) * (0.5 if k in fail else -0.5 if lim[k] else 0); gate = {k: {"value": lim[k] + off(k), "limit": lim[k], "where": ""} for k in lim} if r.random() < 0.8 else {}
    hard = {k for k in fail if k not in LOOKS and gate}; checks = [{"name": k, "ok": r.random() > 0.1, "detail": "d"} for k in HALF] + ([{"name": pb.GATE, "ok": not hard, "detail": ""}] if gate else []); stages = [HALF[c["name"]] for c in checks if not c["ok"] and c["name"] in HALF] + [OF.get(k, "cloth") for k in hard]; got = pb.broken(checks, gate)
    want = min(stages, key=order.index) if stages else None
    if (got and got[0]) != want or got and any(f"{k} {gate[k]['value']} (limit" in got[1] for k in hard if OF.get(k, "cloth") != want):
        bad.append(f"(1) case {case}: {got}, the earliest is {want}")
# (2) to (4)
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t); pair.ROOT = g.ROOT = t; pair.EV = g.EV = t / "evidence"; (t / f"products/{N}").mkdir(parents=True); (t / "evidence").mkdir()
    for f in g.GPU_FILES:
        (t / f).parent.mkdir(parents=True, exist_ok=True); (t / f).write_text("x")
    for k, c in (("f", "red"), ("b", "blue")):
        Image.new("RGB", (9, 9), c).save(t / f"products/{N}/{k}.png")

    def shots(page, d, fixed=False):      # the browser's part: six pictures that follow from the page
        if "grey" in (t / f"viewer/{page}.html").read_text():
            [Image.new("RGB", (90, 110), (60, 126, 90) if "green" in (t / f"viewer/{page}.html").read_text() else (200, 60, 60)).save(d / f"view_{k + 1}.png") for k in range(6)]; return
        look = (t / f"viewer/{page}.html").read_text().split("|")[0]; s = np.random.default_rng(abs(hash(look)) % 2 ** 32); [Image.fromarray(s.integers(0, 255, (11, 9, 3), np.uint8)).resize((90, 110), 0).save(d / f"view_{k + 1}.png") for k in range(6)]
    plain = shots

    def shots(page, d, fixed=False):      # another camera, another picture
        plain(page, d)
        for f in d.glob("view_*.png") if fixed else ():
            Image.fromarray(np.asarray(Image.open(f))[::-1]).save(f)
    g.shots = shots; quiet = contextlib.redirect_stdout(io.StringIO())
    here = lambda: {f: (t / f).read_bytes() for f in pair.files(N) if (t / f).exists()}; lies = lambda to: {f: (t / f"drape/out_{N}/{to}" / f).read_bytes() for f in pair.files(N) if (t / f"drape/out_{N}/{to}" / f).exists()}

    def made(look, ok=True):
        """the garment made anew"""
        for f in pair.files(N):
            (t / f).parent.mkdir(parents=True, exist_ok=True); (t / f).write_bytes(r.bytes(8))
        gone = f"products/{N}/points_front.json"; (t / gone).unlink() if not (t / f"drape/out_{N}/kept").exists() or (t / f"drape/out_{N}/refused").exists() and r.random() < 0.4 else None; (t / f"products/{N}/flat_points.json").write_text(json.dumps({"front": "f.png", "back": "b.png", "n": int(r.integers(1e9))})); (t / f"viewer/{N}.html").write_text(f"{look}|{r.integers(1e9)}"); h = g.sha(g.garment_files(N))
        pair.entry(N, {"size": f"s{r.integers(1e9)}", "title": "t"}); g.put(g.EV / f"quality_{N}.json", {"pass": ok, "garment": h, "code": g.qc_sha()}); g.put(g.EV / f"page_{N}.json", {"garment": h, "page": g.sha([t / f"viewer/{N}.html"])})

    def say(f, *a):
        with quiet:
            try:
                return f(*a)
            except SystemExit as e:
                return e

    def reply(how):
        k = json.loads((g.EV / f"pair_{N}_key.json").read_text()); o = {"left": "right", "right": "left"}; res = {"better": ["won"] * 3 + ["lost"] * 2 + ["same"], "worse": ["won", "lost", "lost", "same", "same", "same"], "even": ["won", "lost"] + ["same"] * 4}[how]; res = [res[i] for i in r.permutation(6)]
        (t / "a.json").write_text(json.dumps({"set": k["set"], **{str(i + 1): (s if e == "won" else o[s] if e == "lost" else "same") for i, (s, e) in enumerate(zip(k["new"], res))}})); return str(t / "a.json")
    if FAULT == "stay":
        pair.back = lambda n: pair.store(n, "refused")
    if FAULT == "left":      # what the kept version did not have stays
        real_unlink = pathlib.Path.unlink; pathlib.Path.unlink = lambda p, missing_ok=False: None if p.name == "points_front.json" and p.parent.parent.name == "products" and missing_ok else real_unlink(p, missing_ok)
    if FAULT == "torn":
        def store(n, to, views=None):
            d = t / f"drape/out_{n}" / to; shutil.rmtree(d, ignore_errors=True)
            for f in pair.files(n):
                if (t / f).exists():
                    (d / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(t / f, d / f)
            if views:
                shutil.copytree(views, d / "views", dirs_exist_ok=True)
            return d
        pair.store = store
    if FAULT == "unmended":
        pair.torn = lambda n: t / "nothing" / n if sys._getframe(1).f_code.co_name != "back" else t / "evidence/torn"
    if FAULT == "grey":
        real_o = Image.open; pair.Image = type("I", (), {"open": lambda p: real_o(p).convert("L") if "views" in str(p) or "kept_again" in str(p) else real_o(p), "new": Image.new})
    if FAULT == "oldviews":      # the kept version's stored pictures are held against new ones
        pair.again = lambda n: t / f"drape/out_{n}/kept/views"
    if FAULT == "oldsheet":      # the agent is given the stored pictures
        pair.sheet = lambda n, old, new, real_s=pair.sheet, **k: real_s(n, t / f"drape/out_{n}/kept/views", new, **k)
    if FAULT in ("keptfixed", "newfixed"):      # one of the two versions through the fixed camera
        g.shots = lambda page, d, fixed=False: shots(page, d, page.startswith("_kept") == (FAULT == "keptfixed"))
    if FAULT == "twice":
        pair.lies = lambda n: False
    if FAULT == "size":
        pair.entry = lambda n, new=None, real_e=pair.entry: real_e(n, None if sys._getframe(1).f_code.co_name == "back" else new)
    if FAULT == "unfiled":
        pair.lies = lambda n, real_l=pair.lies: real_l(n) and sys._getframe(1).f_code.co_name != "answer"
    if FAULT == "halfmade":
        pair.whole = lambda n, now=True, real_h=pair.whole: sys._getframe(1).f_code.co_name == "compare" and n == N or real_h(n, now)
    if FAULT == "oldgate":
        real_w = pair.whole; pair.whole = lambda n, now=True: real_w(n, False)
    if FAULT == "unpassed":
        pair.whole = lambda n, now=True: True
    if FAULT == "anygarment":
        real_a = pair.answer
        def answer(n, f):
            p = g.EV / f"pair_{n}_key.json"; k = json.loads(p.read_text()); k["garment"] = g.sha(g.garment_files(n)) if "garment" in k else None; p.write_text(json.dumps({a: b for a, b in k.items() if b is not None or a != "garment"})); return real_a(n, f)
        pair.answer = answer
    made("look0", ok=False); say(pair.seed, N); refused = say(pair.keep, N)
    if (t / f"drape/out_{N}/kept").exists() or not isinstance(refused, SystemExit):
        bad.append("(4) a garment that did not pass the gate is kept")
    made("look1"); q1 = g.load(g.EV / f"quality_{N}.json"); g.put(g.EV / f"quality_{N}.json", {**q1, "code": "an older gate"})
    if not isinstance(say(pair.keep, N), SystemExit):
        bad.append("(4) a garment only an older gate passed is kept as passed")
    first = here(); say(pair.seed, N); kept, look = first, "look1"; size = pair.entry(N)
    if lies("kept") != first:
        bad.append("(2) what lay there was not kept before it was made anew")
    ALL = ["alike", "better", "worse", "even", "anew", "torn", "try", "torn back", "open", "torn back"]
    for k in range(20):
        how = str(r.choice(ALL)) if k >= len(ALL) else ALL[k]; new_look = look if how == "alike" else f"look{k + 2}"; made(new_look); new = here(); new_size = pair.entry(N); s = f"seed {seed} round {k} ({how}): "
        if how == "try":
            say(pair.make, N, t / f"drape/out_{N}/kept/views", N); say(pair.answer, N, reply("worse"))
            if here() != new or lies("kept") != kept:
                bad.append(s + "(4) an experiment's answer moved files")
            continue
        for f in (t / f"drape/out_{N}/kept/views").glob("view_*.png"):      # the kept version was photographed otherwise once
            Image.fromarray(r.integers(0, 255, (110, 90, 3), np.uint8)).save(f)
        shutil.copyfile(t / f"drape/out_{N}/kept/viewer/{N}.html", t / "viewer/check.html")
        got = say(pair.compare, N)
        if list((t / "viewer").glob("_kept_*")):
            bad.append(s + "(2) the kept version's page is left in viewer/")
        if got == "ask":      # what the agent sees: both versions through the same camera
            side = json.loads((g.EV / f"pair_{N}_key.json").read_text())["new"][0]
            seen = np.asarray(Image.open(g.EV / f"pair/{N}/pair_1.png"))
            for page, where in ((N, side), ("check", {"left": "right", "right": "left"}[side])):
                (t / "check").mkdir(exist_ok=True)
                plain(page, t / "check")
                half = seen[:, :90] if where == "left" else seen[:, -90:]
                if (half != np.asarray(Image.open(t / "check/view_1.png"))).any():
                    bad.append(s + f"(2) the {'new' if page == N else 'kept'} version is not shown as its page looks now")
        if how == "alike":
            if got != "same" or here() != kept or lies("refused") != new or pair.entry(N) != size:
                bad.append(s + f"(2) pictures alike: {got}, the kept version back: {here() == kept}")
            continue
        if how == "anew":
            f = reply("worse"); made(new_look); new = here(); e = say(pair.answer, N, f)
            if not isinstance(e, SystemExit) or here() != new or lies("kept") != kept:
                bad.append(s + "(4) an answer about the garment before moved files")
            continue
        if how == "open":      # a file of the kept version held by another program: Windows lets nobody move its folder
            f = reply("better"); held = open(t / f"drape/out_{N}/kept/viewer/{N}.html", "rb")
            try:
                say(pair.answer, N, f)
            except OSError:
                pass
            held.close()
            if lies("kept") not in (kept, new) or not (t / f"drape/out_{N}/kept/views/view_6.png").exists():
                bad.append(s + f"(3) one file open, and the kept version has {len(lies('kept'))} files of {len(kept)}")
        elif how in ("torn", "torn back"):
            f = reply("better" if how == "torn" else "worse"); real, left = shutil.copy2, [int(r.integers(1, 12)) + (len(new) if how == "torn back" else 0)]
            def copy2(a, b):
                left[0] -= 1
                if not left[0]:
                    raise OSError("broken off")
                return real(a, b)
            shutil.copy2 = copy2
            try:
                say(pair.answer, N, f); bad.append(s + "(3) the copy was not broken off")
            except OSError:
                pass
            shutil.copy2 = real
            if lies("kept") != kept:
                bad.append(s + "(3) broken off, the kept version is not whole")
            if how == "torn back" and r.random() < 0.5:      # another command instead of the same answer
                say(pair.seed if r.random() < 0.5 else pair.compare, N)
                say(pair.answer, N, f); filed = [x["set"] for x in g.load(g.EV / "pairs.json") or []]
                if filed.count(json.loads(pathlib.Path(f).read_text())["set"]) != 1:
                    bad.append(s + "(3) broken off and finished by another command, the judge's answer is not filed")
                if here() != kept or lies("refused") != new or pair.entry(N) != size:
                    bad.append(s + f"(3) broken off on the way back, then another command: the kept version lies there: {here() == kept}")
                continue
        else:
            f = reply(how)
        e = say(pair.answer, N, f); won = how in ("better", "torn", "open"); kept, look, size = (new, new_look, new_size) if won else (kept, look, size)
        if here() != kept or lies("kept") != kept or not won and lies("refused") != new:
            bad.append(s + f"(2) on disk as it should be: {here() == kept}, kept: {lies('kept') == kept}, refused: {won or lies('refused') == new}, {e}")
        if pair.entry(N) != size:
            bad.append(s + "(3) the inventory says another version's size")
        if not won and (say(pair.compare, N) != "same" or here() != kept or lies("refused") != new):
            bad.append(s + "(3) asked again after the refusal, the refused one is gone")
    say(pair.back, N); was = lies("refused"); (t / f"products/{N}/chart.json").write_bytes(b"half made"); half = here(); e = say(pair.compare, N)      # stage 1 is done, the page is still the last garment's
    if not isinstance(e, SystemExit) or here() != half or lies("refused") != was:
        bad.append("(2) a half-made garment is compared and its files moved")
    say(pair.giveup, N)
    if here() != kept or lies("refused") != half:
        bad.append("(2) given up, the kept version does not lie there again")
    if not isinstance(say(pair.compare, "m_typo"), SystemExit):
        bad.append("(4) a garment that is nowhere is the kept version")
    made("look99"); g.put(g.EV / f"quality_{N}.json", {**g.load(g.EV / f"quality_{N}.json"), "code": "an older gate"})
    if not isinstance(say(pair.compare, N), SystemExit):
        bad.append("(4) a judge is asked about a garment whose answer cannot be filed")
    made("grey red"); say(pair.keep, N); made("grey green")
    if say(pair.compare, N) != "ask":
        bad.append("(3) red cloth against green of the same grey: nobody is asked")
# (5)
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t); shutil.copytree(HERE, t / "drape", ignore=lambda d, n: [x for x in n if not (x.endswith((".py", ".sh", ".json")) or x == "gpu")]); G5 = t / "drape/gpu"; [(G5 / d).mkdir() for d in ("results", "jobs")]; (G5 / "results/solver_rest_from_uv.tgz").write_bytes(b"s"); (G5 / f"jobs/{N}.npz").write_bytes(b"j"); (G5 / "jobs/other.npz").write_bytes(b"o"); pb.ROOT = t
    if FAULT == "anybody":
        real_m = re.fullmatch; pb.re = type("R", (), {"fullmatch": lambda *a: True})
    for b in ("runs/real_f3s", "runs/snap_female-3n", "runs/mt_male-2-sport", "runs/model/../real_f3s", "real_model", "runs/pose_f3", ""):
        if pb.bundle(N, b):
            bad.append(f"(5) a file to upload was made with the body {b!r}")
    has = set(zipfile.ZipFile(pb.bundle(N, "runs/model160t_s")).namelist()); sh = (G5 / "host.sh").read_text(encoding="utf-8"); need = set(re.findall(r"\$here/([\w.]+\.(?:py|tgz))", sh)) | {f"{N}.npz", "host.sh", "fabrics.json"}; todo = [f for f in need if f.endswith(".py")]
    while todo:
        f = todo.pop(); p = next((x / f for x in (G5, t / "drape") if (x / f).exists()), None)
        if p:
            need.add(f); todo += [w + ".py" for l in re.findall(r"(?:import|from)\s+([\w, ]+)", p.read_text(encoding="utf-8")) for w in re.findall(r"\w+", l) if w + ".py" not in need and any((x / (w + ".py")).exists() for x in (G5, t / "drape"))]
    (G5 / f"jobs/{N}.npz").unlink()
    try:
        pb.bundle(N, "runs/model160t_s"); bad.append("(5) a file to upload without the job")
    except FileNotFoundError:
        pass
    if set(zipfile.ZipFile(G5 / f"_up/{N}.zip").namelist()) != has:
        bad.append("(5) a file to upload broken off in the making took the whole one's place")
    if need - has or "other.npz" in has or any("/" in f for f in has):
        bad.append(f"(5) missing in the file for the GPU host: {sorted(need - has)}; {sorted(has)}")
    np.savez(G5 / f"jobs/{N}.npz", body=np.zeros(3))
    for held in (None, "said twice"):
        pb.remarks.before_gpu = lambda name, held=held: None if FAULT == "unheld" else held
        rep6 = type("Rep", (), {"said": [], "check": lambda self, *a: self.said.append(a)})()
        rep6.said = []
        made6 = pb.pack_again(rep6, N, "runs/model160t_s", "tee")
        there = (G5 / f"_up/{N}.zip").exists()
        if bool(made6) == bool(held) or there == bool(held) or bool(rep6.said) != bool(held):
            bad.append(f"(6) the judges hold up the GPU: {held}; a file to send: {there}, said {rep6.said}")
        said6 = pb.broken([{"name": "worn cloth taken over", "ok": False, "detail": "x"}] + [dict(zip(("name", "ok", "detail"), a)) for a in rep6.said], {})
        if said6[0] != ("upload" if held else "cloth"):
            bad.append(f"(6) held {held}, answered {said6}")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:8])); sys.exit(1 if bad else 0)
