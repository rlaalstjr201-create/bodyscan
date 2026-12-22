"""Property tests of gates.py on a made-up project in a temporary folder: with every piece of evidence in place a garment is
released and a commit let through; take away or spoil any one piece, in any order, and it is refused until that piece is back.
A pack for the blind judge is made only of the garment's own page as it is now, served as it is, all six views different, with the product's own flat photographs; a garment
turned down is not judged again as it is, nor after a change nobody can see, and it takes two judges, each asked once and each of them content.
A released garment's entry has its viewer link; a refused one has none. The quality file is made by the gate itself.
Run: python drape/test_gates.py [seed]     FAULT=<name of a spoiler>, pack, framed, judgesfixed, unframed, or a key of JUDGE makes gates.py blind to it: the test must fail"""
import sys, os, json, pathlib, subprocess, tempfile, importlib.util, contextlib, io, base64, re
import numpy as np
REPO = pathlib.Path(__file__).resolve().parents[1]; seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); rng = np.random.default_rng(seed); bad = []
src = (REPO / "gates.py").read_text(encoding="utf-8")
if FAULT == "remarks":      # what the judges say twice holds nobody up
    src = src.replace("if held := remarks().before_judges(name, EV):", "if held := False:")
if FAULT == "rootblind":      # the files beside gates.py are nobody's business again
    src = src.replace(' or s in called() or', ' or').replace('"garment_fit.py", "measure.py", ', '')
JUDGE = {"family": ('    if J.family(r["model"]) != want:', '    if False:'),      # a judge of either model taken
         "voidno": ("    if void and ok:", "    if void:"), "pictures": ('    if p.get("pictures") != pictures(name):', "    if False:"), "onefolder": ("    return BLIND / name / str(j)", "    return BLIND / name"),
         "briefshared": ("BRIEF.format(d=folder(name, j).as_posix(), id=i, j=j)", "BRIEF.format(d=(BLIND / name).as_posix(), id=i, j=j)"),
         "anyfolder": ('lambda j: BRIEF.format(d=folder(name, j).as_posix(), id=p.get("id"), j=j)', 'lambda j: BRIEF.format(d=folder(name, "j8").as_posix(), id=p.get("id"), j=j)'),
         "reprint": ('BRIEF.format(d=folder(name, j).as_posix(), id=last["id"], j=j)', 'BRIEF.format(d=(BLIND / name).as_posix(), id=last["id"], j=j)'),
         "allfiles": ('d.glob("*/*") if f.is_file() and f.name.split("_")[0] in ("worn", "flat", "view")', 'd.rglob("*") if f.is_file()'),
         "nameonly": ('        h.update(f.relative_to(d).as_posix().encode() + b"\\0")', "        h.update(f.name.encode())"),
         "wornmatch": ('a.get("worn") == now.get("worn") and ', ''), "wornpack": ('(("worn", worn), ', '(("worn", []), '),
         "twomodels": ('{record().family(a["model"]) for a in mine} != set(record().FAMILIES)', 'False'),
         "byhand": ('    if photos:      # chosen', '    if False:      # chosen')}
if FAULT in JUDGE:
    assert src.count(JUDGE[FAULT][0]) == 1, FAULT
    src = src.replace(*JUDGE[FAULT])
tmp = pathlib.Path(tempfile.mkdtemp()); (tmp / "g").mkdir(); (tmp / "g/gates.py").write_text(src, encoding="utf-8"); spec = importlib.util.spec_from_file_location("gates_t", tmp / "g/gates.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g); g.ROOT = tmp; g.EV = tmp / "evidence"; N = "m1"
g.HOME, g.BLIND = tmp / "home", tmp / "blind"; by_record = g.verdict
MEMO = "- [the garden](garden.md) — water the plants twice a week, never on Sundays"      # a line of the notes
MODEL = {"j8": "claude-opus-5-5", "j9": "claude-sonnet-5-5", "j5": "claude-opus-5-5"}


def heard(v, model=None, extra="", brief=None):
    """the record a judge leaves (Claude Code's .jsonl): its brief, what a tool gave it, its answer"""
    i = g.load(g.EV / f"blind_{N}_pack.json").get("id")
    rows = [{"type": "user", "message": {"role": "user", "content": brief or g.BRIEF.format(d=g.folder(N, v.get("judge")).as_posix(), id=i, j=v.get("judge"))}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": "a picture " + extra}]}]}},
            {"type": "assistant", "message": {"model": model or MODEL.get(v.get("judge"), "claude-opus-5-5"),
                                              "content": [{"type": "text", "text": json.dumps(v)}]}}]
    f = tmp / "record.jsonl"
    f.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return f


g.verdict = lambda n, f: by_record(n, heard(json.loads(pathlib.Path(f).read_text())))      # the answers below, each in a record of its own
git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *a], cwd=tmp, capture_output=True, text=True, check=True)


def call(f, *a):
    with contextlib.redirect_stdout(io.StringIO()) as o:
        try:
            r = f(*a)
        except SystemExit as e:
            r = False; print(e)
    return r, o.getvalue()


for c in g.CODE + ["drape/test_a.py"]:
    p = tmp / c; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("# " + c + "\n", encoding="utf-8")
(tmp / "drape/product_build.py").write_text("import helper_a\n# python drape/helper_c.py\n"); (tmp / "drape/helper_a.py").write_text("from helper_b import x\nimport helper_r as R\n"); (tmp / "helper_r.py").write_text("x = 1\n"); [(tmp / f"drape/{k}").write_text("x = 1\n") for k in ("helper_b.py", "helper_c.py", "lone.py", "lone.sh", "gpu/lone.py")]
(tmp / "drape/print_check.py").write_text("import sys, json, os\nok = not os.path.exists('print_bad')\njson.dump({'pass': ok, 'sides': {}}, open(sys.argv[3], 'w')); sys.exit(0 if ok else 1)\n")      # gates.quality runs it after the quality gate
(tmp / "drape/quality_gate.py").write_text("import sys, json\nj = sys.argv[sys.argv.index('--json') + 1]; ok = open(sys.argv[2], 'rb').read() != b'bad'\njson.dump({'pass': ok, 'checks': {}}, open(j, 'w')); sys.exit(0 if ok else 1)\n")
for p in g.garment_files(N):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"cloth")
(tmp / f"products/{N}/worn.json").write_text('{"worn": [], "_none": "a made-up product: nobody has worn it"}')
M = g.HOME / ".claude/projects" / g.record().key(tmp) / "memory"
M.mkdir(parents=True)
(M / "MEMORY.md").write_text(MEMO + "\n", encoding="utf-8")
(tmp / f"products/{N}/flat_points.json").write_text('{"front": "src\\\\f.png", "back": "src/b.png"}'); (tmp / f"products/{N}/src").mkdir(); from PIL import Image; [Image.new("RGB", (9, 9), c).save(tmp / f"products/{N}/src/{k}.png") for k, c in (("f", "red"), ("b", "blue"))]; (tmp / "viewer").mkdir(); PAGE = tmp / f"viewer/{N}.html"; DR = g.garment_files(N)[0]; (tmp / ".gitignore").write_text("g\nevidence\nviewer\ndrape/out_*\ninventory.json\n"); git("init", "-q"); git("add", "-A"); git("commit", "-qm", "0")


paint = lambda text="page": PAGE.write_text(f"{text}\n<!-- garment {g.sha(g.garment_files(N))} -->\n")      # as export_viewer.py writes it
pg = lambda text="page": (paint(text), call(g.page, N))


def newpack(i="p1"):
    for j in ("j8", "j9", "j5"):
        g.folder(N, j).mkdir(parents=True, exist_ok=True)
        (g.folder(N, j) / "view_1.png").write_bytes(b"what the judge opens")
    g.put(g.EV / f"blind_{N}_pack.json", {"garment": g.sha(g.garment_files(N)), "page": g.sha([PAGE]), "worn": "none", "id": i,
                                          "judges": ["j8", "j9", "j5"], "models": ["opus", "sonnet", "opus"], "pictures": g.pictures(N)})
    (g.EV / f"verdict_{N}.json").unlink(missing_ok=True)


def judged():
    for k in (8, 9):
        (tmp / "v.json").write_text(json.dumps({"pack": "p1", "judge": f"j{k}", "faults": [], "looks_like_real_cloth": k, "would_you_show_it_to_a_customer": True})); call(g.verdict, N, tmp / "v.json")


def full():
    """all the evidence, made anew for what is on disk"""
    h = g.sha(g.code_files()); paint(); g.put(g.EV / "tests.json", {"code": h, "tests": {"a": {"ok": True}}}); g.put(g.EV / "review.json", {"code": h, "reviewers": ["a", "b"], "findings": [{"title": "t", "fixed": True}]})
    (tmp / "gpu.txt").write_text("".join(f"EVIDENCE {g.gpu_sha()} {r}\n" for r in g.GPU_RUNS)); call(g.gpu, tmp / "gpu.txt"); call(g.quality, N, "body"); pg(); newpack()
    judged()


def again(more):
    """the second answer taken back and this one filed in its place"""
    edit(f"verdict_{N}.json", lambda d: d["answers"].pop()); (tmp / "v4.json").write_text(json.dumps({"pack": "p1", "faults": [], "looks_like_real_cloth": 9, "would_you_show_it_to_a_customer": True, **more})); call(g.verdict, N, tmp / "v4.json")


def second(v, **k):
    """the second answer taken back and this record filed in its place"""
    edit(f"verdict_{N}.json", lambda d: d["answers"].pop())
    call(by_record, N, heard({"pack": "p1", "faults": [], "looks_like_real_cloth": 9, "would_you_show_it_to_a_customer": True, **v}, **k))


def picked(*files, why=None):
    """worn.json naming these photos of the product (made if missing)"""
    for f in files:
        q = tmp / f"products/{N}/{f}"
        q.parent.mkdir(parents=True, exist_ok=True)
        q.exists() or Image.new("RGB", (9, 9), (sum(map(ord, f)) % 255, 90, 30)).save(q)
    (tmp / f"products/{N}/worn.json").write_text(json.dumps({"worn": list(files), **({"_none": why} if why is not None else {})}))


def edit(name, f):
    p = g.EV / name; d = g.load(p); f(d); g.put(p, d)


def gpunow():
    (tmp / "gpu.txt").write_text("".join(f"EVIDENCE {g.gpu_sha()} {r}\n" for r in g.GPU_RUNS)); return tmp / "gpu.txt"


code = lambda: (tmp / str(rng.choice([c for c in g.CODE if c != "drape/fit.sh"]))).open("a").write("x = 1\n")      # not fit.sh: state() writes it anew
SPOIL = {     # name: (how, does it also stop a commit of pipeline code)
    "tests gone": (lambda: (g.EV / "tests.json").unlink(), True), "test failing": (lambda: edit("tests.json", lambda d: d["tests"]["a"].update(ok=False)), True), "review gone": (lambda: (g.EV / "review.json").unlink(), True),
    "finding open": (lambda: edit("review.json", lambda d: d["findings"][0].update(fixed=False)), True), "a limit not in the log": (lambda: edit("review.json", lambda d: d["findings"][0].update(fixed=False, limit="a known limit nobody wrote down")), True),"gpu run missing": (lambda: edit("gpu.json", lambda d: d["runs"].pop(int(rng.integers(len(d["runs"]))))), True),
    "gpu test failed too": (lambda: edit("gpu.json", lambda d: d["runs"].append("test 2 none FAIL")), True), "a planted fault not caught": (lambda: edit("gpu.json", lambda d: d["runs"].append(f"test 2 {['bend', 'stretch', 'rest'][int(rng.integers(3))]} PASS")), True), "code changed": (code, True), "script called by the build changed": (lambda: (tmp / f"drape/helper_{'abc'[int(rng.integers(3))]}.py").open("a").write("y = 2\n"), True), "script nothing names changed": (lambda: (tmp / f"drape/{['lone.py', 'lone.sh', 'gpu/lone.py'][int(rng.integers(3))]}").open("a").write("y = 2\n"), True), "a script in the root that the build imports changed": (lambda: (tmp / "helper_r.py").open("a").write("y = 2\n"), True), "new test file": (lambda: (tmp / "drape/test_new.py").write_text("1"), True),
    "quality gone": (lambda: (g.EV / f"quality_{N}.json").unlink(), False), "print measured out of place": (lambda: ((tmp / "print_bad").write_text("1"), call(g.quality, N, "body"), (tmp / "print_bad").unlink(), pg(), newpack(), judged()), False), "quality failed": (lambda: (DR.write_bytes(b"bad"), call(g.quality, N, "body"), pg(), newpack(), judged()), False),
    "quality of the cloth before": (lambda: (DR.write_bytes(b"cloth2"), pg(), newpack(), judged()), False),
    "verdict on the cloth before": (lambda: (DR.write_bytes(b"cloth3"), call(g.quality, N, "body"), pg()), False), "old answer for a new cloth": (lambda: (DR.write_bytes(b"cloth4"), call(g.quality, N, "body"), pg(), newpack("p2"), judged()), False), "measured fabrics changed after the check": (lambda: ((tmp / "drape/fabrics.json").write_text("other"), [g.put(g.EV / f, dict(g.load(g.EV / f), code=g.sha(g.code_files()))) for f in ("tests.json", "review.json")], call(g.gpu, gpunow())), False), "judge says no": (lambda: ((tmp / "v2.json").write_text(json.dumps({"pack": "p1", "judge": "j5", "faults": [{"what": "torn", "serious": True}], "looks_like_real_cloth": 9, "would_you_show_it_to_a_customer": True})), call(g.verdict, N, tmp / "v2.json")), False),
    "judge finds it unlike cloth": (lambda: ((tmp / "v3.json").write_text(json.dumps({"pack": "p1", "judge": "j5", "faults": [], "looks_like_real_cloth": 5, "would_you_show_it_to_a_customer": True})), call(g.verdict, N, tmp / "v3.json")), False),
    "one judge twice": (lambda: again({"judge": "j8", "note": "once more"}), False), "a judge nobody asked": (lambda: again({"judge": "j7"}), False), "a judge without a name": (lambda: again({}), False), "the word false for a yes": (lambda: again({"judge": "j9", "would_you_show_it_to_a_customer": "false"}), False),
    "one judge only": (lambda: edit(f"verdict_{N}.json", lambda d: d["answers"].pop()), False), "first judge said no": (lambda: edit(f"verdict_{N}.json", lambda d: d["answers"][0].update(ok=False)), False), "judged on another page": (lambda: (pg("page2")), False),
    "page changed": (lambda: PAGE.write_text("another"), False), "another garment's page filed for this one": (lambda: (PAGE.write_text("page\n<!-- garment 0123456789abcdef -->\n"), call(g.page, N), newpack(), judged()), False), "a page without a mark filed": (lambda: (PAGE.write_text("page"), call(g.page, N), newpack(), judged()), False), "refusal taken out of the file": (lambda: ((tmp / "v7.json").write_text(json.dumps({"pack": "p1", "judge": "j5", "faults": [], "looks_like_real_cloth": 4, "would_you_show_it_to_a_customer": False})), call(g.verdict, N, tmp / "v7.json"), edit(f"verdict_{N}.json", lambda d: d["answers"].pop())), False), "page gone": (lambda: PAGE.unlink(), False), "texture gone": (lambda: (DR.parent / "flat/tex.png").unlink(), False),
    "a judge who had the notes": (lambda: second({"judge": "j9"}, extra=MEMO), False),
    "two opus judges": (lambda: second({"judge": "j9"}, model="claude-opus-5-5"), False),
    "a record that starts with another brief": (lambda: second({"judge": "j9"}, brief="Look at these pictures and say what you like."), False),
    "a brief naming the other judge's folder": (lambda: second({"judge": "j9"}, brief=g.BRIEF.format(d=g.folder(N, "j8").as_posix(), id="p1", j="j9")), False),
    "worn photos picked after the judging": (lambda: picked("src/w1.png"), False),
    "worn photos list gone": (lambda: (tmp / f"products/{N}/worn.json").unlink(), False),
    "the model of an answer changed in the file": (lambda: edit(f"verdict_{N}.json", lambda d: d["answers"][-1].update(model="claude-opus-5-5")), False),
    "answers from before the record was read": (lambda: edit(f"verdict_{N}.json", lambda d: [a.pop("model") for a in d["answers"]]), False),
    "pattern mesh changed": (lambda: (DR.parent / "box_mesh.npz").write_bytes(b"other"), False), "fabric record changed": (lambda: (DR.parent / "fabric_used.json").write_bytes(b"other"), False)}


def state(what, ok_release, ok_commit):
    r, o = call(g.release, N); e = g.load(tmp / "inventory.json")[N]; (tmp / "drape/fit.sh").write_text("# staged\n"); git("add", "-A")
    if r != ok_release or (e["status"] == "ok") != ok_release or ("viewer" in e) != ok_release:
        bad.append(f"seed {seed} {what}: release gave {e['status']}, viewer link {'there' if 'viewer' in e else 'not there'}")
    c, o = call(g.commit)
    if c != ok_commit:
        bad.append(f"seed {seed} {what}: commit {'let through' if c else 'refused: ' + o[:200]}")


reset = lambda: (git("reset", "-q", "--hard"), git("clean", "-qfd"), [p.unlink() for p in g.EV.glob("*") if p.is_file()], [p.write_bytes(b"cloth") for p in g.garment_files(N)], (tmp / "drape/fit.sh").write_text("# staged\n"), full())
reset(); state("all evidence", True, True)
for k in rng.permutation(list(SPOIL)):
    reset(); how, stops = SPOIL[k]
    if FAULT != k:                                    # with FAULT the gate sees nothing wrong
        how()
    state(k, False, not stops)
for line, ok in (("- 알려진 한계 (t): a tonal print only in the photo passes\n", True),      # the user kept it, written in the log
                 ("- an unrelated line: a tonal print only in the photo passes\n", False)):      # the same words under another line
    reset(); (tmp / "drape/LOG.md").write_text(line, encoding="utf-8")
    edit("review.json", lambda d: d["findings"][0].update(fixed=False, limit="a tonal print only in the photo passes"))
    (tmp / "drape/fit.sh").write_text("# staged\n"); git("add", "-A")
    c, o = call(g.commit)
    if c != ok:
        bad.append(f"a finding with the log line {line.strip()!r}: commit {'let through' if c else 'refused: ' + o[:200]}")
reset(); git("add", "-A"); (tmp / g.CODE[0]).write_text("# on disk only\n"); full(); c, o = call(g.commit)
if c or "not staged" not in o:
    bad.append("a commit of other code than the tested one was let through")
for gone, new in (("drape/helper_a.py", False), ("drape/new_step.py", True)):      # staged, then deleted from disk: nobody tested it
    reset(); (tmp / gone).write_text("# never tested\n"); git("add", "-A"); (tmp / gone).unlink(); full()
    if call(g.commit)[0]:
        bad.append(f"{'new' if new else 'changed'} code staged and then deleted from disk was let through")
git("reset", "-q", "--hard"); git("clean", "-qfd"); git("mv", "drape/helper_b.py", "notes_b.txt"); [p.unlink() for p in g.EV.glob("*.json")]
if call(g.commit)[0]:
    bad.append("pipeline code renamed away got past the commit gate")
for f in ("helper_r.py", "garment_fit.py"):      # staged alone, without anything of drape/
    git("reset", "-q", "--hard"); (tmp / f).write_text("x = 3\n"); git("add", "-A"); [p.unlink() for p in g.EV.glob("*.json")]
    if call(g.commit)[0]:
        bad.append(f"{f}, in the root and part of the build, was let through alone and untested")
for qp in ("true", "false"):      # a Korean name: git quotes it or not (core.quotepath); the gate must know the file either way and let a Korean note through
    git("reset", "-q", "--hard"); git("config", "core.quotepath", qp); k_ = tmp / "drape/옷 본.py"; k_.write_text("x = 4\n"); git("add", "-A"); [p.unlink() for p in g.EV.glob("*.json")]
    if call(g.commit)[0]:
        bad.append(f"new pipeline code with a Korean name got past the commit gate (quotepath {qp})")
    git("reset", "-q", "--hard"); (tmp / "기록 2.md").write_text("n"); git("add", "-A")
    if not call(g.commit)[0]:
        bad.append(f"a note with a Korean name was refused (quotepath {qp})")
git("config", "--unset", "core.quotepath")
git("reset", "-q", "--hard"); (tmp / "notes.md").write_text("n"); git("add", "-A"); [p.unlink() for p in g.EV.glob("*.json")]
if not call(g.commit)[0]:
    bad.append("a commit without pipeline code was refused")
own = g.garment_files(N); other = [pathlib.Path(str(p).replace(N, "m2")) for p in own]; m = (lambda n, u: f"<!-- garment {g.sha(g.garment_files(n))} -->") if FAULT == "byname" else g.mark      # the mark: every file of this garment, none of another's, at least one
if not m(N, [own[0], own[3], own[5]]) or any(m(N, u) for u in ([other[0], other[3], other[5]], [own[0], other[3], own[5]], [other[0], own[3], own[5]], [own[0], own[3], own[5], other[0]], [own[0]], [])):
    bad.append("the mark of this garment was put on a page drawn from another's files, or not on its own")
# the pack: the viewer server and the browser are played
import urllib.request
keep, keep_run = urllib.request.urlopen, subprocess.run


SENT = {}      # {picture: the address the browser was sent to for it}


def packed(served=None, same=(), dead=(), moved=0.0, fresh=True, photos=()):
    """(pack made?, what it said) with the server giving `served` (None: the file itself); views `same` show one picture, `dead` none; a share `moved` of their points looks otherwise"""
    def shot(cmd, **k):
        f = pathlib.Path(next(c for c in cmd if c.startswith("--screenshot="))[13:]); SENT[f] = cmd[-1]; n = int(f.stem[-1]); a = np.full((1100, 900), 60 if n in same else 60 + 10 * n, np.uint8); a[:500] += 0 if re.search(r"#t=0,(1.12|1.25),0", cmd[-1]) else 40; a[:int(1100 * moved)] += 40; Image.fromarray(a).save(f) if n not in dead else None
    (g.EV / f"blind_{N}_pack.json").unlink(missing_ok=True) if fresh else None; urllib.request.urlopen = lambda u: io.BytesIO(PAGE.read_bytes() if served is None else served); subprocess.run = shot
    try:
        o = call(g.pack, N, list(photos))[1]
    finally:
        urllib.request.urlopen, subprocess.run = keep, keep_run
    return (g.EV / f"blind_{N}_pack.json").exists(), o


two = sorted(int(x) + 1 for x in rng.permutation(6)[:2]); PACKS = {"as it is": ({}, None, True), "page of the garment before": ({}, lambda: DR.write_bytes(b"cloth5"), False), "page changed by hand": ({}, lambda: PAGE.write_text("other"), False), "judged not to be shown": ({}, lambda: edit(f"verdict_{N}.json", lambda d: d["answers"][0].update(ok=False)), False), "only the back photograph": ({}, lambda: (tmp / f"products/{N}/flat_points.json").write_text('{"back": "src/b.png"}'), False), "the front photograph twice": ({}, lambda: (tmp / f"products/{N}/src/b.png").write_bytes((tmp / f"products/{N}/src/f.png").read_bytes()), False), "no flat photograph": ({}, lambda: (tmp / f"products/{N}/flat_points.json").unlink(), False), "page never filed": ({}, lambda: (g.EV / f"page_{N}.json").unlink(), False),
    "server gives another page": ({"served": b"old page"}, None, False), f"views {two} are one picture": ({"same": two}, None, False), f"view {two[0]} missing": ({"dead": two[:1]}, None, False)}
PACKS.update({"worn photos never picked": ({}, lambda: (tmp / f"products/{N}/worn.json").unlink(), False),
              "a flat photo as the worn one": ({}, lambda: picked("src/b.png"), False),
              "no worn photo and no reason": ({}, lambda: picked(why=""), False),
              "a worn photo of another product": ({}, lambda: picked("../m2/w.png"), False),
              "worn photos picked": ({}, lambda: picked("src/w1.png", "src/w2.png"), True)})
for k, (a, how, want) in PACKS.items():
    reset(); how() if how and FAULT != "pack" else None; got, o = packed(**(a if FAULT != "pack" else {}))
    if got != want or got and not (g.load(g.EV / f"blind_{N}_pack.json")["id"] in o and g.load(g.EV / f"blind_{N}_pack.json")["garment"] == g.sha(g.garment_files(N))):
        bad.append(f"seed {seed} pack, {k}: {'made' if got else 'refused'}: {o[:120]}")
reset(); picked("src/w1.png", "src/w2.png"); WO = packed()[1]
W, WI = g.load(g.EV / f"blind_{N}_pack.json").get("judges", []), g.load(g.EV / f"blind_{N}_pack.json").get("id")
if any(g.BRIEF.format(d=g.folder(N, j).as_posix(), id=WI, j=j) not in WO for j in W) or WO.count(g.folder(N, W[0]).as_posix()) != 2:
    bad.append("a printed brief does not send its judge to that judge's own folder")
if len({g.folder(N, j) for j in W}) != 2:
    bad.append("the two judges were given one folder: what one notes about it reaches the other")
if any(sorted(x.name for x in g.folder(N, j).glob("*")) != ["flat_1.jpg", "flat_2.jpg", *[f"view_{k}.png" for k in range(1, 7)], "worn_1.jpg", "worn_2.jpg"] for j in W) or g.load(g.EV / f"blind_{N}_pack.json").get("worn") in (None, "none"):
    bad.append("the worn photos picked were not put in the pack")
reset()
if packed(photos=[tmp / f"products/{N}/src/f.png"])[0]:
    bad.append("worn photos given by hand were taken")
reset(); edit(f"verdict_{N}.json", lambda d: d["answers"].pop())
if "was to be sonnet" not in call(by_record, N, heard({"pack": "p1", "judge": "j9", "faults": [], "looks_like_real_cloth": 9,
                                                       "would_you_show_it_to_a_customer": True}, model="claude-opus-5-5"))[1]:
    bad.append("the sonnet judge's answer was taken from an opus record")
reset(); edit(f"verdict_{N}.json", lambda d: d["answers"].pop())
call(by_record, N, heard({"pack": "p1", "judge": "j9", "faults": [], "looks_like_real_cloth": 2, "would_you_show_it_to_a_customer": False}, extra=MEMO))
if not any(a["answer"]["judge"] == "j9" and not a["ok"] for a in g.load(g.EV / f"verdict_{N}.json")["answers"]):
    bad.append("a judge who had the notes said no, and the no was dropped: the judge could be asked again until it said yes")
reset(); edit(f"verdict_{N}.json", lambda d: d["answers"].pop()); (g.folder(N, "j8") / "worn_1.jpg").write_bytes(b"another photo")
if "not those packed" not in call(by_record, N, heard({"pack": "p1", "judge": "j9", "faults": [], "looks_like_real_cloth": 9,
                                                         "would_you_show_it_to_a_customer": True}))[1]:
    bad.append("an answer was taken after the pack's pictures were changed")
call(by_record, N, heard({"pack": "p1", "judge": "j9", "faults": [], "looks_like_real_cloth": 2, "would_you_show_it_to_a_customer": False}))
if not any(a["answer"]["judge"] == "j9" and not a["ok"] for a in g.load(g.EV / f"verdict_{N}.json")["answers"]):
    bad.append("a no given after the pack's pictures changed was dropped")
yes9 = lambda: call(by_record, N, heard({"pack": "p1", "judge": "j9", "faults": [], "looks_like_real_cloth": 9, "would_you_show_it_to_a_customer": True}))[1]
reset(); edit(f"verdict_{N}.json", lambda d: d["answers"].pop()); (g.folder(N, "j9") / ".claude").mkdir(); (g.folder(N, "j9") / ".claude/settings.local.json").write_text("{}")
if "not those packed" in yes9():
    bad.append("a judge's session wrote its settings in its folder, and its answer was voided as if the pictures had changed")
reset(); edit(f"verdict_{N}.json", lambda d: d["answers"].pop()); (g.BLIND / N / "jx").mkdir(); (g.folder(N, "j8") / "view_1.png").rename(g.BLIND / N / "jx/view_1.png")
if "not those packed" not in yes9():
    bad.append("a picture moved from one judge's folder to another was not seen")
# asked again: the same briefs while someone has not answered; after a refusal only for a garment that looks otherwise
no = lambda j: ((tmp / "v5.json").write_text(json.dumps({"pack": g.load(g.EV / f"blind_{N}_pack.json")["id"], "judge": j, "faults": [], "looks_like_real_cloth": 3, "would_you_show_it_to_a_customer": False})), call(g.verdict, N, tmp / "v5.json"))
reset(); packed(); P1 = g.load(g.EV / f"blind_{N}_pack.json"); o = packed(fresh=False)[1]; P2 = g.load(g.EV / f"blind_{N}_pack.json")
if P1 != P2 or any(g.BRIEF.format(d=g.folder(N, j).as_posix(), id=P1["id"], j=j) not in o for j in P1["judges"]):
    bad.append("a pack not answered yet was replaced by a new one")
no(P1["judges"][0]); pg("page ")
for moved, want in ((0.0, False), (float(rng.uniform(0.05, 0.6)), True)):
    i0 = g.load(g.EV / f"blind_{N}_pack.json")["id"]; o = packed(moved=moved, fresh=False)[1]; got = g.load(g.EV / f"blind_{N}_pack.json")["id"] != i0
    if got != want and FAULT != "seen":
        bad.append(f"seed {seed} refused, then {100 * moved:.0f} % of the pictures changed: {'asked again' if got else 'not asked: ' + o[:100]}")
# refused, and then the page is of a taller figure's frame: the camera has moved, the garment is the same
reset(); packed(); no(g.load(g.EV / f"blind_{N}_pack.json")["judges"][0]); i0 = g.load(g.EV / f"blind_{N}_pack.json")["id"]
FIGURE = "const DATA = " + json.dumps([{"name": "몸", "V": base64.b64encode(np.array([[0, 0, 0], [0.3, 1.82, 0.1]], "<f4").tobytes()).decode()}]) + ";"
if FAULT == "framed":      # the look is taken from the judges' own pictures
    g.shots = lambda page, d, fixed=False, real=g.shots: real(page, d)
pg(FIGURE)
if g.load(g.EV / f"blind_{N}_pack.json")["id"] != i0 or "looks as it did" not in packed(fresh=False)[1]:
    bad.append("a refused garment got new judges when only the camera moved")
if FAULT == "framed":
    g.shots = g.shots.__defaults__[1]
# the judges' own pictures are framed by the figure's height
if FAULT == "judgesfixed":
    g.shots = lambda page, d, fixed=False, real=g.shots: real(page, d, True)
if FAULT == "unframed":
    g.frame = lambda: type("F", (), {"views": staticmethod(lambda html, views: views)})
reset(); pg(FIGURE); packed()
PK = g.load(g.EV / f"blind_{N}_pack.json")
AT = SENT.get(g.folder(N, PK["judges"][0]) / "view_1.png", "") if PK else ""
if not re.search(r"#t=0,1\.27\d*,0", AT):
    bad.append(f"a figure of 1.82 m is put before the judges through the camera of one of 1.6 m: {AT[-60:]}")
if FAULT == "judgesfixed":
    g.shots = g.shots.__defaults__[1]
# an answer nobody filed: the garment, changed by a blank, is not put before new judges
for n, filed in (("one judge has answered yes, the other not yet", 1), ("nobody has answered", 0)):
    reset(); [p.unlink() for p in g.EV.glob("*verdict*")]; packed(); P1 = g.load(g.EV / f"blind_{N}_pack.json"); ((tmp / "v6.json").write_text(json.dumps({"pack": P1["id"], "judge": P1["judges"][0], "faults": [], "looks_like_real_cloth": 9, "would_you_show_it_to_a_customer": True})), call(g.verdict, N, tmp / "v6.json")) if filed else None
    pg("page  ")
    for moved, want in ((0.0, False), (float(rng.uniform(0.05, 0.6)), True)):
        o = packed(moved=moved, fresh=False)[1]; got = g.load(g.EV / f"blind_{N}_pack.json")["id"] != P1["id"]
        if got != want and FAULT != "unfiled":
            bad.append(f"seed {seed} {n}, then {100 * moved:.0f} % of the pictures changed: {'new judges asked' if got else 'not asked: ' + o[:100]}")
# the same serious remark in two judgings: nobody is asked a third time until its cause has been measured (user, 2026-12-16)
reset()
fault = {"where": "both sleeves", "what": "The sleeves balloon outward.", "serious": True}
told = lambda p, j, f: {"pack": p, "ok": not f, "answer": {"judge": j, "faults": f}}
edit(f"verdict_{N}.json", lambda d: d.update(answers=[told(p, j, [fault]) for p in ("a1", "a2") for j in ("x", "y")]))
held, o = packed()
if held or "swollen sleeve" not in o:
    bad.append(f"two judgings said the sleeves swell, no cause was measured, and the pack was {'made' if held else 'refused for another reason: ' + o[:100]}")
g.remarks().cause(N, "swollen sleeve", "width under the arm", 16.6, 24.6, 16.7, ev=g.EV)
if not packed()[0]:
    bad.append("the cause was measured and the pack still refused")
reset(); (tmp / "r.json").write_text(json.dumps({"code": "0" * 16, "reviewers": ["a", "b"], "findings": []}))
try:
    old = sys.argv; sys.argv = ["gates.py", "review", str(tmp / "r.json")]; s = (REPO / "gates.py").read_text(encoding="utf-8").replace("pathlib.Path(__file__).resolve().parent;", f"pathlib.Path({str(tmp)!r});"); exec(compile(s, "gates", "exec"), {"__name__": "__main__", "__file__": "x"})
    bad.append("a review of other code was filed")
except AssertionError:
    pass
except SystemExit as e:
    bad.append("a review of other code was filed") if not e.code else None
finally:
    sys.argv = old
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:8])); sys.exit(1 if bad else 0)
