"""What has to be true before code is committed or a garment is shown. Run by the git pre-commit hook and by
product_build, so that nothing here depends on anyone remembering it (user, 2026-12-12: "put it in the system so it is
not forgotten"). Evidence is tied to a hash of what it was made for: change the code or the garment and it is void.

  python gates.py tests                     run every test in TESTS on the current code, write evidence/tests.json
  python gates.py gpu <output.txt>          file the cloth solver's tests, run on the GPU host (drape/HARNESS.md): the EVIDENCE lines
                                            of ppf_tests.py. Needed: test 0 and test 1 PASS, and test 0 FAIL with each planted fault
  python gates.py review                    print the hash of the code as it is, to give to the reviewers
  python gates.py review <report.json>      file an outside code review: {"code": that hash, "reviewers": [...], "findings": [{"title", "proved_by",
                                            "fixed", "limit"}]}. Fixes change the hash: the reviewers look at the fixed code again.
                                            An unfixed finding passes only with "limit" and the line '알려진 한계 (<title>): <limit>' in drape/LOG.md
  python gates.py quality <name> <body>     run drape/quality_gate.py on the garment as it is now and file the outcome
  python gates.py page <name>               file that viewer/<name>.html was just made of this garment (product_build)
  python gates.py pack <name>               make the blind review pack of a garment: ~/bodyscan_judge/<name>/<judge>/ (unlabelled
                                            pictures only, outside the repository: its CLAUDE.md came with any file opened in
                                            it) with the worn photos of products/<name>/worn.json, and print two briefs, one
                                            for an opus and one for a sonnet judge, word for word. A judge is a fresh session
                                            whose working folder is its own pack folder, so that it has none of the project's notes
                                            (refused while a remark made twice has no measured cause: drape/remarks.py)
  python gates.py verdict <name> <record>   file that judge's answer from its own conversation record (.jsonl), which must
                                            start with its brief, hold none of the notes and show one model (JUDGING.md)
  python gates.py release <name>            the garment's inventory status: "ok" only with every gate met
  python gates.py commit                    (pre-commit hook) refuse staged pipeline code without tests and review"""
import sys, os, re, json, hashlib, subprocess, time, pathlib, shutil, secrets, zlib, base64

SAME = 0.002      # share of the six pictures' points that must differ from a refused pack's before new judges are asked
ROOT = pathlib.Path(__file__).resolve().parent; EV = ROOT / "evidence"
HOME = pathlib.Path.home(); BLIND = HOME / "bodyscan_judge"      # where the notes live; the packs, outside the repository
CODE = ["garment_fit.py", "measure.py", "drape/gpu/build_solver.py", "drape/gpu/ppf_cloth.py", "drape/gpu/ppf_garment.py", "drape/gpu/garment_steps.py", "drape/gpu/ppf_tests.py", "drape/gpu/pack_job.py", "drape/gpu/wrap_sleeve.py", "drape/gpu/import_result.py", "drape/gpu/fetch_result.py", "drape/gpu/gate_stamp.py", "drape/quality_gate.py", "gates.py", "drape/make_tee.py", "drape/prep_tee_box.py", "drape/export_viewer.py", "drape/fit.sh", "drape/flat_texture.py", "drape/sleeve_shape.py", "drape/remarks.py", "drape/pattern_outline.py", "drape/armhole_seam.py", "drape/rib_shape.py", "drape/product_build.py", "drape/prep_panels_lib.py", "drape/fabrics.json"]
TESTS = ["test_worn_colour.py 0", "test_worn_colour.py 1", "test_soft_armpit.py 0", "test_soft_armpit.py 1", "test_short_sleeve.py 0", "test_short_sleeve.py 1", "test_cut_tee.py 0", "test_cut_tee.py 1", "gpu/test_creased.py 0", "gpu/test_ppf_crumple.py 0", "gpu/test_ppf_crumple.py 1", "test_model_body.py 0", "test_model_body.py 1", "test_pose_set.py 0", "test_pose_set.py 1", "gpu/test_garment_steps.py 0", "gpu/test_garment_steps.py 1", "gpu/test_wrap_sleeve.py 0", "gpu/test_wrap_sleeve.py 1", "gpu/test_import_result.py 0", "gpu/test_import_result.py 1", "gpu/test_fetch_result.py", "gpu/test_gate_stamp.py", "gpu/test_gpu_budget.py 0", "gpu/test_gpu_budget.py 1", "gpu/test_rest_on.py 0", "gpu/test_rest_on.py 1", "test_gates.py", "test_remarks.py", "test_remarks.py 1", "test_pattern_outline.py", "test_pattern_outline.py 1", "test_armhole_seam.py", "test_armhole_seam.py 1", "test_rib_shape.py", "test_quality_gate.py", "test_quality_gate.py 1", "test_gate_program.py", "test_gate_program.py 1", "test_garment_box.py", "test_garment_box.py 1", "test_flat_photos.py", "test_cutout.py", "test_cutout.py 1", "test_claude_read.py", "test_claude_read.py 1", "test_rib_detect.py", "test_rib_detect.py 1", "test_photo_sizes.py", "test_landmarks.py", "test_tee_length.py", "test_back_place.py 0", "test_back_place.py 7", "test_back_neck.py 0", "test_back_neck.py 1", "test_make_garment.py 0", "test_make_garment.py 1", "test_print_check.py 0", "test_print_check.py 1", "test_judge_record.py", "test_judge_record.py 1","test_prints.py", "test_prints.py 1", "test_flat_texture.py", "test_flat_texture.py 1", "test_cloth_pieces.py", "test_cloth_pieces.py 1", "test_make_tee.py", "test_make_tee.py 1", "test_sleeve_shape.py", "test_sleeve_shape.py 1", "test_size_chain.py", "test_weld.py", "test_loop_subdivide.py", "test_relax_seams.py", "test_open_sky.py", "test_viewer_light.py", "test_viewer_light.py 1", "test_exposure.py 0", "test_exposure.py 1", "test_viewer_frame.py", "test_viewer_frame.py 1", "test_viewer_body.py", "test_viewer_body.py 1", "test_bounce.py", "test_bounce.py 1", "test_turned_edge.py", "test_stand_out.py", "test_stand_out.py 1", "test_show_through.py", "test_show_through.py 1", "test_stages.py 0", "test_stages.py 1", "test_smooth_body.py", "test_smooth_body.py 1", "test_pose_body.py", "test_pose_body.py 1", "test_sample_edge.py", "test_rib_edge.py", "test_inside_triangles.py", "test_product_build.py", "test_truth_points.py"]
NOT_RUN = {}      # a test file that cannot be run, and why
# The cloth solver itself is checked on the GPU host against textbook formulas and published fabrics, not against our
# garments. (files whose content the evidence is for; runs that must be there: mode, seed, planted fault, outcome)
GPU_FILES = ["drape/gpu/ppf_cloth.py", "drape/gpu/ppf_tests.py", "drape/fabrics.json", "drape/gpu/build_solver.py"]
GPU_RUNS = ["test 0 none PASS", "test 1 none PASS", "test 0 bend FAIL", "test 0 stretch FAIL", "test 0 rest FAIL", "test 0 memory FAIL", "test 0 hem FAIL"]
BRIEF = """You are judging clothes for a shop. In {d} there are pictures. worn_*.jpg: photographs of a real garment on a person (there may be
none). flat_1.jpg, flat_2.jpg: photographs of the front and the back of the garment in the computer pictures, laid flat.
view_*.png: computer pictures of that garment on a figure, from six sides. You know nothing else about them and must
not look at any other file. Open every picture. Say, for each view, what a customer would find wrong or unnatural in how
the cloth hangs, folds, joins or is coloured, compared with real cloth, and where it is not the garment of the flat photographs (the figure, its size,
its pose and the missing other clothes are not faults; folds are not faults unless real cloth could not make them).
Answer with JSON only: {{"pack": "{id}", "judge": "{j}", "faults": [{{"view": "...", "where": "...", "what": "...", "serious": true|false}}],
"looks_like_real_cloth": 0-10, "would_you_show_it_to_a_customer": true|false}}"""


def sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(pathlib.Path(p).name.encode()); h.update(pathlib.Path(p).read_bytes().replace(b"\r\n", b"\n") if pathlib.Path(p).exists() else b"missing")
    return h.hexdigest()[:16]


def called(root=None):
    """every script product_build.py and fit.sh start or import, and what those import: all of it makes garments"""
    root = root or ROOT; todo, seen = ["drape/product_build.py", "drape/fit.sh"], set()
    while todo:
        f = todo.pop()
        if f in seen or not (root / f).exists():
            continue
        seen.add(f); s = (root / f).read_text(encoding="utf-8"); names = [w for l in re.findall(r"^\s*(?:import|from)\s+(.+)$", s, re.M) for w in re.findall(r"\w+", l)] if f.endswith(".py") else []
        todo += re.findall(r"drape/[\w/]+\.(?:py|sh)", s) + [f"{d}{n}.py" for n in names for d in ("drape/", "drape/gpu/", "")]      # "": the body's measures lie beside this file (until 2026-12-13 they could be changed untested)
    return seen


def code_files():
    """all the commit gate reacts to: drape/ whole. (Only what product_build reaches, until the outside review of 2026-12-13: the body's smooth_body.py could be broken on old evidence)"""
    return sorted({ROOT / c for c in set(CODE) | called()} | {p for d in ("drape", "drape/gpu") for e in ("*.py", "*.sh") for p in (ROOT / d).glob(e)})


def garment_files(name):
    o = ROOT / f"drape/out_{name}"; return [o / "draped.npz", o / "box_mesh.npz", o / "fabric_used.json", o / "flat/tex.png", o / "flat/tex_n.png", o / "flat/tex_uv.npz", ROOT / f"products/{name}/chart.json"]


def qc_sha():
    return sha([ROOT / "drape/quality_gate.py", ROOT / "drape/fabrics.json", ROOT / "drape/print_check.py", ROOT / "drape/back_neck.py", ROOT / "drape/cloth_mask.py"])


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


pack8 = lambda v: base64.b64encode(zlib.compress(bytes(v), 9)).decode()      # a small picture in an evidence file: as numbers one garment's file was 9 MB
unpack8 = lambda s: zlib.decompress(base64.b64decode(s))


def put(p, d):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def remarks():
    """drape/remarks.py: what the judges keep saying"""
    sys.path.append(str(ROOT / "drape"))
    import remarks
    return remarks


def frame():
    """drape/viewer_frame.py: the views, by the height of a page's figure"""
    sys.path.append(str(ROOT / "drape"))
    import viewer_frame
    return viewer_frame


def record():
    """drape/judge_record.py: the worn photos, and a judge's answer read from its own record"""
    sys.path.append(str(ROOT / "drape"))
    import judge_record
    return judge_record


def folder(name, j):
    """judge j's own working folder: what one judge notes about its folder would reach another sharing it (trial, 2026-12-20)"""
    return BLIND / name / str(j)      # an answer without its judge: the brief of no folder


def pictures(name):
    """the hash of the pictures the judges open, each with its judge's folder in its name. Only the pictures: a judge's
    session may write its own settings in its folder (outside review, 2026-12-20)"""
    d = BLIND / name
    if not d.is_dir():
        return "none"
    h = hashlib.sha256()
    for f in sorted(f for f in d.glob("*/*") if f.is_file() and f.name.split("_")[0] in ("worn", "flat", "view")):
        h.update(f.relative_to(d).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())      # fixed length: a path run into the bytes could not mimic another set
    return h.hexdigest()[:16]


def lay(name, who, worn, flat):
    """each judge's folder: the worn and the flat photos and the six views, the same in each"""
    from PIL import Image
    for j in who:
        d = folder(name, j)
        d.mkdir(parents=True, exist_ok=True)
        for kind, files in (("worn", worn), ("flat", flat)):
            for i, p in enumerate(files):
                im = Image.open(p).convert("RGB")
                im.thumbnail((1000, 1200))
                im.save(d / f"{kind}_{i + 1}.jpg")
    shots(name, folder(name, who[0]))
    for j in who[1:]:
        for f in folder(name, who[0]).glob("view_*.png"):
            shutil.copyfile(f, folder(name, j) / f.name)


def worn_now(name):
    """(the worn photos, what the pack and the answers are tied to: their hash or "none")"""
    w = record().worn(ROOT, name, flats(name))[0]
    return w, (sha(w) if w else "none")


def tests():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / ".pylib"), str(ROOT / "drape")]), PYTHONIOENCODING="utf-8"); h = sha(code_files()); out = {}
    new = {p.name for p in (ROOT / "drape").glob("test_*.py")} | {"gpu/" + p.name for p in (ROOT / "drape/gpu").glob("test_*.py")}; new -= {t.split()[0] for t in TESTS} | set(NOT_RUN)
    if new:      # seven of them lay there and nothing ran them (code review, 2026-12-13)
        print("not in TESTS, nor in NOT_RUN with the reason: " + ", ".join(sorted(new))); return False
    from concurrent.futures import ThreadPoolExecutor
    run = lambda t: (t, subprocess.run([sys.executable, "-W", "ignore", *("drape/" + t).split()], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"))
    for t, r in ThreadPoolExecutor(5).map(run, TESTS):      # five at a time: 371 s one by one (2026-12-13)
        out[t] = {"ok": r.returncode == 0, "tail": (r.stdout + r.stderr).strip()[-400:]}; print("ok  " if out[t]["ok"] else "FAIL", t, "" if out[t]["ok"] else out[t]["tail"], flush=True)
    put(EV / "tests.json", {"code": h, "when": time.strftime("%Y-%m-%d %H:%M"), "tests": out}); return all(v["ok"] for v in out.values())


def gpu_sha():
    h = hashlib.sha256(); [h.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n")) for f in GPU_FILES]; return h.hexdigest()[:16]


def gpu(f):
    t = pathlib.Path(f).read_text(encoding="utf-8"); got = [l.split()[1:] for l in t.splitlines() if l.startswith("EVIDENCE ")]; h = gpu_sha()
    old = load(EV / "gpu.json"); runs = (old.get("runs", []) if old.get("code") == h else []) + [" ".join(g[1:]) for g in got if g[0] == h]
    put(EV / "gpu.json", {"code": h, "when": time.strftime("%Y-%m-%d %H:%M"), "runs": sorted(set(runs)), "output": t[-6000:]}); miss = [r for r in GPU_RUNS if r not in runs]
    print(f"{len(got)} runs, {sum(g[0] == h for g in got)} of them of the code as it is now; missing: {miss}"); return not miss


def code_gate():
    """what is missing for the code as it stands, each with the way to get it"""
    h = sha(code_files()); t, r, miss = load(EV / "tests.json"), load(EV / "review.json"), []
    if t.get("code") != h:
        miss.append("tests not run on this code: python gates.py tests  (new behaviour first gets a property test: skill /property-check, mutant included)")
    elif not all(v["ok"] for v in t["tests"].values()):
        miss.append("tests failing: " + ", ".join(k for k, v in t["tests"].items() if not v["ok"]))
    g = load(EV / "gpu.json"); runs = g.get("runs", []) if g.get("code") == gpu_sha() else []
    if any(x not in runs for x in GPU_RUNS) or any(x.endswith("none FAIL") or x.endswith("PASS") and " none " not in x for x in runs):      # a planted fault that a run did not catch counts (code review, 2026-12-13)
        miss.append("the cloth solver's tests have not passed on the GPU host for this code (drape/HARNESS.md), missing: " + ", ".join(x for x in GPU_RUNS if x not in runs) + "; wrong outcome: " + ", ".join(x for x in runs if x.endswith("none FAIL") or x.endswith("PASS") and " none " not in x) + "; then python gates.py gpu <output.txt>")
    if r.get("code") != h:
        miss.append("no outside review of this code: pstack interrogate, 2 fresh agents that did not write it and prove each finding with a run; then python gates.py review <report.json>")
    elif any(not f.get("fixed") and not limit_logged(f) for f in r.get("findings", [])):
        miss.append("proved review findings neither fixed nor recorded as a known limit (\"limit\": a sentence the user agreed to; "
                    "drape/LOG.md holds the line '알려진 한계 (<title>): <limit>'): " + "; ".join(f["title"] for f in r["findings"] if not f.get("fixed") and not limit_logged(f)))
    return miss


def limit_logged(f):
    """a finding the user chose to keep as a known limit (2026-12-20): drape/LOG.md holds the line "알려진 한계 (<its title>):
    <its limit sentence>", so that no other line of the log can waive it (outside review, 2026-12-20)"""
    log = ROOT / "drape/LOG.md"
    s, t = (f.get("limit") or "").strip(), (f.get("title") or "").strip()
    return len(s) >= 20 and bool(t) and log.exists() and f"알려진 한계 ({t}): {s}" in log.read_text(encoding="utf-8")


VIEWS = ((0, 4, 1.12, 1.5), (90, 4, 1.12, 1.5), (180, 4, 1.12, 1.5), (270, 4, 1.12, 1.5), (35, 30, 1.25, 1.1), (215, 30, 1.25, 1.1))      # round the figure, up, the height looked at, how far off


def flats(name):
    """the product's own photographs of the front and the back"""
    L = load(ROOT / f"products/{name}/flat_points.json"); flat = [ROOT / f"products/{name}" / L[k].replace("\\", "/") for k in ("front", "back") if L.get(k)]
    if len(flat) < 2 or flat[0].read_bytes() == flat[1].read_bytes():      # the front used twice (outside review, 2026-12-13)
        raise SystemExit("a flat photograph of the product is missing (flat_points.json: front and back)")
    return flat


def shots(page, d, fixed=False, only=range(6)):
    """view_1..6.png in d: six sides of viewer/<page>.html, framed by its figure's height; fixed: as VIEWS has them, whatever the figure; only: these of the six"""
    views = VIEWS if fixed else frame().views((ROOT / f"viewer/{page}.html").read_text(encoding="utf-8"), VIEWS)
    [f.unlink() for f in d.glob("view_*.png")]
    chrome = next(c for c in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(c))

    def draw(v):      # on the computer's own graphics, three at a time: 220 s for the six on the processor, about 25 so (2026-12-13)
        k, (az, el, z, dist) = v; prof = d / f"_p{k}"; f = d / f"view_{k + 1}.png"
        subprocess.run([chrome, "--headless=new", "--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader", f"--user-data-dir={prof}", "--window-size=900,1100", "--hide-scrollbars", "--virtual-time-budget=20000",
                        f"--screenshot={f}", f"http://localhost:8765/{page}.html#t=0,{z},0&az={az}&el={el}&d={dist}&ui=0"], capture_output=True, timeout=180); shutil.rmtree(prof, ignore_errors=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(draw, [v for v in enumerate(views) if v[0] in only]))
    for k in only:
        if not (d / f"view_{k + 1}.png").exists():
            raise SystemExit(f"no picture for view {k + 1}: is the viewer server on localhost:8765 running?")
    if len({f.read_bytes() for f in d.glob("view_*.png")}) < len(only):
        raise SystemExit("two of the views are the same picture: the page did not load")


def pack(name, photos):
    import urllib.request
    if photos:      # chosen by whoever packs, the worn photos could be left out (JUDGING.md rule 2)
        raise SystemExit(f"the worn photos come from products/{name}/worn.json only")
    p = load(EV / f"page_{name}.json")
    if p != {"garment": sha(garment_files(name)), "page": sha([ROOT / f"viewer/{name}.html"])} or urllib.request.urlopen(f"http://localhost:8765/{name}.html").read() != (ROOT / f"viewer/{name}.html").read_bytes():
        raise SystemExit(f"viewer/{name}.html is not a page of this garment as it is now: product_build --result makes it")
    made, seen = {"garment": p["garment"], "page": p["page"]}, load(EV / f"verdict_{name}.json").get("answers", [])
    if any(not x["ok"] and {k: x.get(k) for k in made} == made for x in seen):      # asking new judges until two say yes is no judgement
        raise SystemExit("this garment, just as it is, was judged not to be shown: change what they found, then ask again")
    worn, made["worn"] = worn_now(name)
    last = load(EV / f"blind_{name}_pack.json")
    if {k: last.get(k) for k in made} == made and last.get("pictures") == pictures(name) and (wait := [j for j in last.get("judges", []) if not any(x["answer"].get("judge") == j for x in seen)]):
        print("the last pack is of this garment as it is and has not been answered by everyone: the same briefs again, for those who have not")      # an answer not liked cannot be left unfiled and asked for anew
        return [print(f"--- {m} judge, working folder {folder(name, j).as_posix()} ---\n" + BRIEF.format(d=folder(name, j).as_posix(), id=last["id"], j=j))
                for j, m in zip(last["judges"], last.get("models", [])) if j in wait]
    if held := remarks().before_judges(name, EV):
        raise SystemExit(held)
    flat = flats(name)
    i, who = secrets.token_hex(4), [secrets.token_hex(3) for _ in range(2)]
    shutil.rmtree(BLIND / name, ignore_errors=True)
    lay(name, who, worn, flat)
    from PIL import Image
    same = ROOT / f"drape/out_{name}/looked"; same.mkdir(parents=True, exist_ok=True); shots(name, same, fixed=True)      # the camera moved is not the garment changed: refused, it got new judges (code review, 2026-12-23)
    look = [Image.open(same / f"view_{k + 1}.png").convert("L").resize((90, 110)).tobytes() for k in range(6)]; V = load(EV / f"verdict_{name}.json")
    for q in V.get("packs", []):      # a blank added to the page is not a change of the garment (outside review, 2026-12-13)
        mine = [x["ok"] for x in seen if x["pack"] == q["id"]]      # a refusal left unfiled is found here too (outside review, 2026-12-13)
        if (not all(mine) or len(mine) < 2) and sum(abs(a - b) > 5 for v, w in zip(look, q["look"]) for a, b in zip(v, unpack8(w))) < SAME * 6 * 90 * 110:
            raise SystemExit(f"the garment looks as it did in pack {q['id']}, which was judged not to be shown or not answered by both judges: file what is missing, or change what they found, then ask again")
    put(EV / f"blind_{name}_pack.json", {**made, "id": i, "judges": who, "models": list(record().FAMILIES), "pictures": pictures(name)})
    V.setdefault("packs", []).append({"id": i, "when": time.strftime("%Y-%m-%d %H:%M"), "look": [pack8(v) for v in look]}); put(EV / f"verdict_{name}.json", V)
    print("worn photos:", len(worn) or "none (" + record().worn(ROOT, name, flat)[1] + ")")
    [print(f"--- {m} judge, working folder {folder(name, j).as_posix()} ---\n" + BRIEF.format(d=folder(name, j).as_posix(), id=i, j=j))
     for j, m in zip(who, record().FAMILIES)]


def verdict(name, f):
    p, old = load(EV / f"blind_{name}_pack.json"), load(EV / f"verdict_{name}.json")
    J = record()
    r = J.read(f, lambda j: BRIEF.format(d=folder(name, j).as_posix(), id=p.get("id"), j=j), J.memo_lines(ROOT, HOME))
    v = r["answer"]
    if not p.get("id") or v.get("pack") != p["id"]:             # an answer about an earlier garment could be filed for this one (outside review, 2026-12-12)
        raise SystemExit(f"this answer is about pack {v.get('pack')}, the garment's last pack is {p.get('id')}: have it judged again")
    answers = old.get("answers", [])
    if v.get("judge") not in p.get("judges", []) or any(a["pack"] == p["id"] and a["answer"].get("judge") == v["judge"] for a in answers):      # one agent's answer, reworded, counted as two
        raise SystemExit(f"judge {v.get('judge')} was not asked about this pack, or has answered already")
    want = dict(zip(p["judges"], p.get("models", []))).get(v["judge"])
    void = [r["void"]] if r["void"] else []
    if p.get("pictures") != pictures(name):      # the pictures the judge opened are what the answer is about; a "no" still counts (review, 2026-12-20)
        void.append(f"the pictures in {(BLIND / name).as_posix()} are not those packed: make a new pack")
    if J.family(r["model"]) != want:      # two of one model find the same faults (JUDGING.md)
        void.append(f"judge {v['judge']} was to be {want}, the record shows {r['model']}")
    ok = v["would_you_show_it_to_a_customer"] is True and not any(x.get("serious") for x in v["faults"]) and v["looks_like_real_cloth"] >= 7
    if void and ok:      # a void "no" is filed and counts; a void "yes" is not
        raise SystemExit("not taken: " + "; ".join(void))
    answers.append({"pack": p["id"], "garment": p.get("garment"), "page": p.get("page"), "worn": p.get("worn"), "model": r["model"],
                    "record": sha([f]), "void": "; ".join(void), "ok": ok, "when": time.strftime("%Y-%m-%d %H:%M"), "answer": v})
    put(EV / f"verdict_{name}.json", dict(old, answers=answers)); put(EV / f"blind_{name}_pack.json", dict(p, refused=sorted({*p.get("refused", []), *([] if ok else [v["judge"]])})))
    print("blind verdict:", "ok" if ok else "not to be shown")
    remarks().table(name, EV)


def quality(name, body):
    f = EV / f"quality_{name}.json"; f.unlink(missing_ok=True); t = EV / f"quality_{name}.tmp"; t.unlink(missing_ok=True); h = sha(garment_files(name)); o = f"drape/out_{name}"; t.parent.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / ".pylib"), str(ROOT / "drape")]), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-W", "ignore", "drape/quality_gate.py", name, o + "/draped.npz", body, o + "/flat/tex_uv.npz", "--json", str(t)], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout + r.stderr[-1500:]).rstrip()); g = load(t); t.unlink(missing_ok=True)
    if not g or h != sha(garment_files(name)):
        print("quality_gate gave no result"); return False
    pr = print_gate(name, env)      # each print as big as the photo's and in its place (drape/print_check.py, JUDGING.md)
    put(f, dict(g, garment=h, code=qc_sha(), body=body, when=time.strftime("%Y-%m-%d %H:%M"), prints=pr, **{"pass": g["pass"] and pr["pass"]})); return g["pass"] and pr["pass"] and r.returncode == 0


def print_gate(name, env):
    """print_check.py on the garment: its result, or a pass with the reason when the product has no flat-lay points"""
    if not (ROOT / f"products/{name}/flat_points.json").exists():
        return {"pass": True, "sides": "no flat-lay points: nothing to measure against"}
    t, h = EV / f"print_{name}.tmp", sha(print_inputs(name))
    r = subprocess.run([sys.executable, "drape/print_check.py", name, "--json", str(t)], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout.rstrip() or r.stderr[-1500:])
    got = load(t)
    t.unlink(missing_ok=True)
    got = got if got and r.returncode in (0, 1) else {"pass": False, "sides": "print_check.py gave no result: " + r.stderr[-300:]}
    return dict(got, inputs=h if h == sha(print_inputs(name)) else "changed while measured")


def print_inputs(name):
    """what print_check.py reads beside the garment's own files: the flat-lay photos, their points and the pattern (a pass
    outlived a change of them: outside review, 2026-12-19)"""
    d = ROOT / f"products/{name}"
    P = load(d / "flat_points.json")
    return [d / "flat_points.json", ROOT / f"drape/{name}.json"] + [d / P[k] for k in ("front", "back") if P.get(k)]


def mark(name, used):
    """the page's mark that it shows this garment: only when it was drawn from the garment's own cloth and photo texture and nothing else (its cloth in a plain colour got the mark, code review, 2026-12-14). It went by the page's file name, and another garment's cloth drawn under this name was accepted (code review, 2026-12-14)"""
    own = {p.resolve() for p in garment_files(name)}; need = [f for f in garment_files(name) if f.name in ("draped.npz", "tex.png", "tex_uv.npz")]; used = {pathlib.Path(p).resolve() for p in used}; return f"<!-- garment {sha(garment_files(name))} -->" if {p.resolve() for p in need} <= used <= own else ""


def page(name):
    """the page carries the mark of the garment it was made of (export_viewer.py): another page could be filed for this garment (code review, 2026-12-13)"""
    h = ROOT / f"viewer/{name}.html"
    if not h.exists() or not h.read_text(encoding="utf-8", errors="replace").rstrip().endswith(f"<!-- garment {sha(garment_files(name))} -->"):
        print(f"viewer/{name}.html was not made of this garment as it is now"); return False
    put(EV / f"page_{name}.json", {"garment": sha(garment_files(name)), "page": sha([ROOT / f"viewer/{name}.html"])}); return True


def garment_gate(name):
    miss = code_gate(); g = load(EV / f"quality_{name}.json"); v = load(EV / f"verdict_{name}.json")
    if not g.get("pass") or g.get("garment") != sha(garment_files(name)) or g.get("code") != qc_sha() or (
            (ROOT / f"products/{name}/flat_points.json").exists() and (g.get("prints") or {}).get("inputs") != sha(print_inputs(name))):
        miss.append(f"quality_gate has not passed this garment as it is now: python gates.py quality {name} <body fitted.npz>")
    if load(EV / f"page_{name}.json") != {"garment": sha(garment_files(name)), "page": sha([ROOT / f"viewer/{name}.html"])}:
        miss.append("the viewer page is not of this garment as it is now: python drape/product_build.py ... --result")
    now = {"garment": sha(garment_files(name)), "page": sha([ROOT / f"viewer/{name}.html"])}
    said = [a for a in v.get("answers", []) if {k: a.get(k) for k in now} == now]      # a refusal counts whoever made it and whatever they saw
    try:
        now["worn"] = worn_now(name)[1]
    except SystemExit as e:
        miss.append(str(e))
    mine = [a for a in said if a.get("worn") == now.get("worn") and a.get("model") and not a.get("void")]
    lost = [j for j in load(EV / f"blind_{name}_pack.json").get("refused", []) if not any(a["answer"].get("judge") == j and not a["ok"] for a in v.get("answers", []))]
    if lost:      # (code review, 2026-12-13)
        miss.append("a judge's refusal has been taken out of the verdict file: " + ", ".join(lost))
    if any(not a["ok"] for a in said):      # every judge counts, not the last one to answer (it was so until 2026-12-12)
        why = "; ".join(x["what"] for a in said if not a["ok"] for x in a["answer"]["faults"] if x.get("serious"))
        miss.append("a blind judge would not show it: " + why[:400])
    elif len(mine) < 2 or {record().family(a["model"]) for a in mine} != set(record().FAMILIES):
        miss.append(f"{len(mine)} of 2 judges, one opus and one sonnet, without the notes and with the worn photos, "
                    "have judged this garment as it is: python gates.py pack " + name)
    return miss


def release(name):
    miss = garment_gate(name); p = ROOT / "inventory.json"; I = load(p); e = I.setdefault(name, {}); e["status"] = "review" if miss else "ok"; e["missing"] = miss; e.pop("viewer", None)
    if not miss:                                      # the link is there exactly while the page may be shown
        e["viewer"] = f"viewer/{name}.html"
    p.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf-8"); print(f"{name}: {e['status']}"); [print("  -", m) for m in miss]; V = load(EV / f"verdict_{name}.json"); no = [a for a in V.get("answers", []) if not a["ok"]]
    print(f"  earlier: {len(no)} answers not to show it, {sum(not any(a['pack'] == q['id'] for a in V.get('answers', [])) for q in V.get('packs', []))} packs never answered"); return not miss


def commit():
    names = lambda *a: [n for n in subprocess.run(["git", *a, "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8").split("\0") if n]      # -z: names as they are. Quoted, a Korean name in drape/ was nobody's file and passed (2026-12-14)
    staged = names("diff", "--cached", "--name-only", "--no-renames"); pipe = {s for s in staged if s in CODE or s in called() or s.startswith("drape/gpu/") or (s.startswith("drape/") and s.endswith((".py", ".sh")))}
    if not pipe:
        return True
    miss = code_gate(); ours = {p.relative_to(ROOT).as_posix() for p in code_files()}
    work = names("status", "--porcelain", "-uall", "--no-renames")
    late = [l[3:] for l in work if l[1] != " " and (l[3:] in ours or l[3:] in pipe)]      # in pipe alone: staged, then deleted from disk, where the tests did not see it (code review, 2026-12-13)
    if late:
        miss.append("the evidence is for the files on disk, and these are not staged as they are there (git add): " + ", ".join(late))
    if miss:
        print("commit refused, pipeline code without its evidence:"); [print("  -", m) for m in miss]
    return not miss


if __name__ == "__main__":
    c, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if c == "tests": ok = tests()
    elif c == "gpu": ok = gpu(a[0])
    elif c == "review":
        h = sha(code_files()); ok = True
        if not a: print(h)
        else:
            r = json.loads(pathlib.Path(a[0]).read_text(encoding="utf-8")); assert len(set(r["reviewers"])) >= 2, "two reviewers"; assert r.get("code") == h, f"the report is on code {r.get('code')}, the code is now {h}: have the reviewers look at what changed"; put(EV / "review.json", dict(r, when=time.strftime("%Y-%m-%d %H:%M")))
    elif c == "quality": ok = quality(a[0], a[1])
    elif c == "page": ok = page(a[0])
    elif c == "pack": pack(a[0], a[1:]); ok = True
    elif c == "verdict": verdict(a[0], a[1]); ok = True
    elif c == "release": ok = release(a[0])
    elif c == "commit": ok = commit()
    else: print(__doc__); ok = False
    sys.exit(0 if ok else 1)
