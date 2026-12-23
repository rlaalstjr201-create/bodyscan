"""Stage 3 of making a garment: is the new version better than the one we keep? Marks out of ten swing by one between judges, so for three rounds a change that helped and
one that did harm looked alike (user, 2026-12-13: "the score should rise when you fix it"). Here an agent that knows nothing sees the old and the new picture side by side,
in a random order, and says which looks more like the real garment. product_build.py --result calls compare() once the quality gate has passed.

  python drape/pair.py compare <name>          the garment as it was just made against the kept version: pictures and the brief (evidence/pair/<name>). Without a kept one it is kept
  python drape/pair.py answer <name> <json>    {"1": "left"|"right"|"same", ...}: counts them, files them in evidence/pairs.json. More views won than lost: BETTER, and the new
                                               version is the kept one. Else SAME OR WORSE: the kept version's files are put back, the refused one's lie in drape/out_<name>/refused
  python drape/pair.py keep <name>             keep the garment as it is now, without asking anyone
  python drape/pair.py back <name>             give the new one up without asking anyone: the kept version lies there again, the other in refused
  python drape/pair.py make <name> <old folder with view_1..6.png> <viewer page>      an experiment: pictures and brief only, the answer moves no file
Only the garment's files go back (pattern, cloth, texture, page), not the code that made them: that is git's. Judges: opus. Small changes of light or colour it cannot tell
apart (six of six alike): not worth a round."""
import sys, os, json, random, pathlib, shutil, time
from PIL import Image, ImageChops
import exposure

ROOT = pathlib.Path(__file__).resolve().parent.parent; EV = ROOT / "evidence"; sys.path.insert(0, str(ROOT)); import gates
BRIEF = """In {d} there are pictures. flat_1.jpg, flat_2.jpg: photographs of the front and the back of a garment. pair_1.png to pair_6.png: each shows two computer
pictures of that garment on a figure, side by side, from the same side. You know nothing else about them and must not look at any other file. Open every
picture. For each pair say which of the two, left or right, looks more like a photograph of that real garment being worn; "same" only if you cannot tell.
Answer with JSON only: {{"set": "{id}", "1": "left"|"right"|"same", "2": ..., "6": ..., "why": "one sentence for each pair: what is better in the one you chose and what is worse"}}"""


def count(new_side, answer):
    """(views the new one won, lost, drawn)"""
    a = [answer[str(k + 1)] for k in range(len(new_side))]
    if any(x not in ("left", "right", "same") for x in a):
        raise SystemExit("every pair needs left, right or same")
    if len(set(a)) == 1 and a[0] != "same" and len(set(new_side)) == 2:      # sonnet, three rounds of four: "left" to everything, with the same praise for old and new
        raise SystemExit(f"every answer is '{a[0]}': that is a place, not a picture. It counts for nothing; ask another agent")
    return sum(x == s for x, s in zip(a, new_side)), sum(x not in (s, "same") for x, s in zip(a, new_side)), a.count("same")


def files(name):
    """all that makes up one version of a garment, as paths from the top folder"""
    o = f"drape/out_{name}/"; p = f"products/{name}/"
    return [o + f for f in ("draped.npz", "box_mesh.npz", "box_mesh_c.npz", "fabric_used.json", "flat/tex.png", "flat/tex_n.png", "flat/tex_uv.npz")] + [p + f for f in ("chart.json", "report.json", "points_front.json", "flat_points.json")] \
        + [f"drape/{name}.json", f"drape/{name}_mesh.npz", f"drape/gpu/jobs/{name}.npz", f"drape/gpu/_up/{name}.zip", f"viewer/{name}.html", f"evidence/quality_{name}.json", f"evidence/page_{name}.json"]


def entry(name, new=None):
    """the inventory's words on which garment this is (size, body): they belong to the version. new: put these there"""
    p = ROOT / "inventory.json"; I = gates.load(p)
    if new is not None:
        I[name] = {**I.get(name, {}), **new}; p.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: v for k, v in I.get(name, {}).items() if k in ("title", "url", "size", "body")}


def kept(name):
    d = ROOT / f"drape/out_{name}/kept"; o = d.with_name("kept_old")
    if not d.exists() and o.exists():      # broken off between store's two renames
        o.rename(d)
    return d


def store(name, to, views=None):
    """the version as it lies there, and its pictures -> drape/out_<name>/<to>. Written beside it first, then two renames: broken off, or a file of it open in another
    program (Windows then refuses the rename), the version before is whole. (It was deleted first: one open file, and the rest of the kept version was gone. Code review, 2026-12-14)"""
    kept(name); d = ROOT / f"drape/out_{name}" / to; t, o = d.with_name(to + "_new"), d.with_name(to + "_old"); shutil.rmtree(t, ignore_errors=True)
    for f in files(name):
        if (ROOT / f).exists():
            (t / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / f, t / f)
    (t / "entry.json").write_text(json.dumps(entry(name), ensure_ascii=False), encoding="utf-8")
    if views:
        shutil.copytree(views, t / "views", ignore=shutil.ignore_patterns("_p*"))
    if d.exists():
        if o.exists():
            shutil.rmtree(o)
        d.rename(o)
    try:
        t.rename(d)
    except OSError:
        if o.exists():
            o.rename(d)
        raise
    shutil.rmtree(o, ignore_errors=True); return d


def torn(name):
    """there while the kept version's files are being put back: until it is gone what lies there is a mixture of two garments"""
    return ROOT / f"drape/out_{name}/putting_back"


def lies(name):
    """is it the kept version that lies there? (The gate may have been run on it again since: evidence/ is not looked at)"""
    d = kept(name); of = lambda p: p.read_bytes() if p.exists() else None; return (d / f"viewer/{name}.html").exists() and not torn(name).exists() and all(map(lambda f: of(d / f) == of(ROOT / f), (f for f in files(name) if not f.startswith("evidence/"))))


def back(name):
    d = kept(name)
    if not (d / f"viewer/{name}.html").exists():
        raise SystemExit(f"no kept version of {name}")
    if not torn(name).exists():
        if lies(name):      # it lies there already: the refused one stays in refused
            return
        store(name, "refused"); torn(name).write_text("")
    for f in files(name):      # a file the kept version did not have is the refused one's
        if (d / f).exists():
            (ROOT / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(d / f, ROOT / f)
        else:
            (ROOT / f).unlink(missing_ok=True)
    entry(name, gates.load(d / "entry.json")); torn(name).unlink()


def mend(name):
    """a putting back that was broken off is finished before anything else is done with the garment"""
    if torn(name).exists():
        back(name); print(f"{name}: the kept version was being put back: done now"); return True
    return False


def giveup(name):
    """the new one is given up before any comparison (it fails the gate, or stage 1 was enough to see): the kept version again, what lay there goes to refused"""
    back(name); gates.release(name)


def whole(name, now=True):
    """has the garment as it lies there passed the quality gate (now: as the gate is now), and is its page its own?"""
    q, p, h = gates.load(EV / f"quality_{name}.json"), gates.load(EV / f"page_{name}.json"), gates.sha(gates.garment_files(name))
    return not torn(name).exists() and bool(q.get("pass")) and q.get("garment") == h and (not now or q.get("code") == gates.qc_sha()) and p == {"garment": h, "page": gates.sha([ROOT / f"viewer/{name}.html"])}


def keep(name, views=None, now=True):
    if torn(name).exists():
        raise SystemExit(f"{name}: the kept version was being put back when it was broken off, what lies there is a mixture: python drape/pair.py compare {name} finishes it")
    if not whole(name, now):
        raise SystemExit(f"{name} as it is has not passed the quality gate as it is now, or its page is another's: not kept")
    if views is None:
        views = ROOT / f"drape/out_{name}/views"; views.mkdir(parents=True, exist_ok=True); gates.shots(name, views)
    store(name, "kept", views)


def seed(name):
    """before anything is made anew: what lies there is kept, if it is whole and nothing is kept yet. It may have passed an older gate: it is only what the new one is held
    against, and to be shown it has to pass the gate as it is now (gates.garment_gate)"""
    mend(name)
    if not (kept(name) / "views").exists() and whole(name, now=False):
        keep(name, now=False); print(f"{name}: the version that lay there is kept for the comparison")


def sheet(name, old, new, **more):
    """the pairs of old and new pictures in a random order, the key, and the brief for the agent"""
    d = EV / "pair" / name; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); side = ["left"] * 3 + ["right"] * 3; random.SystemRandom().shuffle(side)      # three each: who always says the same side wins nothing
    for k, f in enumerate(gates.flats(name)):
        im = Image.open(f).convert("RGB"); im.thumbnail((1000, 1200)); im.save(d / f"flat_{k + 1}.jpg")
    for k in range(6):
        n, w = (Image.open(pathlib.Path(q) / f"view_{k + 1}.png").convert("RGB") for q in (new, old))
        im = Image.new("RGB", (n.width * 2 + 20, n.height), "white"); im.paste(n, (0 if side[k] == "left" else n.width + 20, 0)); im.paste(w, (0 if side[k] == "right" else n.width + 20, 0)); im.save(d / f"pair_{k + 1}.png")
    id_ = f"{random.SystemRandom().getrandbits(40):010x}"; (EV / f"pair_{name}_key.json").write_text(json.dumps({"new": side, "set": id_, **more}), encoding="utf-8"); print(BRIEF.format(d=d.as_posix(), id=id_))


def make(name, old, page):
    v = EV / "pair" / (name + "_views"); v.mkdir(parents=True, exist_ok=True); gates.shots(page, v); sheet(name, old, v, page=page)


def relit(name, own, page):
    """the kept version's page is this one from now on: put back after a lost comparison, it came back in its old light (code review, 2026-12-23)"""
    beside = own.with_suffix(".new")
    shutil.copyfile(page, beside)
    try:
        os.replace(beside, own)
    except PermissionError:
        beside.unlink()
        raise SystemExit(f"{own} is open in another program: close it, then python drape/pair.py compare {name}")
    filed = kept(name) / f"evidence/page_{name}.json"
    if filed.exists():
        gates.put(filed, {**gates.load(filed), "page": gates.sha([own])})


def again(name):
    """the kept version's page photographed now: its stored pictures may have been framed otherwise, and an unchanged garment
    was then no longer the same (code review, 2026-12-23)"""
    own = kept(name) / f"viewer/{name}.html"
    page = ROOT / f"viewer/_kept_{name}.html"
    out = ROOT / f"drape/out_{name}/kept_again"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(own, page)
    try:
        try:      # else the one with the better light wins, whatever its cloth (code review, 2026-12-23)
            exposure.expose(page)
            relit(name, own, page)
        except ValueError as e:
            print(f"the kept version is shown in its old light: {e}")
        gates.shots(page.stem, out)
    finally:
        page.unlink()
    return out


def compare(name):
    mend(name); k = kept(name)
    if lies(name):
        print(f"ANSWER {name}: same: it is the kept version that lies there"); gates.release(name); return "same"
    if not whole(name):      # half made (stage 1 done, the page still the last garment's): it was "same" and its pattern gone. Or its answer could never be filed (code review, 2026-12-14)
        raise SystemExit(f"{name} as it lies there is not finished, or has not passed the quality gate as it is now. Nobody is asked and nothing is moved: --result first, or python gates.py quality {name} <body fitted.npz>")
    v = ROOT / f"drape/out_{name}/views"; v.mkdir(parents=True, exist_ok=True); gates.shots(name, v)
    if not (k / "views").exists():
        keep(name, v); print(f"ANSWER {name}: first version, kept"); return "first"
    old = again(name)
    look = lambda d: [Image.open(d / f"view_{i + 1}.png").convert("RGB") for i in range(6)]
    if all(a.size == b.size and max(h for _, h in ImageChops.difference(a, b).getextrema()) <= 2 for a, b in zip(look(v), look(old))):      # nobody can see it: no agent is asked. In colour: red cloth against green of the same grey was "same" (code review, 2026-12-14)
        back(name); print(f"ANSWER {name}: same (not one point of the pictures differs by more than 2 of 255): the kept version is back"); gates.release(name); return "same"
    sheet(name, old, v, garment=gates.sha(gates.garment_files(name))); print(f"next: this brief, word for word, to one opus agent that knows nothing; then python drape/pair.py answer {name} <its answer.json>"); return "ask"


def answer(name, f):
    key = json.loads((EV / f"pair_{name}_key.json").read_text(encoding="utf-8")); a = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    if not key.get("set") or a.get("set") != key["set"]:      # one answer could be filed any number of times, and for other pictures (code review, 2026-12-13)
        raise SystemExit("this answer is not to the set of pictures that lies there, or that set has been answered")
    w, l, s = count(key["new"], a); again = "garment" in key and (torn(name).exists() or w <= l and lies(name))      # this answer was being carried out when it was broken off; another command may have finished it since
    if again and w > l:
        raise SystemExit("this answer is not the one that was being carried out: the kept version was being put back. python drape/pair.py compare " + name)
    if not again and "garment" in key and (key["garment"] != gates.sha(gates.garment_files(name)) or not whole(name)):
        raise SystemExit("the garment is not the one in the pictures any more, or the quality gate has changed since: python drape/pair.py compare " + name)
    p = EV / "pairs.json"; P = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    if "garment" in key:      # the files first: broken off in between, the same answer can be given again
        keep(name, ROOT / f"drape/out_{name}/views") if w > l else back(name)
    P = [x for x in P if x.get("set") != a["set"]]; P.append({"set": a["set"], "when": time.strftime("%Y-%m-%d %H:%M"), "name": name, "won": w, "lost": l, "same": s, "new": key["new"], "answer": a}); p.write_text(json.dumps(P, ensure_ascii=False, indent=1), encoding="utf-8"); (EV / f"pair_{name}_key.json").write_text(json.dumps(key | {"set": None}), encoding="utf-8"); print(f"{name}: the new one won {w} views, lost {l}, {s} alike")
    if "garment" in key:
        print(f"ANSWER {name}: better, kept" if w > l else f"ANSWER {name}: same or worse: the kept version is back, the new one lies in drape/out_{name}/refused. Try something else"); gates.release(name)


if __name__ == "__main__":
    {"make": make, "compare": compare, "keep": keep, "back": giveup, "answer": answer}[sys.argv[1]](*sys.argv[2:])
