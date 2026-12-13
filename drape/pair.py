"""Did a change make the garment better? Marks out of ten swing by one between judges, so for three rounds a change that helped and one that did harm looked
alike (user, 2026-12-13: "the score should rise when you fix it"). Here an agent that knows nothing sees the old and the new picture side by side, in a
random order, and says which looks more like the real garment.

  python drape/pair.py make <name> <old folder with view_1..6.png> <viewer page of the new one>    pictures and the brief (evidence/pair/<name>)
  python drape/pair.py answer <name> <json>    {"1": "left"|"right"|"same", ...}: counts them, files them in evidence/pairs.json
A change stays only if it wins more views than it loses. Judges: opus. Small changes of light or colour it cannot tell apart (six of six alike): not worth a round."""
import sys, json, random, pathlib, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent; EV = ROOT / "evidence"
VIEWS = ((0, 4, 1.12, 1.5), (90, 4, 1.12, 1.5), (180, 4, 1.12, 1.5), (270, 4, 1.12, 1.5), (35, 30, 1.25, 1.1), (215, 30, 1.25, 1.1))      # the blind pack's own (gates.pack)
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


def make(name, old, page):
    d = EV / "pair" / name; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); side = ["left"] * 3 + ["right"] * 3; random.SystemRandom().shuffle(side)      # three each: who always says the same side wins nothing
    for f in ("flat_1.jpg", "flat_2.jpg"):
        shutil.copy(EV / "blind" / name / f, d / f)
    def draw(k):
        az, el, z, dist = VIEWS[k]; f = d / f"_{k}.png"; subprocess.run([r"C:\Program Files\Google\Chrome\Application\chrome.exe", "--headless=new", "--use-angle=d3d11", "--ignore-gpu-blocklist", f"--user-data-dir={d / f'_p{k}'}", "--window-size=900,1100", "--hide-scrollbars",
                                         "--virtual-time-budget=20000", f"--screenshot={f}", f"http://localhost:8765/{page}.html#t=0,{z},0&az={az}&el={el}&d={dist}&ui=0"], capture_output=True, timeout=300); return f

    with ThreadPoolExecutor(3) as pool:
        shots = list(pool.map(draw, range(6)))
    for k, f in enumerate(shots):
        new, was = Image.open(f).convert("RGB"), Image.open(pathlib.Path(old) / f"view_{k + 1}.png").convert("RGB"); f.unlink()
        im = Image.new("RGB", (new.width * 2 + 20, new.height), "white"); im.paste(new, (0 if side[k] == "left" else new.width + 20, 0)); im.paste(was, (0 if side[k] == "right" else new.width + 20, 0)); im.save(d / f"pair_{k + 1}.png")
    [shutil.rmtree(d / f"_p{k}", ignore_errors=True) for k in range(6)]; (EV / f"pair_{name}_key.json").write_text(json.dumps({"new": side, "page": page, "set": (id_ := f"{random.SystemRandom().getrandbits(40):010x}")}), encoding="utf-8"); print(BRIEF.format(d=d.as_posix(), id=id_))


def answer(name, f):
    key = json.loads((EV / f"pair_{name}_key.json").read_text(encoding="utf-8")); a = json.loads(pathlib.Path(f).read_text(encoding="utf-8")); 
    if not key.get("set") or a.get("set") != key["set"]:      # one answer could be filed any number of times, and for other pictures (code review, 2026-12-13)
        raise SystemExit("this answer is not to the set of pictures that lies there, or that set has been answered")
    w, l, s = count(key["new"], a); p = EV / "pairs.json"; P = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    (EV / f"pair_{name}_key.json").write_text(json.dumps(key | {"set": None}), encoding="utf-8"); P.append({"set": a["set"], "when": time.strftime("%Y-%m-%d %H:%M"), "name": name, "won": w, "lost": l, "same": s, "new": key["new"], "answer": a}); p.write_text(json.dumps(P, ensure_ascii=False, indent=1), encoding="utf-8"); print(f"{name}: the new one won {w} views, lost {l}, {s} alike")


if __name__ == "__main__":
    {"make": make, "answer": answer}[sys.argv[1]](*sys.argv[2:])
