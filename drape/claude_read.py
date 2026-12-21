"""The two readings product_build.py leaves to "the session's Claude" (which photos are the front and the back, and the points on
zoomed tiles), asked of a fresh `claude -p` that sees only those pictures, so that no step waits for a person.

    fill(d)   answers whatever product_build.py left to do in products/m<id>/claude: "pick", "points" or None (nothing left)

Every question is asked twice, side by side. The photos must be the same in both answers; a point must agree to NEAR of the
garment's length (0.5 cm of 66), else it is asked a third time and stands only if two of the three agree. A point without two
agreeing answers is null, never an average: product_build.py's own checks say what that costs.
"""
import json, os, pathlib, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

NEAR = 0.0075
MODEL = "opus"
PICK = """Read the picture pick.png. It is a contact sheet of numbered photos from one shop page: the number is printed in red over each photo.
Which number is the FRONT and which the BACK of the garment laid flat or shown alone, seen whole, with nobody wearing it?
Both must be the same garment in the same colour and, where there is a choice, photographed the same way (same light, same size).
Take the photo with exactly one garment in it, not two side by side. Front: the side with the lower neckline. Prints are no sign: some garments carry
the large print on the back. If there is no such photo of a side, give null for it. If the garment comes in several colours, take the colour that has both sides.
Answer with JSON only: {"front": <number or null>, "back": <number or null>}"""
POINTS = """Read every one of these pictures. Each is a zoomed piece of one photo of a garment laid flat, with a grid whose lines carry
their x (along the top) and y (down the left side) in pixels of the photo. The red ring is a rough guess and may be wrong.
For each name give the pixel [x, y] of the point described, read off the grid labels, to the pixel. "Image-left" is the left of the picture.
Give null when the garment has no such thing (a tee has no ribbed cuff or hem: a sewn hem's stitching is not a rib) or it cannot be seen.
%s
Answer with JSON only, one entry for every name: {"<name>": [x, y] or null, ...}"""


def parse(text):
    """the JSON object of an answer, or None"""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text))):
        try:
            v = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(v, dict):
            return v
    return None


def ask(pictures, prompt):
    """a fresh Claude's JSON answer about these pictures: it may only read, in a folder that holds nothing else. An error when the call fails or gives
    no JSON (a usage limit's message was once kept for "no such photo"): fill() then writes nothing and asks again next time"""
    with tempfile.TemporaryDirectory(prefix="read_") as t:
        for p in pictures:
            shutil.copy(p, t)
        r = subprocess.run([shutil.which("claude"), "-p", "--model", MODEL, "--allowedTools", "Read"], input=prompt.encode("utf-8"),
                           cwd=t, capture_output=True, timeout=900)
    said = r.stdout.decode("utf-8", "replace")
    answer = parse(said)
    if r.returncode or answer is None:
        raise RuntimeError(f"no reading from claude (exit {r.returncode}): {(said + r.stderr.decode('utf-8', 'replace')).strip()[-150:]}")
    return answer


def twice(f):
    with ThreadPoolExecutor(2) as ex:
        return [a or {} for a in ex.map(lambda _: f(), range(2))]


def is_point(v):
    return isinstance(v, list) and len(v) == 2 and all(type(t) in (int, float) for t in v)


def same(a, b, tol):
    """two answers for one point: both null, or both points within tol px"""
    if a is None or b is None:
        return a is b
    return is_point(a) and is_point(b) and ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 <= tol


def settle(answers, name, tol):
    """(value, agreed): the first answer another one agrees with; (None, False) without such a pair"""
    given = [a[name] for a in answers if name in a]
    for i, v in enumerate(given):
        if any(same(v, w, tol) for w in given[i + 1:]):
            return v, True
    return None, False


def pick(d, asked=ask):
    names = json.loads((d / "claude/pick.json").read_text(encoding="utf-8"))["candidates"]
    A = twice(lambda: asked([d / "claude/pick.png"], PICK))
    if A[0] != A[1]:
        A.append(asked([d / "claude/pick.png"], PICK) or {})
    out = {k: next((a.get(k) for i, a in enumerate(A) if k in a and any(k in b and b[k] == a[k] for b in A[i + 1:])), None) for k in ("front", "back")}
    out.update(_candidates=names, _by=f"{MODEL}, fresh, asked {len(A)} times", _answers=A)
    return out


def points(d, asked=ask):
    todo = json.loads((d / "claude/todo.json").read_text(encoding="utf-8")); P, auto = todo["points"], todo["auto"]
    tol = NEAR * (auto["hem_bottom_center"][1] - 0.5 * (auto["hps_left"][1] + auto["hps_right"][1]))

    def once(names):
        what = "\n".join(f'- "{n}" (picture {n}.png): {P[n]["what"]}' for n in names)
        return asked([d / f"claude/{n}.png" for n in names], POINTS % what) or {}
    A = twice(lambda: once(list(P)))
    left = [n for n in P if not settle(A, n, tol)[1]]
    if left:
        A.append(once(left))
    out = {n: settle(A, n, tol)[0] for n in P}
    out.update(_image=todo["_image"], _by=f"{MODEL}, fresh, asked {len(A)} times", _answers=A, _open=[n for n in P if not settle(A, n, tol)[1]])
    return out


def fill(d, asked=ask):
    d = pathlib.Path(d)
    for todo, ans, f in (("pick.json", "pick_claude.json", pick), ("todo.json", "points_claude.json", points)):
        if (d / "claude" / todo).exists() and not (d / ans).exists():
            (d / ans).write_text(json.dumps(f(d, asked), ensure_ascii=False, indent=1), encoding="utf-8")
            return "pick" if f is pick else "points"
    return None


if __name__ == "__main__":
    print(fill(sys.argv[1]))
