"""exposure.py: python drape/test_exposure.py [seed]
(1) solve: cloth of random colours under random light comes out as bright as its own colours, worked out anew with viewer_light.pressed
    (FAULT=press: the brightness curve is forgotten);
(2) exposed: export_viewer.py's own page takes a strength, a second one replaces it, 1 leaves the light as it was, the body is left out, body and
    cloth are drawn by two programs, and a page without the place is refused (FAULT=twice: the old strength stays);
    A page from before the brightness curve gets it and the strength (FAULT=old);
(3) cloth: only the cloth's points are counted, a few away from every outline, not the body, the ground or the floor's shadow, and cloth of the page's
    own grey is cloth (FAULT=body, edge);
(4) expose, the camera drawn by hand: the page on disk carries the strength that makes it so, also when it had another before; a page too far off,
    a light that does not do what it says, and a page without cloth are refused and left as they were (FAULT=limit);
(5) nearly white cloth is as bright as WHITE and no brighter, also a pure white one (FAULT=white);
(6) the wiring: photographed takes the front and the back of the page it was given and leaves nothing behind; pair.again photographs the kept version
    after its light was set, and that page is the kept one from then on; product_build.steps sets it after the page is written and before the page is filed, and stops if that fails
    (FAULT=side, again, unkept, build)."""
import ast
import os
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

import exposure as ex
import viewer_light as vl

FAULT = os.environ.get("FAULT", "")
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
OF = np.array([0.2126, 0.7152, 0.0722])
if FAULT == "press":
    ex.vl = type("flat", (), {"KNEE": 0.999})
if FAULT == "twice":
    ex.STRENGTH = ex.re.compile("nothing at all")
if FAULT == "body":
    ex.cloth = lambda plain: np.asarray(plain, int)[..., 1] > -1
if FAULT == "edge":
    ex.binary_erosion = lambda mask, iterations: mask
if FAULT == "old":
    ex.renewed = lambda html: html
if FAULT == "white":
    ex.WHITE = 2.0
if FAULT == "limit":
    ex.MOST = ex.NEAR = 1e9


def shown(colours, light, strength):
    """the page's sums, point by point: linear colours under a light"""
    out = np.empty_like(colours)
    for k, (c, e) in enumerate(zip(colours, light)):
        lit = c * e * strength
        out[k] = lit * vl.pressed(lit.max()) / lit.max()
    return out


def srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - 0.055)


# (1)
for _ in range(60):
    colour = rng.uniform(0.02, 0.92, 3)
    colours = np.clip(colour * rng.uniform(0.9, 1.1, (301, 1)), 0, 1)
    light = rng.uniform(0.75, 1.3) * rng.uniform(0.4, 1.4, 301)
    got = ex.solve(shown(colours, light, 1.0), colours)
    drawn = shown(colours, light, got)
    share = np.median(drawn @ OF / (colours @ OF))
    if np.median(drawn.max(1)) > ex.WHITE - 1e-3:
        assert share < 1.001
        continue
    assert abs(share - 1) < 3e-3, f"colour {colour.round(2)}: {share:.4f} of its own brightness at strength {got:.3f}"

# (2)
source = ast.parse(pathlib.Path(__file__).with_name("export_viewer.py").read_text(encoding="utf-8"))
page = vl.page(next(n.value for n in ast.walk(source) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("<!DOCTYPE")))
one, two = rng.uniform(0.7, 1.4, 2).round(4)
assert ex.strength_in(page) == 1.0
first, second = ex.exposed(page, one), ex.exposed(ex.exposed(page, one), two)
assert ex.strength_in(first) == one and second == ex.exposed(page, two) and second.count("outgoingLight *= " + f"{two:.4f}") == 1, "the strength before stays"
assert f'(d.name === "몸" ? "" : "outgoingLight *= {one:.4f}; ") + "float top' in first and "JSON.stringify([d.name," in first
assert first.index("outgoingLight = diffuseColor.rgb * pow") < first.index("outgoingLight *= ") < first.index("if (top >"), "not between the cloth's colour and the brightness curve"
bare = ex.unlit(first)
assert "outgoingLight *= 1.0000" in bare and bare.index("if (top >") < bare.index("vec3(1.0, 0.0, 1.0)") < bare.index("opaque_fragment", bare.index("vec3(1.0, 0.0, 1.0)"))
old = page.replace('    s.fragmentShader = s.fragmentShader.replace("#include <opaque_fragment>", "' + vl.PRESS + '\\n#include <opaque_fragment>");\n', "").replace("vSent", "vWas")
older = old.replace("  mat.customProgramCacheKey = () => " + ex.KEY + ";", "").replace("b.customProgramCacheKey = mat.customProgramCacheKey; ", "")
assert len(older) < len(old) < len(page) and vl.PRESS not in old and ex.KEY not in older
for was in (old, older):
    now = ex.exposed(was, one)
    assert ex.strength_in(now) == one and ex.exposed(now, two) == ex.exposed(was, two) and now.count("float top = max(") == 1
    assert now.index("before(s)") < now.index("outgoingLight *= ") < now.index("if (top >") < now.index("new THREE.Mesh(g, mat)") and "[d.name, d.light" in now
    ex.unlit(now)
for broken in (page.replace("float top", "float t0p"), page.replace("[d.light, !!d.ink]", "[]")):
    try:
        ex.exposed(broken, 1.1)
    except ValueError:
        continue
    raise AssertionError("a page without the place for the strength was taken")

# (3), (4)
H, W = 440, 360      # colours dark enough that the brightness curve leaves them alone: the strength wanted is then known
colours = np.clip(rng.uniform(0.05, 0.35, 3) * rng.uniform(0.9, 1.1, (H, W, 1)), 0, 1)
light = rng.uniform(0.6, 1.2, (H, W))
is_cloth, is_body = np.zeros((2, H, W), bool)
is_cloth[80:260, 90:270] = True
is_body[20:80, 150:210] = is_body[80:300, 50:85] = is_body[260:420, 120:240] = True
TRUE = {}


def camera(page_, html_, out):
    """the page as a picture, twice (front and back)"""
    im = np.zeros((H, W, 3))
    im[:] = np.array([233, 233, 231]) / 255 if ex.GROUND in html_ else np.array([1.0, 0, 1.0])
    im[400:436, 60:300] *= 0.85      # the floor's shadow
    body, c = (np.array([1.0, 0, 1.0]), colours) if "vec3(1.0, 0.0, 1.0)" in html_ else (np.array([0.7, 0.5, 0.45]), None)
    if c is None:
        e = light * TRUE["light"] * (ex.strength_in(html_) if TRUE["obeys"] else 1.0)
        c = shown(colours.reshape(-1, 3), e.ravel(), 1.0).reshape(H, W, 3)
    im[is_body] = body
    if TRUE["cloth"]:
        im[is_cloth] = srgb(c)[is_cloth]
    return [Image.fromarray((im * 255).round().astype(np.uint8))] * 2


real_photographed, ex.photographed = ex.photographed, camera
TRUE.update(light=1.0, obeys=True, cloth=True)
plain = camera(None, ex.unlit(page), "unlit")[0]
seen = ex.cloth(plain)
inner = is_cloth.copy()
for _ in range(3):
    inner[1:-1, 1:-1] = inner[1:-1, 1:-1] & inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]
assert (seen == inner).all(), "points that are not cloth, or lie on its outline, are counted, or cloth is not"
kept_colours, colours = colours, np.broadcast_to(np.array([233, 233, 231]) / 255, (H, W, 3)) ** 2.2
assert (ex.cloth(camera(None, ex.unlit(page), "unlit")[0]) == inner).all(), "cloth of the page's own grey is not seen"
colours = kept_colours
with tempfile.TemporaryDirectory() as d:
    f = pathlib.Path(d) / "x.html"

    def tried(text, **how):
        TRUE.update({"light": 1.0, "obeys": True, "cloth": True} | how)
        f.write_text(text, encoding="utf-8", newline="")
        try:
            return ex.expose(f)[0]
        except ValueError:
            assert f.read_text(encoding="utf-8") == text, "a refused page was changed"
            return None

    middle = np.median(light[is_cloth])
    for text in (page, ex.exposed(page, 1.3)):
        want = rng.uniform(0.85, 1.2)
        got = tried(text, light=1 / (want * middle))
        assert got and abs(got / want - 1) < 0.03, f"strength {got}, the light needs {want:.3f}"
        assert abs(ex.strength_in(f.read_text(encoding="utf-8")) - got) < 1e-4
    assert tried(page, light=1 / (2.0 * middle)) is None and tried(page, light=1 / (0.5 * middle)) is None, "a page far off was taken"
    assert tried(page, light=1 / (1.2 * middle), obeys=False) is None, "a light that does not obey was taken"
    assert tried(page, cloth=False) is None, "a page without cloth was taken"

# (5)
for white in (243, 247, 251, 253, 255):
    colours = np.full((301, 3), float(ex.linear([[[white] * 3]])[0, 0, 0]))
    light = rng.uniform(0.95, 1.1) * rng.uniform(0.6, 1.2, 301)
    got = ex.solve(shown(colours, light, 1.0), colours)
    middle = np.median(shown(colours, light, got).max(1))
    assert abs(middle - min(0.90, colours[0, 0])) < 2e-3, f"white {white}: its middle is shown at {middle:.3f}"

assert ex.solve(np.zeros((301, 3)), np.zeros((301, 3))) == 1.0, "a pure black cloth"

# (6)
import gates
import pair
import product_build as pb

with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    (d / "viewer").mkdir()
    page_at = d / "viewer/m1.html"
    page_at.write_text("as it was", encoding="utf-8")
    seen = []

    def shots(name, folder, fixed=False, only=range(6)):
        seen.append((name, (d / f"viewer/{name}.html").read_text(encoding="utf-8"), tuple(only)))
        for k in only:
            Image.new("RGB", (4, 4), (k, 0, 0)).save(pathlib.Path(folder) / f"view_{k + 1}.png")

    real_shots, gates.shots = gates.shots, shots
    if FAULT == "side":
        gates.shots = lambda name, folder, only: shots(name, folder, only=(0, 1, 2)) or os.replace(folder / "view_2.png", folder / "view_3.png")
    got = real_photographed(page_at, "the page, lit", "lit")
    assert [p.getpixel((0, 0))[0] for p in got] == [0, 2], "not the front and the back"
    assert seen[0][1] == "the page, lit" and seen[0][0] != "m1" and [f.name for f in (d / "viewer").iterdir()] == ["m1.html"] and page_at.read_text() == "as it was"
    gates.shots = shots

    seen.clear()
    pair.ROOT = d
    (pair.kept("m1") / "viewer").mkdir(parents=True)
    (pair.kept("m1") / "viewer/m1.html").write_text("kept", encoding="utf-8")
    real_expose, ex.expose = ex.expose, lambda p: pathlib.Path(p).write_text("kept, its light set", encoding="utf-8")
    if FAULT == "unkept":
        pair.relit = lambda *a: None
    if FAULT == "again":
        ex.expose = lambda p: None
    filed = pair.kept("m1") / "evidence/page_m1.json"
    filed.parent.mkdir()
    gates.put(filed, {"garment": "g", "page": "p"})
    pair.again("m1")
    own = pair.kept("m1") / "viewer/m1.html"
    assert FAULT == "again" or own.read_text(encoding="utf-8") == "kept, its light set" and gates.load(filed) == {"garment": "g", "page": gates.sha([own])}, "the kept version would come back in its old light"
    assert not list(own.parent.glob("*.new"))
    if os.name == "nt":      # Windows lets nobody replace a page another program holds
        before = own.read_bytes()
        with open(own, "rb"):
            try:
                pair.again("m1")
                raise AssertionError("a kept page held open: nothing is said")
            except SystemExit as e:
                assert "close it" in str(e)
        assert own.read_bytes() == before and not list(own.parent.glob("*.new")) and not list((d / "viewer").glob("_kept_*"))
    assert [s[1] for s in seen] == ["kept, its light set"], "the kept version is photographed in its old light"
    ex.expose, gates.shots = real_expose, real_shots

text = pathlib.Path(pb.__file__).read_text(encoding="utf-8")
if FAULT == "build":
    text = text.replace("    if rc3 == 0:\n        rc4", "    if False:\n        rc4")
steps = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "steps")
from_ = next(k for k, n in enumerate(steps.body) if isinstance(n, ast.Assign) and "export_viewer.py" in ast.unparse(n))
for lit_ok in (True, False):      # steps() from the page's making on, with a shell and a report that only write down what they are told
    told, checks = [], []
    shell = lambda cmd, log: (told.append(cmd), (0 if lit_ok or "exposure.py" not in cmd else 1, "said"))[1]
    rep = type("Rep", (), {"check": lambda self, n, ok, why="": checks.append((n, ok)) or ok, "quality": {}, "entry": {}})()
    after = steps.body[from_:]
    stop = next(k for k, n in enumerate(after) if "gates.py page" in ast.unparse(n)) + 1
    run = ast.fix_missing_locations(ast.Module([ast.FunctionDef("run", ast.arguments([], [], None, [], [], None, []), after[:stop], [], type_params=[])], []))
    scope = {**vars(pb), "sh": shell, "rep": rep, "name": "m1", "out": "drape/out_m1", "shown": "b.npz", "d": pathlib.Path("."), "old": {"fabric": next(iter(pb.EDGE_MM)), "label": "x"},
             "q": str, "gate": type("G", (), {"result": lambda self: (0, "")})()}
    exec(compile(run, "steps", "exec"), scope)
    scope["run"]()
    at = {w: [k for k, c in enumerate(told) if w in c] for w in ("export_viewer.py", "exposure.py viewer/m1.html", "gates.py page m1")}
    order = [at["export_viewer.py"], at["exposure.py viewer/m1.html"]] + [at["gates.py page m1"]] * lit_ok
    assert all(len(x) == 1 for x in order) and order == sorted(order) and (lit_ok or not at["gates.py page m1"]), f"the light is not set between the page and its filing: {told}"
    assert (pb.LIT, lit_ok) in checks
assert pb.broken([{"name": pb.LIT, "ok": False, "detail": "x"}], {})[0] == "texture", "a light that cannot be set sends one back to the pattern"
print(f"seed {sys.argv[1] if len(sys.argv) > 1 else 0}: ok")
