"""viewer_light.py: python drape/test_viewer_light.py [seed]   (the bounced light itself: test_bounce.py)
(1) the pressed brightness keeps the dark half as it is, keeps every order, stays under 1 (FAULT=clip: cut off at 1);
(2) the shader's own text, worked out line by line, gives those numbers, the open sky's share and the sent light (FAULT=text: each of
    FAULTS planted in it must be caught);
(3) the page holds the sums, the lamps and the light from all round as they are here, each side of the cloth has its own share of the
    sky and its own sent light, the sent light is wired as in WIRES, and a page without a place for one of them is refused (FAULT=mark);
(4) packed: the sent light comes back from the whole numbers as it was, side by side (FAULT=pack);
(5) mean_colour: linear, and a picture's top row is what v near 1 shows (FAULT=upside)."""
import math
import os
import pathlib
import re
import sys

import numpy as np

import viewer_light as vl

FAULT = os.environ.get("FAULT", "")
NAMES = {"diffuseColor.rgb": "C", "reflectedLight.indirectDiffuse": "I", "outgoingLight.r": "O[0]", "outgoingLight.g": "O[1]",
         "outgoingLight.b": "O[2]", "outgoingLight": "O"}
FAULTS = (("clamp(SEEN, 0.0, 1.0)", "1.0"), ("reflectedLight.indirectDiffuse *= clamp(SEEN, 0.0, 1.0); ", ""), ("vSent * ", ""),
          ("BRDF_Lambert(diffuseColor.rgb)", "diffuseColor.rgb"), ("indirectDiffuse +=", "indirectDiffuse ="), ("max(outgoingLight.r", "min(outgoingLight.r"),
          (f"top > {vl.KNEE}", "top > 0.3"), ("exp(-(", "exp((("), (" / top;", ";"), ("float top", "flot top"))
WIRES = (("vSky = sky; vSent = SENT * MOST;", 1), ("MOST: d.most.toFixed(6)", 2), ("(SKY, GROUND, ROUND)", 1), ("m is meshes[0])", 1), ("] = packed(x)", 1),
         ('g.setAttribute(["sentOut", "sentIn"][k], new THREE.BufferAttribute(dec(side, Uint16Array), 3, true))', 1),
         ("attribute vec3 SENT; varying vec3 vSent;", 1), ('n_, m["own"] if "own" in m else mean_colour(m["col"], m.get("uv"), texture_of(m))', 1))      # text, and how often it is there
MARKS = ("HEMILIGHT", "LAMPSJSON", "BOUNCEGLSL", "PRESSGLSL")


def worked_out(text, **values):
    """the shader's statements run in Python; a word this does not know is an error, as it is on the graphics card"""
    for a, b in NAMES.items():
        text = text.replace(a, b)
    for line in filter(None, (s.strip() for s in text.split(";"))):
        line = re.sub(r"^(float|vec3) (?=\w+ =)", "", line)
        exec(re.sub(r"^if \((\w+ > [\d.]+)\) ", r"if \1: ", line), KNOWN, values)
    return values


KNOWN = {"clamp": np.clip, "min": np.minimum, "max": np.maximum, "exp": np.exp, "vec3": lambda x: np.full(3, x), "BRDF_Lambert": lambda c: c / math.pi}


def shader(r, bounce, press):
    """(2) an error message, or None"""
    for _ in range(200):
        o, c, i, sent = r.uniform(0, 1), r.uniform(0, 1, 3), r.uniform(0, 1, 3), r.uniform(0, 3, 3)
        out = r.uniform(0, 1, 3) * r.choice([0.5, 3.0])
        try:
            got = worked_out(bounce, SEEN=o, vSent=sent, C=c, I=i.copy())["I"]
            shown = worked_out(press, O=out.copy())["O"]
        except (SyntaxError, NameError) as e:
            return f"not a shader: {e}"
        if np.abs(got - (i * o + sent * c / math.pi)).max() > 1e-3:
            return f"open {o:.2f}: another light"
        if np.abs(shown - out * vl.pressed(out.max()) / out.max()).max() > 1e-3:
            return f"brightness {out.max():.2f} pressed otherwise"
    return None


def sums(r):
    """(1)"""
    x = np.sort(r.uniform(0, 3, 400))
    y = np.array([min(v, 1.0) if FAULT == "clip" else vl.pressed(v) for v in x])
    assert (np.diff(y) > 0).all() and y.max() < 1, "(1) two brightnesses shown as one"
    assert np.allclose(y[x <= vl.KNEE], x[x <= vl.KNEE]), "(1) the dark half changed"
    assert abs(vl.pressed(vl.KNEE + 1e-6) - vl.KNEE) < 1e-5, "(1) a step at the knee"


def page():
    """(3)"""
    text = (pathlib.Path(__file__).parent / "export_viewer.py").read_text(encoding="utf-8")
    assert all(text.count(m) == 1 for m in MARKS), "(3) export_viewer.py lacks a place for the light"
    front, back = (text.index(f'defines = {{SEEN: "vSky.{k}", SENT: "sent{side}"') for k, side in (("x", "Out"), ("y", "In")))
    assert text.rindex("side: THREE.", 0, front) == text.index("side: THREE.FrontSide"), "(3) the front with another side's sky"
    assert "side: THREE.BackSide" in text[front:back], "(3) the inside with the other side's sky"
    for wire, times in WIRES:
        assert text.count(wire) == times, f"(3) not wired: {wire}"
    made = vl.page(" ".join(MARKS))
    above, below = (", ".join([str(k)] * 3) for k in (vl.SKY, vl.GROUND))      # the light from above comes first in three.js
    lamp = f"new THREE.HemisphereLight(new THREE.Color({above}), new THREE.Color({below}), {vl.ROUND})"
    assert vl.BOUNCE in made and vl.PRESS in made and str(vl.LAMPS) in made and lamp in made, "(3) the light is not in the page"
    for m in MARKS:
        try:
            vl.page(" ".join(MARKS if FAULT == "mark" else [k for k in MARKS if k != m]))
        except ValueError:
            continue
        raise AssertionError(f"(3) a page without the place for {m} was taken")


def colour(r):
    """(5)"""
    rows = np.array([[200, 40, 10], [30, 90, 250]])
    image = np.repeat(rows[:, None], 8, 1).repeat(4, 0).astype(np.uint8)
    linear = np.array([[((k / 255 + 0.055) / 1.055) ** 2.4 if k > 10 else k / 255 / 12.92 for k in row] for row in rows])
    for row, v in ((0, r.uniform(0.6, 1, 20)), (1, r.uniform(0, 0.4, 20))):
        uv = np.c_[r.random(20), 1 - v if FAULT == "upside" else v]
        assert np.allclose(vl.mean_colour(np.zeros((20, 3)), uv, image), linear[row]), "(5) the picture is read elsewhere"
        assert np.allclose(vl.mean_colour(np.tile(rows[row], (5, 1))), linear[row]), "(5) the colour is not linear"
    image[:, 4:] = 255      # and left of it what u near 0 shows
    uv = np.c_[r.uniform(0, 0.4, 20), r.uniform(0.6, 1, 20)]
    assert np.allclose(vl.mean_colour(np.zeros((20, 3)), uv, image), linear[0]), "(5) the picture is read from another column"


def main(seed):
    r = np.random.default_rng(seed)
    sums(r)
    assert (wrong := shader(r, vl.BOUNCE, vl.PRESS)) is None, f"(2) {wrong}"
    for a, b in FAULTS:
        assert (vl.BOUNCE + vl.PRESS).count(a) == 1, f"(2) the fault {a} cannot be planted"
        bad = (vl.BOUNCE, vl.PRESS) if FAULT == "text" else (vl.BOUNCE.replace(a, b), vl.PRESS.replace(a, b))
        assert shader(r, *bad) is not None, f"(2) {b!r} for {a!r} was not seen"
    page()
    colour(r)
    sent = r.uniform(0, 5, (50, 2, 3))
    out, in_, most = vl.packed(sent)
    if FAULT == "pack":
        out, in_ = in_, out
    assert np.abs(np.stack([out, in_], 1) / 65535 * most - sent).max() < 1e-4, "(4) another light comes back"
    assert out.dtype == np.uint16 and vl.packed(sent * 0)[2] > 0 and len(vl.packed(sent[:0])[0]) == 0, "(4) not whole numbers, or 0 / 0"
    print(f"seed {seed}: ok")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
