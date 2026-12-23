"""How strongly the light falls on the cloth of one page, set so that the garment, seen from the front and the back, is as bright as its own photograph.
One strength for every garment showed the green tee an eighth too bright ("minty", four judges) and, turned down for it, the white and the burgundy one
darker than their photographs (code review, 2026-12-23). The texture holds the photo's colours, so a second, unlit picture of the page says how bright each
point should be. The body and the light on it stay as they are, and so does the little light the cloth sends on (bounce.py).

  python drape/exposure.py viewer/<name>.html      photographs the page (server on 8765), writes the strength into it, photographs it again and checks it: 0, or 1 and why"""
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

import viewer_light as vl

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
MOST = 1.4      # a page further off than this has a wrong texture or a wrong light: turning the lamps up would only hide it
NEAR = 0.02
WHITE = 0.90      # the brightest channel of the middle point is not driven above this (linear; 243 of 255): nearer to 1 the brightness curve is flat, and a tee
#                   photographed at 251 got its photo's white and lost its folds, half its front burnt out (code review, 2026-12-23)
GROUND, UNLIT_GROUND = "scene.background = new THREE.Color(0xe9e9e7);", "scene.background = new THREE.Color(0xff00ff);"
FIGURE = "몸"
KEY, KEY_NAMED = "JSON.stringify([d.light, !!d.ink])", "JSON.stringify([d.name, d.light, !!d.ink])"      # body and cloth are not drawn with one program any more
PRESS = '"float top = max('
MESH = "  const m = new THREE.Mesh(g, mat);"
STRENGTH = re.compile(r'\(d\.name === "' + FIGURE + r'" \? "" : "outgoingLight \*= ([0-9.]+); "\) \+ (?="float top = max\()')


def renewed(html):
    """a page from before 2026-12-21 has no brightness curve and no place for the strength: it gets both, so that a kept version is compared in the same light"""
    if PRESS in html or "vSent" in html or html.count(MESH) != 1:      # vSent: the bounced light, of the same day as the curve
        return html
    late = ('  { const before = mat.onBeforeCompile; mat.onBeforeCompile = s => { before(s); s.fragmentShader = s.fragmentShader.replace("#include <opaque_fragment>", "'
            + vl.PRESS + '\\n#include <opaque_fragment>"); }; mat.customProgramCacheKey = () => ' + KEY + "; }\n")
    return html.replace(KEY, '"replaced below"').replace(MESH, late + MESH)


def exposed(html, strength):
    """the page with the light on its cloth so strong (1: as the lamps give it); a strength written before is replaced"""
    html = STRENGTH.sub("", renewed(html)).replace(KEY_NAMED, KEY)
    if html.count(PRESS) != 1 or html.count(KEY) != 1:
        raise ValueError("not a page export_viewer.py wrote: the place for the light's strength is missing")
    return html.replace(KEY, KEY_NAMED).replace(PRESS, f'(d.name === "{FIGURE}" ? "" : "outgoingLight *= {strength:.4f}; ") + ' + PRESS)


def strength_in(html):
    found = STRENGTH.search(html)
    return float(found[1]) if found else 1.0


def unlit(html):
    """the page with its cloth in the texture's own colours, and its body and the ground in one colour no cloth has"""
    html = exposed(html, 1.0)
    end = " / top;\\n#include <opaque_fragment>\");"
    if html.count(end) != 1 or html.count(GROUND) != 1:
        raise ValueError("not a page export_viewer.py wrote: the end of the light's sums, or the ground, is missing")
    return html.replace(GROUND, UNLIT_GROUND).replace(end, ' / top; " + (d.name === "' + FIGURE + '" ? "outgoingLight = vec3(1.0, 0.0, 1.0);" : "outgoingLight = diffuseColor.rgb;") + "' + end[7:])


def linear(im):
    c = np.asarray(im, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def cloth(plain):
    """the points of the unlit picture that are cloth, away from every outline (the ground is darker where the floor's shadow lies)"""
    p = np.asarray(plain, int)
    other = (p[..., 1] <= 12) & (np.abs(p[..., 0] - p[..., 2]) <= 6) & (p[..., 0] >= 170)
    return binary_erosion(~other, iterations=3)


def share(lit, plain, strength=1.0):
    """how bright the middle one of the points is beside its own colour, were the light `strength` times what it is in `lit` (both linear, n x 3)"""
    top, now = brightness(lit, strength)
    of = np.array([0.2126, 0.7152, 0.0722])
    return float(np.median((lit @ of) * now / top / np.maximum(plain @ of, 1e-4)))


def brightness(lit, strength):
    """the brightest channel of each point as it is in `lit`, and as it would be"""
    top = np.clip(lit.max(1), 1e-6, None)
    k, room = vl.KNEE, 1 - vl.KNEE
    before = np.where(top <= k, top, k - room * np.log(np.clip(1 - (top - k) / room, 1e-6, None)))
    want = strength * before
    return top, np.where(want <= k, want, k + room * (1 - np.exp(-(want - k) / room)))


def solve(lit, plain):
    """the strength at which that share is 1, or the one at which the middle point is as bright as WHITE, if that is less"""
    if np.median(plain.max(1)) <= 0:      # black: no light changes it
        return 1.0
    low, high = 1 / 8, 8.0
    for _ in range(40):
        mid = (low * high) ** 0.5
        low, high = (mid, high) if share(lit, plain, mid) < 1 and np.median(brightness(lit, mid)[1]) < WHITE else (low, mid)
    return mid


def photographed(page, html, out):
    """the page's front and back (views 1 and 3) as linear points"""
    import gates
    tmp = page.with_name(f"_{out}_{page.stem}.html")
    tmp.write_text(html, encoding="utf-8", newline="")
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            d = pathlib.Path(d)
            gates.shots(tmp.stem, d, only=(0, 2))
            return [Image.open(d / f"view_{k}.png").convert("RGB") for k in (1, 3)]
    finally:
        tmp.unlink()


def expose(page):
    """writes the strength into the page; (strength, how bright the cloth then is beside its photo's colours)"""
    page = pathlib.Path(page).resolve()
    html = page.read_text(encoding="utf-8")
    plain = photographed(page, unlit(html), "unlit")
    masks = [cloth(p) for p in plain]
    if min(m.sum() for m in masks) < 5000:
        raise ValueError("no cloth to be seen from the front or the back")
    points = lambda pictures: np.concatenate([linear(p)[m] for p, m in zip(pictures, masks)])
    want = points(plain)
    alone = points(photographed(page, exposed(html, 1.0), "lit"))
    strength = solve(alone, want)
    if not 1 / MOST <= strength <= MOST:
        raise ValueError(f"the light would have to be {strength:.2f} times as strong for the cloth to look like its photo: something else is wrong")
    done = exposed(html, strength)
    got = share(points(photographed(page, done, "lit")), want)
    if abs(got - share(alone, want, strength)) > NEAR:
        raise ValueError(f"with the light {strength:.3f} times as strong the cloth is {got:.3f} times as bright as its photo, not {share(alone, want, strength):.3f}")
    page.write_text(done, encoding="utf-8", newline="")
    return strength, got


if __name__ == "__main__":
    try:
        print("the light on the cloth %.3f times as strong: %.3f times as bright as its photo" % expose(sys.argv[1]))
    except (ValueError, OSError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"{sys.argv[1]}: {e}")
