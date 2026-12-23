"""How the cloth's colour follows the light, read off the photos of the garment worn: python drape/worn_colour.py products/<name> <red,green,blue of the cloth>
Cloth in shade is more deeply coloured than lit cloth. A flat photo in even light does not show how much (cloth_pieces.light_colour gives 1, 1, 1 then) and
the green tee's folds were grey, "dirty"; with the colour read off its worn photos they were dyed cotton (blind pair 6-0, 2026-12-23)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label

import cloth_pieces as cp

HUE = 50.0      # deg round the cloth's hue in the flat photo that are still this cloth: another lamp turned the green tee by 30, its lit side by more
CLOSE = 28.0      # deg round the middle hue of what was found so, and no more than half the way to skin
FAINT = 0.45      # of its chroma, and more, where it is as light; less in shade, more where lighter (a tinted wall was found instead)
GREY = 20.0      # a cloth of less chroma is not told from a wall in tinted light
SKIN, SKINS, DULL = 54.0, (40.0, 85.0), (25.0, 35.0)      # deg: skin; hues like it; from this hue on too if of less chroma: not told from arms and face
TALL = 0.35      # of its width, sleeve end to sleeve end, a tee's upper part is surely tee: where the chart does not say how long it is
STACKED = 0.2      # another piece so large, against the largest, over or under it is another garment: which is the tee is not guessed
LARGE = 0.02      # of the photo
AGREE = 0.2      # so near the middle one, in each channel, most of the photos lie: one alone may be off (a phone in a dim room) and is not believed
FEWEST = 2      # photos that tell
LONG = 1200


def lab(a):
    a = np.asarray(a, np.float32) / 255
    return cv2.cvtColor(a.reshape(-1, 1, 3) if a.ndim == 1 else a, cv2.COLOR_RGB2LAB)


def like_skin(own, chroma):
    """a cloth of this hue (deg) and chroma"""
    return SKINS[0] < own < SKINS[1] or DULL[0] < own < SKINS[1] and chroma < DULL[1]


def pieces(m):
    """(the largest piece, whether another garment of like hue is over or under it)"""
    at, n = label(m)
    if not n:
        return m, False
    size = np.bincount(at.ravel())
    size[0] = 0
    most = size.argmax()
    across = (at == most).any(0)
    for k in np.nonzero(size > STACKED * size[most])[0]:
        other = (at == k).any(0)
        if k != most and (other & across).sum() > 0.5 * min(other.sum(), across.sum()):
            return at == most, True
    return at == most, False


def upper(m, tall):
    """the top of the piece m, down to `tall` of its width"""
    if not m.any():
        return m
    y, x = np.nonzero(m)
    low = y.min() + tall * (np.quantile(x, 0.99) - np.quantile(x, 0.01))
    return m & (np.arange(len(m))[:, None] < low)


def cloth_in(a, colour, tall=TALL):
    """where the photo shows the cloth of a top: the upper part of the largest piece of its hue, print and holes left out. Nowhere if it cannot be told"""
    c, L = lab(np.asarray(colour, float))[0, 0], lab(a)
    chroma = np.hypot(c[1], c[2])
    own = np.degrees(np.arctan2(c[2], c[1]))
    nowhere = np.zeros(L.shape[:2], bool)
    if chroma < GREY or like_skin(own, chroma):
        return nowhere
    hue = np.degrees(np.arctan2(L[..., 2], L[..., 1]))
    off = lambda to: (hue - to + 180) % 360 - 180
    strong = np.hypot(L[..., 1], L[..., 2]) > FAINT * chroma * np.clip(L[..., 0] / c[0], 0.3, 3)
    m, two = pieces(strong & (abs(off(own)) < HUE))
    m = upper(m, tall)
    if two or not m.any():
        return nowhere
    close = min(CLOSE, abs((own - SKIN + 180) % 360 - 180) / 2)      # this camera's hue of the cloth, and nothing else beside it
    m, two = pieces(strong & (abs(off(own + np.median(off(own)[m]))) < close))      # a belt of a hue between may have joined two
    return nowhere if two else binary_erosion(upper(m, tall), iterations=3)


def read(photo, colour, tall=TALL):
    """the exponents of one photo, None where it does not tell: too little of the cloth, or too even a light"""
    try:
        im = Image.open(photo).convert("RGB")
    except (OSError, ValueError) as e:
        raise SystemExit(f"a worn photo cannot be read: {e}") from None
    im.thumbnail((LONG, LONG))
    a = np.asarray(im, float)
    m = cloth_in(a, colour, tall)
    if m.mean() < LARGE or not m.any():
        return None
    e = cp.light_colour(a, m, sigma=3)
    return None if (e == 1).all() else e


def length_by_width(folder):
    """a top's length over its width from sleeve end to sleeve end, by its chart: however the arms are held it reaches at least so far down"""
    f = folder / "chart.json"
    sizes = json.loads(f.read_text(encoding="utf-8")).get("sizes", {}).values() if f.exists() else []
    all_ = [s["총장"] / (s["어깨너비"] + 2 * s["소매길이"]) for s in sizes if {"총장", "어깨너비", "소매길이"} <= set(s)]
    return min(all_, default=TALL)


def listed(folder):
    """the worn photos worn.json names"""
    f = folder / "worn.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    names = (d.get("worn") or []) if isinstance(d, dict) else None
    if not isinstance(names, list):
        raise SystemExit(f'{f} should read {{"worn": ["src/...", ...]}}')
    photos = [folder / p.replace("\\", "/") for p in names]
    if gone := [str(p) for p in photos if not p.is_file()]:
        raise SystemExit(f"{f} names photos that are not there: {', '.join(gone)}")
    return photos


def follows(folder, colour):
    """the middle of the worn photos' exponents, 1, 1, 1 where fewer than two tell or most of them lie elsewhere"""
    folder = Path(folder)
    tall = length_by_width(folder)
    got = [e for e in (read(p, colour, tall) for p in listed(folder)) if e is not None]
    if len(got) < FEWEST:
        return np.ones(3)
    middle = np.median(got, 0)
    return middle if np.mean(abs(np.array(got) - middle).max(1) < AGREE) > 0.5 else np.ones(3)


if __name__ == "__main__":
    print(follows(sys.argv[1], [float(v) for v in sys.argv[2].split(",")]).round(2))
