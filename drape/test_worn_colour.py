"""worn_colour.py on drawn worn photos (a tee, bare arms beside it, a print, a wall, trousers of a like hue that touch the tee, a
smaller person in the cloth's hue; another lamp's tint; folds that shade the cloth 3 to 4 times):
  (1) property: how the cloth's colour follows the light is found to 0.12 in each channel, whatever the tint
  (2) property: 0.8 of the cloth's upper part is found, and no more than 0.03 of what is found is skin, trousers or the other person
  (3) property: one photo of four that says something else changes nothing; when no more than half agree the answer is 1, 1, 1
  (4) property: 1, 1, 1 too for a greyish or skin-coloured cloth, for one photo alone, in even light, with the cloth tiny, and without worn photos;
      a photo that is not there or is no picture, and a broken list, are told of in words
  (5) property: with a black belt, or one of a hue 38 deg off, between the tee and trousers of a like hue nothing is found, or the tee
Run: PYTHONPATH=".pylib;drape" python drape/test_worn_colour.py [seed]      FAULT=
     skin|narrow|mean|any|grey|tiny|tan|whole|others|one|belt|red|again plants a fault"""
import colorsys
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import worn_colour as w

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
LUM = np.array([0.2126, 0.7152, 0.0722])
linear = lambda s: np.where(s <= 10.31, s / 3294.6, ((s / 255 + 0.055) / 1.055) ** 2.4)
shown = lambda z: 255 * np.clip(np.where(z <= 0.0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - 0.055), 0, 1)


def faults():
    if FAULT == "skin":      # all of the wide search kept
        w.CLOSE, w.SKIN = 999.0, 234.0
    if FAULT == "narrow":      # the flat photo's hue only
        w.HUE = 8.0
    if FAULT == "mean":
        w.np = type("N", (), {"__getattr__": lambda _, k: np.mean if k == "median" else getattr(np, k)})()
    if FAULT == "any":
        w.AGREE = 99.0
    if FAULT == "grey":
        w.GREY = 0.0
    if FAULT == "tan":      # brown and camel read like any colour
        w.SKINS, w.DULL = (54.0, 54.0), (54.0, 0.0)
    if FAULT == "whole":      # trousers and all
        w.length_by_width = lambda folder: 99.0
    if FAULT == "others":      # every piece of the hue
        w.pieces = lambda m: (m, False)
    if FAULT == "belt":
        w.STACKED = 9.0
    if FAULT == "again":      # two garments told only at the first, wide hue
        pieces, skin, calls = w.pieces, w.like_skin, []
        w.like_skin = lambda *a: calls.clear() or skin(*a)
        w.pieces = lambda m: (pieces(m)[0], not calls and pieces(m)[1], calls.append(1))[:2]
    if FAULT == "red":      # refused like skin, as at first
        w.SKINS = (20.0, 85.0)
    if FAULT == "one":
        w.FEWEST = 1
    if FAULT == "tiny":
        w.LARGE = 0.0


def cloth_colour(r):
    """sRGB of a dyed cloth, no yellow, orange or dull red (as skin) and none so pale or dark that a channel leaves the picture"""
    if r.random() < 0.2:      # plain red, 25 to 35 deg
        return np.array([r.uniform(150, 200), r.uniform(28, 42), r.uniform(38, 48)])
    hue = r.choice([r.uniform(0.27, 0.72), r.uniform(0.90, 0.985)])
    c = 255 * np.array(colorsys.hsv_to_rgb(hue, r.uniform(0.35, 0.7), r.uniform(0.45, 0.65)))
    L = w.lab(c)[0, 0]
    hue, chroma = np.degrees(np.arctan2(L[2], L[1])), np.hypot(L[1], L[2])
    return c if chroma > 21 and not 24 < hue < 86 else cloth_colour(r)


def turned(colour, deg):
    """sRGB of the colour with its hue turned away from skin"""
    L = w.lab(colour)[0, 0]
    hue = np.degrees(np.arctan2(L[2], L[1]))
    way = np.radians(deg if (hue - w.SKIN) % 360 < 180 else -deg)
    ab = [L[1] * np.cos(way) - L[2] * np.sin(way), L[1] * np.sin(way) + L[2] * np.cos(way)]
    return 255.0 * cv2.cvtColor(np.float32([[[L[0], *ab]]]), cv2.COLOR_LAB2RGB)[0, 0]


def exponents(r, colour):
    """paler in the light: the weak channels follow it more, the strong ones less, their brightness as the light"""
    lin = linear(colour)
    e = 1 + r.uniform(0.05, 0.35) * (np.log(lin.mean()) - np.log(lin))
    return np.clip(e, 0.6, 1.4)


def photo(r, colour, e, dark=None, size=1.0, tint=None, belt=None):
    """(picture, where the cloth is, where skin is)"""
    H, W = 600, 440
    y, x = np.mgrid[0:H, 0:W]
    hem = 260 + 150 * size if belt is None else 240      # over a belt a short tee, so that the trousers are the larger piece
    tee = (abs(x - W / 2) < 110 * size) & (y > 260 - 150 * size) & (y < hem)
    skin = (abs(abs(x - W / 2) - 131 * size) < 22 * size) & (abs(y - 300) < 170 * size)
    folds = np.kron(gaussian_filter(r.normal(size=(H // 4, W // 4)), (15, 3.5)), np.ones((4, 4)))
    low, high = np.quantile(folds[tee], [0.05, 0.95])
    folds = np.clip((folds - low) / (high - low), -0.1, 1.1)
    light = np.exp(-np.log(dark or r.uniform(3, 4)) * folds)[..., None]
    tint = r.uniform(0.8, 1.2, 3) if tint is None else tint
    out = np.ones((H, W, 3)) * linear(np.array([225, 226, 224.0]))
    legs = (abs(x - W / 2) < 90 * size) & (y >= hem) & (y < 260 + 320 * size)
    out[legs] = (linear(colour * [0.7, 0.8, 0.75]) * light)[legs]
    if belt is not None:
        waist = legs & (y < hem + 22)
        out[waist] = (linear(belt) * light)[waist]
    near = (x < 60) & (abs(y - 120) < 100)
    out[near] = (linear(np.minimum(colour * 1.25, 250)) * light)[near]
    own = linear(colour) * light ** e
    out[tee] = own[tee]
    out[skin] = (linear(np.array([205, 150, 122.0])) * light)[skin]
    ink = tee & (abs(y - 200) < 14 * size) & (abs(x - W / 2) < 50 * size)
    out[ink] = 0.02
    a = shown(np.stack([gaussian_filter(out[..., c] * tint[c], 0.6) for c in range(3)], 2)) + r.normal(0, 1.2, (H, W, 1))
    return np.clip(a, 0, 255), tee & ~ink & (y < 260 + 60 * size), skin | legs | near


def folder(d, pictures):
    for i, a in enumerate(pictures):
        Image.fromarray(a.astype(np.uint8)).save(d / f"{i}.png", compress_level=0)
    (d / "chart.json").write_text(json.dumps({"sizes": {"M": {"총장": 66.0, "어깨너비": 50.0, "소매길이": 0.0}}}), encoding="utf-8")
    (d / "worn.json").write_text(json.dumps({"worn": [f"{i}.png" for i in range(len(pictures))]}), encoding="utf-8")
    return d


def against_brightness(colour, e):
    """the exponents as they are read: against the cloth's brightness, not the lamp's"""
    l = np.linspace(-1.4, 0, 50)[:, None]
    lin = linear(colour) * np.exp(l * e)
    b = np.log(lin @ LUM)
    return np.clip([np.polyfit(b, np.log(lin[:, c]), 1)[0] for c in range(3)], 0.5, 1.5)      # light_colour's own limits


def said(r, d):
    colour = cloth_colour(r)
    e = exponents(r, colour)
    want = against_brightness(colour, e)
    many = [photo(r, colour, e) for _ in range(3)]
    for a, tee, skin in many[:1]:
        got = w.cloth_in(a, colour, 1.32)
        if (got & tee).sum() < 0.8 * tee.sum() or (got & skin).sum() > 0.03 * max(got.sum(), 1):
            most = max(got.sum(), 1)
            return f"(2) {(got & tee).sum() / tee.sum():.2f} of the cloth found, {(got & skin).sum() / most:.2f} of it not the cloth, colour {colour.round()}"
    for belt in (np.full(3, 25.0), turned(colour, 38)):
        a, tee, other = photo(r, colour, e, belt=belt)
        got = w.cloth_in(a, colour, 130 / 220)
        if (got & other).sum() > 0.03 * got.sum():
            return f"(5) {(got & other).sum() / got.sum():.2f} of what is found over a belt {belt.round()} is trousers, colour {colour.round()}"
    three = w.follows(folder(d, [m[0] for m in many]), colour)
    if abs(three - want).max() > 0.12:
        return f"(1) follows by {want.round(2)}, read {three.round(2)}, colour {colour.round()}"
    odd = photo(r, colour, 2 - e if abs(e - 1).max() > 0.2 else e + [0.4, -0.4, 0.4])[0]
    if abs(w.follows(folder(d, [m[0] for m in many] + [odd]), colour) - three).max() > 0.12:
        return "(3) one odd photo of four moved the answer"
    both = w.follows(folder(d, [many[0][0], odd]), colour)
    each = [w.read(d / f"{i}.png", colour, 1.32) for i in range(2)]
    if all(x is not None for x in each) and abs(each[0] - each[1]).max() > 0.45 and not (both == 1).all():
        return "(3) two photos that say opposite things were believed"
    grey = np.full(3, r.uniform(60, 180)) + r.uniform(-8, 8, 3)
    if not (w.follows(folder(d, [photo(r, grey, np.array([0.8, 1.1, 1.3]))[0] for _ in range(2)]), grey) == 1).all():
        return "(4) a grey cloth was read"
    if not (w.follows(folder(d, [photo(r, colour, e, dark=1.5)[0] for _ in range(2)]), colour) == 1).all():
        return "(4) read in even light"
    if not (w.follows(folder(d, [photo(r, colour, e, size=0.15)[0] for _ in range(2)]), colour) == 1).all():
        return "(4) read off a tiny tee"
    return alone(r, d, colour, e, many[0][0])


def alone(r, d, colour, e, one):
    """(4), the rest: too few photos, none, one not there, a cloth like skin"""
    if not (w.follows(folder(d, [one]), colour) == 1).all():
        return "(4) one photo alone was believed"
    tan = np.array([150, 105, 75.0]) * r.uniform(0.7, 1.2)
    if not (w.follows(folder(d, [photo(r, tan, np.array([0.85, 1.1, 1.3]))[0] for _ in range(2)]), tan) == 1).all():
        return "(4) a cloth like skin was read"
    (d / "1.png").write_text("no picture")
    for broken in (lambda: None, (d / "0.png").unlink, lambda: (d / "worn.json").write_text("[]"), lambda: (d / "worn.json").write_text('{"worn": "0.png"}')):
        broken()
        try:
            w.follows(d, colour)
            return "(4) a photo that is no picture or not there, or a broken list, was passed over"
        except SystemExit:
            pass
    (d / "worn.json").write_text('{"creases": 0.3}', encoding="utf-8")
    if not (w.follows(d, colour) == 1).all():
        return "(4) read without a list of photos"
    (d / "worn.json").unlink()
    return None if (w.follows(d, colour) == 1).all() else "(4) read without worn photos"


def green(r):
    """(2) on the green tee as its shop's other lamp showed it: red 0.85 and blue 1.3 times the flat photo's, 30 deg of hue"""
    colour = np.array([148, 192, 166.0])
    a, tee, _ = photo(r, colour, np.array([1.4, 0.93, 1.04]), tint=np.array([0.85, 1.0, 1.3]))
    found = (w.cloth_in(a, colour, 1.32) & tee).sum() / tee.sum()
    return None if found > 0.8 else f"(2) {found:.2f} of the green tee found in another light"


def main():
    faults()
    bad = [s for s in [green(np.random.default_rng([SEED, 99]))] if s]
    for case in range(12):
        with tempfile.TemporaryDirectory() as t:
            if s := said(np.random.default_rng([SEED, case]), Path(t)):
                bad.append(f"case {case}: {s}")
    for b in bad[:4]:
        print("FAIL", b)
    print("PASS" if not bad else f"{len(bad)} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
