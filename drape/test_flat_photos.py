"""The photo finder on drawn product pages:
  (1) property: a garment on a long detail image is found, alone in its photo, whatever its place, size, colours and the
      plain space round it (from 2 % of the width up)
  (2) property: the same where each photo has a ground of its own on the page, with or without page beside and below it
  (3) property: a garment cut off by its photo's edge is not taken for a whole one, where that edge shows on the page,
      with or without page beside and below it
  (4) property: two garments in one photo, side by side or under each other, come out as a photo of one each, however
      they fill their boxes and though a box holds a corner of the other
  (6) property: what is cut up is never lost: two garments too narrow for a photo each, one garment parted by a band of the
      ground's colour: the whole photo stays a candidate
  (7) property: photos as wide as the page, of another ground, fill most of a long image: a garment on the page itself between
      them is found all the same
  (8) property: a plain banner taller than all of the page's gaps is not taken for the page (outside review, 2026-12-21). FAULT=banner, FAULT=writing
  (5) a garment that reaches round another to the photo's edges: the search ends, with each alone and the whole photo
Run: PYTHONPATH=".pylib;drape" python drape/test_flat_photos.py
"""
import os
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as nd

import flat_photos as fp

SEED = int(os.environ.get("SEED", 0))
BODY = [(0.3, 0), (0.7, 0), (1, 0.75), (0.85, 0.85), (0.72, 0.4), (0.72, 1), (0.28, 1), (0.28, 0.4), (0.15, 0.85), (0, 0.75)]
WIDE = [(0.25, 0), (0.75, 0), (1, 0.3), (1, 1), (0, 1), (0, 0.3)]      # a knit laid flat: 0.85 of its box


def colours(r):
    """a light ground and a cloth clearly unlike it"""
    ground = int(r.integers(215, 256))
    cloth = tuple(int(x) for x in r.integers(20, 170, 3))
    return (ground,) * 3, cloth


def draw(d, x, y, w, h, cloth, body=BODY):
    d.polygon([(x + a * w, y + b * h) for a, b in body], fill=cloth)


def found(page):
    t = pathlib.Path(tempfile.mkdtemp())
    page.save(t / "long.png")
    return [np.asarray(Image.open(c[0]).convert("RGB")) for c in fp.flat_candidates([t / "long.png"], t)]


def shows(photos, cloth, w, h, near=3):
    """how many of the photos hold this garment whole, at its size give or take near"""
    n = 0
    for a in photos:
        ys, xs = np.nonzero((np.abs(a.astype(int) - cloth).sum(2) < 12))
        n += len(ys) > 0 and abs(np.ptp(xs) - w) <= near and abs(np.ptp(ys) - h) <= near
    return n


def on_the_page(r):
    """two garments under each other on the page's own ground"""
    ground, a = colours(r)
    b = tuple(255 - x if abs(255 - 2 * x) > 60 and 255 - x < 170 else (x + 60) % 170 for x in a)
    width = int(r.integers(700, 1100))
    w, h = int(width * r.uniform(0.6, 0.9)), int(width * r.uniform(0.6, 0.9))
    gap = int(width * r.uniform(0.02, 0.4)) + 8
    body = (BODY, WIDE)[int(r.integers(2))]
    page = Image.new("RGB", (width, 4 * gap + 2 * h + width), ground)
    d = ImageDraw.Draw(page)
    x = int(r.integers(8, width - w - 8))
    draw(d, x, gap, w, h, a, body)
    draw(d, x, 2 * gap + h, w, h, b, body)
    return page, [(a, w, h), (b, w, h)]


def on_panels(r, cut=False, photos=2):
    """each garment in a photo of its own ground, the photos on a page of another: a long page, or with one photo a square one"""
    ground, cloth = colours(r)
    ground = tuple(min(x, 240) for x in ground)      # nearer to white, the photo's edge does not show on the page
    width = int(r.integers(700, 1100))
    side = int(width * r.uniform(0.05, 0.15))
    beside, below = side * int(r.integers(2)) if photos > 1 else side, side * int(r.integers(2)) if photos > 1 else side
    pw, ph = width - 2 * beside, int(width * r.uniform(0.9, 1.2))
    page = Image.new("RGB", (width, photos * (ph + side) + below), "white")
    d = ImageDraw.Draw(page)
    w, h = int(pw * r.uniform(0.6, 0.85)), int(ph * r.uniform(0.6, 0.85))
    for k in range(photos):
        photo = Image.new("RGB", (pw, ph), ground)
        x, y = int(r.integers(10, pw - w - 10)), int(r.integers(10, ph - h - 10))
        if cut:      # its neck above the photo, or no more than the tip of a sleeve beside it
            x, y = (x, -h // 4) if k else (-8, y)
        draw(ImageDraw.Draw(photo), x, y, w, h, cloth)
        page.paste(photo, (beside, side + k * (ph + side)))
    return page, (cloth, w, h), ground


def two_in_one(r):
    """two garments in one square photo, 12 px or more between them"""
    ground, a = colours(r)
    b = tuple((x + 70) % 170 for x in a)
    size, gap = 1500, int(r.integers(20, 120))
    w, h = int(r.integers(550, 650)), int(r.integers(550, 650))
    page = Image.new("RGB", (size, size), ground)
    d = ImageDraw.Draw(page)
    body = (BODY, WIDE)[int(r.integers(2))]
    along, across = (size - gap - 2 * (w, h)[k := int(r.integers(2))]) // 2, int(r.integers(20, 800))
    step = (w, h)[k] + gap
    for n, cloth in enumerate((a, b)):
        x, y = (along + n * step, across) if k == 0 else (across, along + n * step)
        draw(d, x, y, w, h, cloth, body)
    return page, [(a, w, h), (b, w, h)]


def corner_to_corner(r):
    """two garments apart, a sleeve's tip of each in the other's box"""
    page = Image.new("RGB", (1500, 1500), "white")
    d = ImageDraw.Draw(page)
    size, shift = int(r.integers(660, 720)), int(r.integers(640, 650))
    for n, cloth in enumerate(((150, 20, 30), (20, 40, 150))):
        draw(d, 60 + n * shift, 60 + n * shift, size, size, cloth)
    return page.filter(ImageFilter.GaussianBlur(0.8)), [((150, 20, 30), size, size), ((20, 40, 150), size, size)]


def parted(r):
    """two garments of which neither is wide enough for a photo of its own; one garment with a band of the ground's colour"""
    narrow = Image.new("RGB", (1000, 1000), "white")
    w = int(r.integers(220, 290))
    for x in (500 - w - 30, 530):
        draw(ImageDraw.Draw(narrow), x, 100, w, 800, (40, 60, 90), WIDE)
    banded = Image.new("RGB", (1000, 1000), "white")
    d = ImageDraw.Draw(banded)
    draw(d, 150, 150, 700, 700, (40, 60, 90), WIDE)
    half = int(r.integers(6, 60))
    d.rectangle([500 - half, 100, 500 + half, 900] if r.integers(2) else [100, 500 - half, 900, 500 + half], fill="white")
    return narrow, banded


def uneven(r, way, cut=0):
    """photos as wide as the page, their ground running from one grey to another: 0 two of them, a little, downwards; 1 one,
    across; 2 one, a little, to its middle. cut: one end of the garment outside its photo, its neck or (cut < 0) its hem. (page, garments)"""
    dark, light = r.integers(180 if cut else (225, 180, 212)[way], 226), r.integers(240, 251)
    down, across = np.mgrid[:1200, :1000] / np.array([1200, 1000])[:, None, None]
    share = (down, across, np.exp(-((across - 0.5) / 0.25) ** 2))[way]
    ground = (dark + (light - dark) * share)[..., None] * np.ones(3)
    page = Image.new("RGB", (1000, 3000), "white")
    cloths = ((30, 40, 80), (120, 30, 40))[:2 if way == 0 else 1]
    for y, cloth in zip((200, 1600), cloths):
        photo = Image.fromarray(ground.astype(np.uint8))
        draw(ImageDraw.Draw(photo), 150, {0: 200, 1: -200, -1: 600}[cut], 700, 800, cloth)
        page.paste(photo, (0, y))
    return page, [(cloth, 700, 800) for cloth in cloths]


def scarf():
    """a garment as square as a photo"""
    page = Image.new("RGB", (1200, 1200), "white")
    ImageDraw.Draw(page).rectangle([250, 200, 950, 1000], fill=(40, 60, 90))
    return page


def entwined():
    """an L along two whole edges of the photo, 7 px clear of them, another garment in its corner"""
    page = Image.new("RGB", (1200, 1200), "white")
    d = ImageDraw.Draw(page)
    d.polygon([(7, 7), (1192, 7), (1192, 250), (250, 250), (250, 1192), (7, 1192)], fill=(150, 20, 20))
    d.polygon([(400, 400), (1100, 400), (1100, 600), (900, 1100), (500, 1100)], fill=(20, 20, 150))
    return page


def small_box():
    """a small filled box on a plain photo (a label, a colour chip)"""
    page = Image.new("RGB", (900, 900), "white")
    ImageDraw.Draw(page).rectangle([100, 100, 300, 104], fill=(0, 0, 0))
    return page


def past_the_edge():
    """a garment on a plain square photo, a sleeve's tip outside it"""
    page = Image.new("RGB", (1000, 1000), "white")
    draw(ImageDraw.Draw(page), -8, 150, 800, 700, (40, 60, 90))
    return page


def under_a_banner(r):
    """three garments on a white page and a plain dark banner across it, taller than the gaps together, lines of writing on it"""
    width = int(r.integers(700, 1000))
    cloth = tuple(int(x) for x in r.integers(20, 120, 3))
    w, h = int(width * r.uniform(0.6, 0.85)), int(width * r.uniform(0.6, 0.85))
    gap, tall = int(width * r.uniform(0.06, 0.12)), int(width * r.uniform(1.2, 1.7))
    page = Image.new("RGB", (width, 3 * h + 5 * gap + tall), (255,) * 3)
    d = ImageDraw.Draw(page)
    for k in range(3):
        draw(d, (width - w) // 2, gap + k * (h + gap), w, h, cloth)
    top = 4 * gap + 3 * h
    d.rectangle([0, top, width, top + tall], fill=(30, 30, 34))
    for line in range(top + 30, top + tall - 30, int(r.integers(50, 130))):
        d.rectangle([width // 3, line, width // 2, line + 12], fill="white")
    return page, (cloth, w, h)


def between_photos(r):
    """a garment on a white page, wide photos with a ground of their own (uneven by a little, a dark figure in each) above and below"""
    width = int(r.integers(700, 1000))
    cloth = tuple(int(x) for x in r.integers(20, 120, 3))
    w, h = int(width * r.uniform(0.6, 0.85)), int(width * r.uniform(0.6, 0.85))
    gap, tall = int(width * r.uniform(0.05, 0.12)), int(width * 1.3)
    page = Image.new("RGB", (width, 5 * tall + h + 7 * gap), (255,) * 3)
    d = ImageDraw.Draw(page)
    y = gap
    for k in range(6):
        if k == 3:
            draw(d, (width - w) // 2, y, w, h, cloth)
            y += h + gap
            continue
        studio = np.clip(np.array([210, 215, 226]) + r.normal(0, 3, (tall, width, 3)), 0, 255).astype(np.uint8)
        page.paste(Image.fromarray(studio), (0, y))
        d.rectangle([width * 0.4, y + tall * 0.1, width * 0.6, y + tall], fill=(40, 40, 45))
        y += tall + gap
    return page, (cloth, w, h)


def main():
    if os.environ.get("FAULT") == "sides":      # the page's colour down its sides, as it was
        fp.page_colour = fp.beside
    bad = []
    if found(past_the_edge()):
        bad.append("(3) a garment with a sleeve's tip outside the photo taken for a whole one")
    if found(small_box()):
        bad.append("a small box taken for a garment")
    for case in range(12):
        page, worn = on_the_page(np.random.default_rng([SEED, 1, case]))
        photos = found(page)
        n = [shows(photos, *g) for g in worn]
        if n != [1, 1]:
            bad.append(f"(1) case {case}: the two garments found {n} times in {len(photos)} photos")
            break
    for case in range(8):
        many = 1 + case % 2
        page, g, ground = on_panels(np.random.default_rng([SEED, 2, case]), photos=many)
        photos = found(page)
        n, edge = shows(photos, *g), [tuple(int(x) for x in a[0, 0]) for a in photos]
        if n != many or edge != [ground] * many:
            bad.append(f"(2) case {case}: {n} of {many} garments on panels found; the photos' corners {edge}, their ground {ground}")
            break
    for case in range(8):
        page, *_ = on_panels(np.random.default_rng([SEED, 3, case]), cut=True)
        if photos := found(page):
            bad.append(f"(3) case {case}: {len(photos)} cut-off garments taken for whole ones")
            break
    for case in range(8):
        page, worn = two_in_one(np.random.default_rng([SEED, 4, case]))
        photos = found(page)
        n = [shows(photos, *g) for g in worn]
        alone = [p for p in photos if sum(shows([p], *g) for g in worn) == 1]
        if len(alone) != 2 or min(n) < 1:
            bad.append(f"(4) case {case}: {len(alone)} of two garments found alone in a photo, {n} times in {len(photos)} photos")
            break
    for case in range(6):
        r = np.random.default_rng([SEED, 5, case])
        page, worn = corner_to_corner(r)
        photos = found(page)
        alone = [p for p in photos if p.shape[0] < 1500]
        n = [shows(alone, *g, near=12) for g in worn]      # its edge is blurred, its tips are pale
        left = [nd.label(np.abs(255 - p.astype(int)).sum(2) > 15)[1] for p in alone]
        if n != [1, 1] or left != [1, 1]:
            bad.append(f"(4) case {case}: two garments corner to corner, found alone {n} times; {left} things in their photos")
            break
        if sum(p.shape == (1000, 1000, 3) for page in parted(r) for p in found(page)) != 2:
            bad.append(f"(6) case {case}: a photo lost with its parts")
            break
    for case in range(9):
        page, worn = uneven(np.random.default_rng([SEED, 6, case]), case % 3)
        photos = found(page)
        if min(n := [shows(photos, *g) for g in worn]) < 1:
            bad.append(f"(2) case {case}: garments found {n} times on photos as wide as the page, their ground uneven")
            break
        photos = [p for cut in (1, -1) for p in found(uneven(np.random.default_rng([SEED, 6, case]), case % 3, cut)[0])]
        if photos:
            bad.append(f"(3) case {case}: {len(photos)} cut-off garments on an uneven ground taken for whole ones")
            break
    for case in range(6):
        page, g = between_photos(np.random.default_rng([SEED, 7, case]))
        if (n := shows(found(page), *g)) != 1:
            bad.append(f"(7) case {case}: the garment between wide photos found {n} times")
            break
    if os.environ.get("FAULT") == "banner":      # the commonest row's colour, however tall its one band
        fp.GAP = 9.0
    if os.environ.get("FAULT") == "writing":      # each stretch between two lines of writing a gap of its own
        fp.LINES = 0.0
    for case in range(6):
        page, g = under_a_banner(np.random.default_rng([SEED, 8, case]))
        n = shows(found(page), *g)
        if n != 3:
            bad.append(f"(8) case {case}: of three garments over a plain banner {n} found")
            break
    if len(found(scarf())) != 1:
        bad.append("(1) a garment as square as a photo is lost")
    if len(photos := found(entwined())) != 3:
        bad.append(f"(5) two entwined garments: {len(photos)} photos")
    for b in bad:
        print("FAIL", b)
    print("PASS" if not bad else f"{len(bad)} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
