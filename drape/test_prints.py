"""prints.py on drawn cloth:
  (1) property: a print is found whole, with all its loose parts, and a label up to 6 cm stays a label
  (2) property: a print that reaches a sleeve or the neck is told of, never drawn in part
  (3) property: in even light the inks come out in their own colours, whatever light lay across the photo and however dark the cloth
  (4) property: laid on the pattern nothing changes outside the print's area, and inside it the ink arrives and the cloth between
      the ink stays the pattern's own, without the photo's specks
  (5) property: the quality gate's stain checks pass a clean printed cloth and still see a stain beside the print
  (6) property: a fold's shade across the print is evened out; what of it is left on the cloth is never called ink, so the gate sees it
  (7) property: ink of the cloth's own hue, 0.5 to 0.75 as light and cut off sharply, is told of on coloured cloth, and drawn as dark as it is on grey
  (8) property: ink that fades into the cloth, a line a little darker than it, and flat ink a little lighter arrive as in the photo
  (9) property: across, a print is placed at the body's width over the chart's chest, the reading print_check measures it by:
      the same on random bodies, with a rib hem or sleeves laid along the body, whose width cannot be told (user 2026-12-21)
  (11)(12) wide strokes of the cloth's hue, and dots of it over the room's edge: wide()'s own text (outside review, 2026-12-21)
  (13) property: laid on a pattern 2 to 3 times as fine, a little turned, a drawing of thin lines keeps 0.83 of a free spline's sharpness (0.84 to 0.88;
      straight lines between the points 0.79 to 0.82), and no colour comes up that is
      not in the photo round that place
Run: PYTHONPATH=".pylib;drape" python drape/test_prints.py [seed]      FAULT=near|cutoff|loose|sleeve|unlit|hue|spill|blind|all|shade|tonal|patch|sure|hemends|scale|length|straight|swing|blocks plants a fault
"""
import os
import sys
import tempfile

import numpy as np
from PIL import Image

import prints
import quality_gate as q

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
H, W = 420, 400


def box(y, x, h, w):
    z = np.zeros((H, W), bool)
    z[int(y):int(y + h), int(x):int(x + w)] = True
    return z


def places(r, ppc):
    room = box(60, 60, 300, 280)
    main = box(r.uniform(100, 130), r.uniform(90, 120), 9 * ppc, r.uniform(8.5, 11) * ppc)
    y, x = np.nonzero(main)
    loose = box(y.max() + 0.7 * ppc, x.min(), 0.8 * ppc, 3 * ppc)
    return room, main, loose


def hued(got, a, plain, colour):
    o, share = got
    return o * (colour / np.median(a[plain], 0) * a[plain].mean() / colour.mean()), share


def faults():
    if FAULT == "near":      # the cloth's light read near by only, as it was
        prints.ROUND_CM = prints.ROUND_CM[:1]
    if FAULT == "cutoff":      # ink cut off at the room's edge, as it was
        prints.whole = lambda ink, room, band: (ink & room, np.zeros_like(ink))
    if FAULT == "loose":
        prints.APART_CM = 0.1
    if FAULT == "hue":      # the ink corrected channel by channel, as the cloth is
        even = prints.even
        prints.even = lambda a, area, body, ink, colour, *q: hued(even(a, area, body, ink, colour, *q), a, body & ~ink, colour)
    if FAULT == "sleeve":
        find = prints.find
        prints.find = lambda cut, other, room, ppc: find(cut, other, np.ones_like(room), ppc)
    if FAULT == "unlit":
        even = prints.even
        prints.even = lambda a, *q: (a, even(a, *q)[1])
    if FAULT == "spill":
        prints.lay = lambda T, p, x, y, ppc: (prints.cp.sample(p[0], x, y), prints.cp.sample(p[1][..., None], x, y)[..., 0])
    if FAULT == "patch":      # the whole area from the photo, as it was
        lay = prints.lay
        prints.lay = lambda T, p, *q: (lay(T, (p[0], np.ones_like(p[1]), p[2]), *q)[0], lay(T, p, *q)[1])
    if FAULT == "sure":      # only what is surely ink, as the first mend had it
        prints.drawn = lambda o, ink, area, ppc: np.clip(
            2 * prints.gaussian_filter(prints.binary_dilation(ink > 0, iterations=2).astype(float), 1), 0, 1)
    if FAULT == "shade":
        prints.shade = lambda a, body, colour, ppc: (np.zeros_like(body), np.zeros_like(body))
    if FAULT == "tonal":
        prints.sharp_pieces = lambda z, L, body: np.zeros_like(z)
    if FAULT == "blind":
        q.printed = lambda uvs, tuv: np.zeros(len(tuv), bool)
    if FAULT == "all":
        q.printed = lambda uvs, tuv: np.random.default_rng(0).random(len(tuv)) < 0.999
    if FAULT == "hemends":      # the photo's hem ends over the chest, as first made: a rib's ends (outside review, 2026-12-21)
        prints.across = lambda m, mid, hem, ppc, L, chest, sides=0.1, scale=0.05: np.ptp(np.nonzero(m[int(hem) - 1])[0]) / chest
    if FAULT == "scale":      # a photo body far off the chart's chest taken as it is
        across = prints.across
        prints.across = lambda *q, **k: across(*q, scale=1.0)
    if FAULT == "low":      # rows from 0.03 of the length: the rib counts (outside review, 2026-12-21)
        runs = prints.body_runs
        prints.body_runs = lambda m, mid, hem, ppc, L: runs(m, mid, hem - 0.03 * L * ppc, ppc, L) + runs(m, mid, hem + 0.07 * L * ppc, ppc, L)
    if FAULT == "folds":      # what fades counts as cut off sharply
        prints.SHARP = -1
    if FAULT == "hair":
        prints.strokes = lambda ink, ppc: np.zeros_like(ink)
    if FAULT == "shaded":      # ink of the cloth's hue left out, as it was
        prints.toned = lambda a, body, colour, ppc: np.zeros_like(body)
    if FAULT == "straight":      # straight lines between the photo's points, as it was
        prints.fine = prints.cp.sample
    if FAULT == "blocks":      # each place takes the nearest point of the photo
        prints.fine = lambda o, x, y: np.stack([prints.map_coordinates(o[..., c], [y, x], order=0, mode="nearest") for c in range(3)], -1)
    if FAULT == "swing":
        prints.fine = lambda o, x, y: np.stack([prints.map_coordinates(o[..., c], [y, x], order=3) for c in range(3)], -1)
    if FAULT == "length":
        prints.across = lambda m, mid, hem, ppc, L, chest, sides=0.1, scale=0.05: ppc


def gate(r, ppc):
    """a 50 cm sheet with a print, clean and with a dark band down it, as the gate sees it"""
    n = 60
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    uv = np.c_[x.ravel(), y.ravel()]
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    F = np.r_[np.c_[i, i + 1, i + n], np.c_[i + 1, i + n + 1, i + n]]
    tex = np.ones((1200, 1200, 3)) * [110, 20, 42] + r.normal(0, 4, (1200, 1200, 1))
    ink = np.zeros((1200, 1200))
    at = int(r.integers(150, 500))
    ink[at:at + 450, 350:750] = 1
    tex[ink > 0] = r.uniform(150, 230, 3)
    stained = tex.copy()
    stained[:, 900:900 + int(r.integers(50, 120))] *= 0.5
    got = []
    with tempfile.TemporaryDirectory() as d:
        for T in (tex, stained):
            f = os.path.join(d, "a.png")
            Image.fromarray(np.clip(T, 0, 255).astype(np.uint8)).save(f)
            uvs = {"ink": prints.places(ink, 24.0)}
            pid = np.zeros(len(uv), int)
            got.append((q.tex_stain(f, uv, uv * 0.5, F, pid, str, uvs)[0], q.tex_shade(f, uv, uv * 0.5, pid, ["torso"], str, uvs)[0]))
    (s0, d0), (s1, d1) = got
    ok = s0 <= q.LIMITS["tex_stain"] < s1 and d0 <= q.LIMITS["tex_shade"]
    return "" if ok else f"clean: stain {s0}, shade {d0}; with a dark band: stain {s1}"


def found(r, ppc):
    room, main, loose = places(r, ppc)
    tag = box(70, 70, 2 * ppc, r.uniform(2, 6) * ppc) if r.random() < 0.5 else np.zeros_like(main)
    cut, other = (main, loose) if r.random() < 0.5 else (main | loose, np.zeros_like(main))
    tag &= ~prints.binary_dilation(main | loose, np.ones((3, 3)), iterations=int(2 * ppc))
    area, labels, _ = prints.find(cut | tag, other, room, ppc)
    if not area[main | loose].all() or (labels & (main | loose)).any() or (labels != tag).any():
        return f"{area[main | loose].mean():.2f} of the print found, {(labels & tag).sum()} of {tag.sum()} px of the label kept"
    out = box(40, 150, 9 * ppc, 9 * ppc)
    for cut, other in ((out, np.zeros_like(out)), (np.zeros_like(out), out)):
        area, _, refused = prints.find(cut, other, room, ppc)
        if not prints.told(other | refused, area, ppc):
            return "a print over the neck was not told of"
    return ""


def coloured(r, ppc):
    room, main, _ = places(r, ppc)
    cloth = np.array([r.uniform(50, 200), r.uniform(8, 200), r.uniform(20, 200)])
    ink = np.array([190.0, 185, 195]) if cloth.mean() < 110 else np.array([60.0, 50, 70])
    y, x = np.mgrid[0:H, 0:W]
    light = 1 + r.uniform(0.1, 0.2) * np.sin(x / W * r.uniform(1, 3) + r.uniform(0, 6)) + r.uniform(-0.1, 0.1) * y / H
    true = np.where(main[..., None], ink, cloth)
    a = np.clip(true * light[..., None], 0, 255) + r.normal(0, 2, (H, W, 3))
    a += np.array([0, r.choice([0.0, 3.0]), 0])      # the floor's light in the shadows: a dark channel is off by some levels
    area, _, _ = prints.find(main, np.zeros_like(main), room, ppc)
    o, share = prints.even(a, area, room, main, cloth, ppc, prints.shade(a, room, cloth, ppc)[0])
    core = prints.binary_dilation(~main, iterations=4)
    off = np.abs(np.median(o[~core], 0) - ink).max()
    if off > 14 or share[~core].mean() < 0.9 or share[area & ~prints.binary_dilation(main, iterations=3)].mean() > 0.1:
        return f"cloth {cloth.round()}, ink {ink} came out {np.median(o[~core], 0).round()}, ink share {share[~core].mean():.2f}"
    T = np.full((H, W, 3), -50.0)
    L, _ = prints.lay(T, (o, share, area), x.astype(float), y.astype(float), ppc)
    far = ~prints.binary_dilation(area, iterations=int(0.6 * ppc))
    lost = np.mean(np.abs(L[main] - o[main]).max(1) > 1e-6)      # ink near the cloth's colour is read as cloth in a place or two: 6 of 11136
    if (L[far] != -50).any() or lost > 0.002:
        return "the print spills over its area, or does not arrive"
    between = area & ~prints.binary_dilation(main, iterations=int(0.5 * ppc))
    from_photo = np.mean(np.abs(L[between] + 50) > 5)
    if from_photo > 0.1:
        return f"{from_photo:.2f} of the cloth between the ink is the photo's"
    return ""


def shaded(r, ppc):
    """soft shade of 30 to 45 % down the print and the cloth between its lines, on coloured and on grey cloth"""
    room, main, _ = places(r, ppc)
    cloth = np.array([r.uniform(100, 180), r.uniform(15, 50), r.uniform(30, 70)]) if r.random() < 0.6 else np.full(3, r.uniform(110, 200))
    y, x = np.mgrid[0:H, 0:W]
    lines = main & (y // int(0.8 * ppc) % 4 == 0)      # lettering: a quarter ink, the cloth between
    true = np.where(lines[..., None], [30.0, 30, 32] if np.ptp(cloth) < 1 else [190.0, 185, 195], cloth)
    xs = np.nonzero(main.any(0))[0]
    at = r.uniform(xs.min() + 2 * ppc, xs.max() - 2 * ppc)
    dark = 1 - r.uniform(0.3, 0.45) * np.exp(-((x - at) / (r.uniform(0.8, 1.4) * ppc)) ** 2)
    a = np.clip(true * dark[..., None] + r.normal(0, 2, (H, W, 3)), 0, 255)
    area, _, _ = prints.find(lines, np.zeros_like(lines), room, ppc)
    dark_, unsure = prints.shade(a, np.ones_like(lines), cloth, ppc)
    if (unsure & area).sum() > 2 * ppc ** 2:
        return f"cloth {cloth.round()}: soft shade taken for hard"
    o, share = prints.even(a, area, np.ones_like(lines), lines, cloth, ppc, dark_)
    bare = area & ~prints.binary_dilation(lines, iterations=int(0.25 * ppc)) & (dark < 0.75)
    left = 1 - np.median(o[bare].mean(1)) / cloth.mean()
    ok = share[bare].mean() < 0.02 and left < 0.2 and share[lines].mean() > 0.8
    return "" if ok else f"cloth {cloth.round()}: {100 * share[bare].mean():.0f} % of the shade called ink, {100 * left:.0f} % darker left, ink {share[lines].mean():.2f}"


def tonal(r, ppc):
    """a block and strokes of the cloth's own colour, darker"""
    room, main, _ = places(r, ppc)
    cloth = np.array([[111.0, 18, 42], [170, 30, 35], [40, 90, 60], [30, 40, 80], [150, 150, 150]][r.integers(5)])
    t = r.uniform(0.5, 0.75)
    y, x = np.mgrid[0:H, 0:W]
    ink = main & (y // int(1.2 * ppc) % 2 == 0) if r.random() < 0.5 else main
    a = np.where(ink[..., None], cloth * t, cloth)
    if framed := r.random() < 0.3:      # a panel with a pale line round it
        ink = main & ~(line := main & prints.binary_dilation(~main, iterations=int(0.4 * ppc)))
        a = np.where(line[..., None], 225.0, np.where(ink[..., None], cloth * t, cloth))
    a = np.stack([prints.gaussian_filter(a[..., c], 0.8) for c in range(3)], 2) + r.normal(0, 2, (H, W, 3))
    area, _, _ = prints.find(main if framed else ink, np.zeros_like(ink), room, ppc)
    body = np.ones_like(ink)
    dark, unsure = prints.shade(a, body, cloth, ppc)
    if np.ptp(cloth) > 1:
        return "" if (unsure & ink).sum() > 2 * ppc ** 2 else f"cloth {cloth}, ink {t:.2f} as light, was not told of"
    o, _ = prints.even(a, area, body, ink, cloth, ppc, dark)
    got = np.median(o[~prints.binary_dilation(~ink, iterations=3)].mean(1)) / cloth.mean()
    return "" if abs(got - t) < 0.08 else f"cloth {cloth}, ink {t:.2f} as light came out {got:.2f}"


def faint(r, ppc):
    """a bar of sure ink, and near it what is under the limit of sure ink (two code reviews, 2026-12-16)"""
    ppc = r.choice([10, 20])
    n = 16 * ppc
    y, x = np.mgrid[0:n, 0:n] / ppc
    cloth = np.full(3, r.uniform(120, 235))
    pale = r.uniform(0.8, 0.88) if cloth[0] > 200 else r.choice([0.82, 1.2])
    a = np.ones((n, n, 3)) * cloth
    a[(abs(y - 3) < 0.4) & (abs(x - 8) < 5)] = 20
    flat = (abs(y - 5.5) < 0.8) & (abs(x - 8) < 3)
    a[flat] = cloth * pale
    line = (abs(y - 7.5) < 0.06) & (abs(x - 8) < 5)
    a[line] = cloth * 0.8
    blot = np.exp(-((y - 11) ** 2 + (x - 8) ** 2) / 2)[..., None]
    a = prints.gaussian_filter(a * (1 - blot) + 20 * blot, (0.5, 0.5, 0)) + r.normal(0, 1.5, a.shape)
    far = np.abs(a - cloth).max(2) / cloth[0]
    area = (abs(y - 8) < 6.5) & (abs(x - 8) < 6.5)
    share = np.clip((far - prints.PLAIN) / prints.PLAIN, 0, 1) * area
    L, _ = prints.lay(np.ones_like(a) * cloth, (a, share, area), x * ppc, y * ppc, ppc)
    smooth = lambda q: prints.gaussian_filter(q.mean(2), 0.1 * ppc)
    off = np.abs(smooth(L) - smooth(a))
    said = [f"{name} {off[z].max():.0f} off" for name, z in (("flat ink", flat), ("line", line), ("fading ink", blot[..., 0] > 0.02)) if off[z].max() > 0.05 * cloth[0]]
    return said and f"cloth {cloth[0]:.0f}, {ppc} px/cm: " + ", ".join(said)


def across_(r, ppc):
    """(9) a tee's outline: body `wide` cm, sleeves out at the top, maybe a rib hem 15 % narrower or sleeves down its sides"""
    import print_check as pc
    L, chest = r.uniform(60, 76), r.uniform(48, 60)
    wide, kind = chest * r.uniform(0.9, 1.1), int(r.integers(0, 4))
    H, W = int((L + 20) * ppc), int((chest + 70) * ppc)
    y, x = np.mgrid[:H, :W] / ppc
    mid, top = W / 2 / ppc + r.uniform(-3, 3), 8.0
    X, Y = x - mid, y - top
    rib, tall = r.choice([(0.85, 5.5), (0.93, 5.5), (0.96, 8.0)])      # 7 % narrower was read as the body from 0.03 of the length (outside review, 2026-12-21)
    half = np.where((kind == 1) & (Y > L - tall), rib * wide / 2, wide / 2)
    m = (Y >= 0) & (Y <= L) & (np.abs(X) <= half)
    m |= (Y >= 0) & (Y < 18) & (np.abs(X) < wide / 2 + 20)
    if kind == 2:
        m |= (Y >= 0) & (Y < L - 3) & (np.abs(X) < wide / 2 + 3 + 0.2 * Y)
    if kind == 3:      # sleeves straight down, their cuffs 3 to 6 cm above the hem: no row from a tenth up sees the bare body
        m |= (Y >= 0) & (Y < L - r.uniform(3, 6)) & (np.abs(X) < wide / 2 + 6)
    hem = (top + L) * ppc + 1
    got = prints.across(m, mid * ppc, hem, ppc, L, chest)
    body_w, _ = pc.body_width(m, mid * ppc, hem, ppc, L)
    want = body_w * ppc / chest if body_w and abs(body_w / chest - 1) <= 0.05 else ppc      # photo_side refuses past 5 %
    if abs(got / want - 1) > 0.002:
        return f"kind {kind}: {got:.3f} px a cm across, print_check's reading {want:.3f}"
    if kind == 3 and got != ppc:
        return f"sleeves beside the body: {got:.3f} px a cm across, the photo's {ppc:.3f}"
    if kind < 2 and abs(wide / chest - 1) < 0.045 and abs(got / (wide * ppc / chest) - 1) > 2 / (wide * ppc):
        return f"a plain body: {got:.3f} px a cm across, its width over the chest {wide * ppc / chest:.3f}"
    return None


def toned_(r, ppc):
    """(10) on a cloth of a weak hue with soft folds: dots and bars of its hue, 33 to 50 % darker or 35 to 50 % lighter, are found
    whole and nothing else is; a hair line alone is not, nor any of it on a cloth of a strong hue"""
    kind = int(r.integers(0, 3))      # 0 dots and bars, 1 a hair line alone, 2 dots on a strong hue
    if kind == 1:
        ppc += 8      # finer photos show it over 3 px wide
    H, W = int(40 * ppc), int(50 * ppc)
    tone = 1 - r.uniform(0.33, 0.5) if r.random() < 0.6 else 1 + r.uniform(0.35, 0.5)
    colour = np.array([146.0, 190.0, 164.0]) * r.uniform(0.6, 0.7 if tone > 1 else 1.0)      # nothing over white
    y, x = np.mgrid[:H, :W] / ppc
    lit = 1 + 0.18 * np.sin(x / r.uniform(1.5, 3) + r.uniform(0, 6)) * np.sin(y / r.uniform(8, 20))
    body = (x > 2) & (x < 48) & (y > 2) & (y < 38)
    lit = lit - 0.28 * np.exp(-((x - 44 - 0.05 * y) / 1.2) ** 2)      # a deep fold: dark, but it fades
    if kind == 2:
        colour = np.array([150.0, 30.0, 50.0])
    ink = np.zeros((H, W), bool)
    for k in range(1 if kind == 1 else 5):
        cx, cy = 6 + 8 * k, r.uniform(8, 32)
        if kind == 1:
            ink |= (np.abs(x - cx) < 0.09) & (np.abs(y - cy) < 1.5)
        elif k % 2:
            ink |= (np.abs(x - cx) < r.uniform(0.3, 1)) & (np.abs(y - cy) < r.uniform(1, 4))
        else:
            ink |= np.hypot(x - cx, y - cy) < r.uniform(0.4, 1.2)
    a = colour * (lit * np.where(ink, tone, 1))[..., None] + r.normal(0, 2, (H, W, 1))
    a = np.clip(np.where(body[..., None], a, 240), 0, 255)
    got = prints.toned(a, body, colour, ppc)
    want = ink if kind == 0 else np.zeros_like(ink)
    near = prints.binary_dilation(want, iterations=2)
    core = prints.binary_erosion(want, iterations=2)
    if (got & ~near).any() or (core & ~got).any():
        return f"kind {kind}, tone {tone:.2f}: {(core & ~got).sum()} px of ink missed, {(got & ~near).sum()} px found that are none"
    return None


def wide(r, ppc):
    """(11) bars 1.5 to 3.4 cm wide, as heavy capitals 6 to 12 cm tall have, are found to their middle; (12) of dots spread to the room's
    edge and over it none is given back in part, and those over it are said"""
    H, W = int(44 * ppc), int(50 * ppc)
    y, x = np.mgrid[:H, :W] / ppc
    colour = np.array([146.0, 190.0, 164.0]) * r.uniform(0.7, 0.95)
    lit = 1 + 0.05 * np.sin(x / 2 + r.uniform(0, 6))
    body = (x > 2) & (x < 48) & (y > 2) & (y < 42)
    ink = np.zeros((H, W), bool)
    for k in range(3):
        ink |= (np.abs(x - 12 - 13 * k) < r.uniform(0.75, 1.7)) & (np.abs(y - 22) < r.uniform(4, 6))
    look = lambda q: prints.toned(np.where(body[..., None], colour * (lit * np.where(q, r.uniform(0.5, 0.7), 1))[..., None], 240), body, colour, ppc)
    core = prints.binary_erosion(ink, iterations=2)
    if (lost := (core & ~look(ink)).sum() / core.sum()) > 0.02:
        return f"(11) {100 * lost:.0f} % of wide strokes missed"
    panel = (np.abs(x - 25) < r.uniform(7, 10)) & (np.abs(y - 22) < r.uniform(6, 8))      # a panel behind lettering
    core = prints.binary_erosion(panel, iterations=2)
    if (lost := (core & ~look(panel)).sum() / core.sum()) > 0.02:
        return f"(11) {100 * lost:.0f} % of a panel missed"
    dots = np.hypot((x + r.uniform(0, 3)) % 3 - 1.5, (y + r.uniform(0, 3)) % 3 - 1.5) < 0.6
    dots &= prints.binary_erosion(body, iterations=int(3 * ppc))
    pieces, _ = prints.label(dots, np.ones((3, 3)))
    room, none = y < r.uniform(25, 35), np.zeros_like(body)
    into, over = prints.whole(dots, room, none)
    cut = np.unique(pieces[dots & ~room])
    if (into & np.isin(pieces, cut)).any() or not np.array_equal(over, np.isin(pieces, cut) & dots) or not np.array_equal(into | over, dots):
        return "(12) dots at the room's edge given back in part, or left out without a word"
    return None


def lines(r, ppc):
    """(13)"""
    from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
    a = np.full((160, 200, 3), r.uniform(20, 110, 3))
    for _ in range(30):
        y, x, long, wide_ = r.integers(20, 130), r.integers(20, 150), r.integers(15, 40), r.integers(1, 4)
        a[(slice(y, y + long), slice(x, x + wide_)) if r.random() < 0.5 else (slice(y, y + wide_), slice(x, x + long))] = r.uniform(0, 255, 3)
    a = np.stack([gaussian_filter(a[..., c], 0.45) for c in range(3)], 2)      # a lens is never sharper
    z, t = r.uniform(2, 3), np.radians(r.uniform(-4, 4))
    Y, X = np.mgrid[0:int(120 * z), 0:int(160 * z)] / z + 20
    x, y = 100 + np.cos(t) * (X - 100) - np.sin(t) * (Y - 80), 80 + np.sin(t) * (X - 100) + np.cos(t) * (Y - 80)
    ink = np.ones(a.shape[:2], bool)
    got = prints.lay(np.zeros((*x.shape, 3)), (a, ink.astype(float), ink), x, y, ppc)[0]
    for c in range(3):
        i, j = np.rint(y).astype(int), np.rint(x).astype(int)
        over = np.maximum(got[..., c] - maximum_filter(a[..., c], 5)[i, j], minimum_filter(a[..., c], 5)[i, j] - got[..., c])
        if over.max() > 1:
            return f"a colour {over.max():.0f} of 255 past what the photo has there"
    # against the spline with nothing held back
    back = np.stack([gaussian_filter(got[..., c], 0.15 * z) for c in range(3)], 2).mean(2)
    want = np.stack([gaussian_filter(prints.map_coordinates(a[..., c], [y, x], order=3), 0.15 * z) for c in range(3)], 2).mean(2)
    steep = lambda q: np.hypot(np.diff(q, axis=0)[:, :-1], np.diff(q, axis=1)[:-1]).mean()
    keeps = steep(back) / steep(want)
    # stair steps are steep too, so steepness alone passed a print drawn in blocks (code review, 2026-12-23): blocks are 0.047 or more off, a shift of half a point 0.042
    free = np.stack([prints.map_coordinates(a[..., c], [y, x], order=3) for c in range(3)], 2)
    off = np.abs(got - free).mean() / a.std()
    if off > 0.03:
        return f"{off:.3f} of the drawing's contrast off the free spline"
    return None if keeps > 0.83 else f"{keeps:.2f} of the sharpness left"


def main():
    faults()
    bad = []
    for name, f in (("(1)(2)", found), ("(3)(4)", coloured), ("(5)", gate), ("(6)", shaded), ("(7)", tonal), ("(8)", faint), ("(9)", across_), ("(10)", toned_), ("", wide), ("(13)", lines)):
        for case in range(12):
            r = np.random.default_rng([SEED, case])
            if said := f(r, r.uniform(10, 14)):
                bad.append(f"{name} case {case}: {said}")
    for b in bad[:4]:
        print("FAIL", b)
    print("PASS" if not bad else f"{len(bad)} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
