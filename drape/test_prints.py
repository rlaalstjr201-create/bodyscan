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
Run: PYTHONPATH=".pylib;drape" python drape/test_prints.py [seed]      FAULT=loose|sleeve|unlit|hue|spill|blind|all|shade|tonal|patch|sure plants a fault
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


def main():
    faults()
    bad = []
    for name, f in (("(1)(2)", found), ("(3)(4)", coloured), ("(5)", gate), ("(6)", shaded), ("(7)", tonal), ("(8)", faint)):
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
