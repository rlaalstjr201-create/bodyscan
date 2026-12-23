"""The parts of a garment's look (cloth_pieces.py), on made-up photographs whose truth is known:
(1) quilt: a sheet of cloth has nothing of what was not plain cloth in it and no joins that stand out, (2) a rib photographed along a curve, drawn to a few px:
laid out it begins at its edge, its seam is one straight line and it has as many ribs as in the photo, (3) even_band: folds 12 cm apart that change the light by 50 % leave 12 % at most, the
ribs stay, (4) quiet: creased places are not chosen, (5) seam_look: a seam is found as dark as it is, with its rows of topstitching on the side where it has them, never the garment's outline nor the shade where the sleeve lies on the body, and none where there is none,
(6) label_piece: a label photographed in shade gets its own colour back (5 %) in light of any tint, whole, and a smudge hanging on it is left out, (7) carried_on: a neckline's
rib is as wide everywhere, past its ends too, (8) stitched: a hem keeps its stitches and loses its creases, gets no stitches when it has none, and is nowhere brighter than the cloth.
(9) unlit: a collar's shine and the shade under it are gone (5 %), its seam line and its ribs stay, (10) label_piece: a plain label keeps 45 to 75 % of its unevenness (all of it looked blotched, a third of it pasted on: blind judges, 2026-12-12 and 13), a printed one's print stays,
and one cut as a rectangle is a rectangle.
(11) rib_run: the ribs of a hem photographed leaning and unevenly stand upright at one distance all along, over the joins too.
(12) band_depth: the seam under a neck band is found to 1 mm, whatever the light on the band; none is invented.
(13) light_colour: the exponents a cloth's colour follows the light with are found to 0.06, labels and other colours outside `plain` do not count; cloth whose light differs by less than twice gives 1, 1, 1.
(14) bumps: flat cloth is flat, a slope leans by its own angle away from the side that rises, whichever way it runs, at any height.
(15) fine_rib: above the seam one colour with upright ribs (every column the same all the way down), below it nothing changed, no join where the band meets itself.
(16) firm: the clearer of two hems of the same cloth has the higher value; plain cloth has under half the faint one's.
(17) even_grain and quilt: a sheet put together from a photo whose grain is strong here and faint there has the photo's middle grain, to a fifth, and its colour.
(18) same_cloth: a rib of the cloth's colour passes, in any light from 0.6 to 1.1 that falls on it and the cloth beside it; one of another hue, under 0.7 or over 1.5 times as light as the cloth beside it, does not, nor does cloth of another colour under the rib.
(25) band_start: the edge of a hem is found to 1 px from the garment's mask, for cloth of any brightness on a light floor; where the mask has no edge it says so.
(19) label_piece: cut out too wide, a label is drawn in to its own outline (1.3 px).
(20) one_dye: cloth of one dye gets one hue (moire gone), its own colour and grain; a mark of 4 mm goes down to the grain's height, stripes of light by half; cloth of two colours is not touched.
(21) lit, brighter: the cloth's middle colour times lit is its colour in the photo's lit part (8 %), also where the colour follows the light unevenly; times 1 changes nothing.
(22) closeup: a printed label that another photo shows 1.5 to 3.5 times as large is found there, at its place (1 px of the first photo) and scale (2 %), in the first photo's colour; a photo with
another label, and a label with nothing printed on it, give None.
(24) rib_depth: the fine ribs of a neckband are read as deep as they are (a fifth, or 0.02), under uneven light; a band without ribs has none (under 0.03).
(23) mitre_look: the dark seam down a V's point is read to a third of its depth between slanting ribs, and ribs that only meet there are no seam.
Run: PYTHONPATH=".pylib;drape" python drape/test_cloth_pieces.py [seed]     FAULT=narrow|strict|overlap|deepest|bothsides|halflight|onfloor|bad|joins|bent|light|crease|noseam|smudge|dark|corner|creased|glare|outline|nostitch|shine|tinted|blotch|lean|halfrib|anyline|lamp|upside|smear|blindfirm|uneven|anycolour|toowide|moire|mark|twodyes|dim|other|shifted|anymitre|cast|lilac|slowlight plants a fault"""
import sys, os, ast
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, binary_dilation
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
src = open(os.path.join(here, "cloth_pieces.py"), encoding="utf-8").read(); ft = open(os.path.join(here, "flat_texture.py"), encoding="utf-8").read()
PLANT = {"narrow": ("if hi - lo < np.log(2):", "if hi - lo < 0.2:"), "strict": ("if hi - lo < np.log(2):", "if hi - lo < np.log(3):"), "cast": ("k = lit + (k - lit) * sure", "k = lit * np.ones_like(light)"), "lilac": ("k = lit + (k - lit) * sure", "k = k"), "slowlight": ("(x - gaussian_filter1d(x, 3, mode=\"nearest\"))", "x"), "anymitre": ("max(1.3 * d[off].max(), 0.05)", "0.0"), "other": ("least=0.5", "least=-1"), "shifted": ("x, y = cx * k, cy * k", "x, y = cx * k + 9, cy * k"), "moire": ("np.asarray(colour, float) * ((0.4 * soft", "a / np.maximum(a.mean(2), 1)[..., None] * np.mean(colour) * ((0.4 * soft"), "mark": ("np.minimum(1, 1.15 * np.median(v[good]) / np.maximum(v, 1e-6))", "1.0"), "twodyes": (".max() > 0.1:", ".max() > 9:"), "dim": ("np.quantile(l, 0.8) /", "np.median(l) /"), "toowide": ("return t > k\n", "return z\n"), "anycolour": ("hue(b, n) < 0.07 and 0.75 <", "0 <"), "halflight": ("and 0.75 <", "and 0.3 <"), "onfloor": ("max(int(on[0]) - 2, 0) if len(on) else None", "0"), "uneven": ("np.clip(np.median(v[good]) / np.maximum(v, 1e-6), 0.3, 3)", "np.ones(v.shape)"), "lamp": ("return np.clip([np.polyfit", "return np.ones(3) + 0 * np.clip([np.polyfit"), "upside": ("np.stack([-gx, gy,", "np.stack([-gx, -gy,"), "smear": ("* (1 + deep * u) * w", "* (1 + deep * u) * w * (s / np.maximum(s.mean(1, keepdims=True), 1))"), "blindfirm": ("+ np.abs(r[at]).mean(1).max())", "* 0)"), "anyline": ("L[k] < 0.85 * min(", "L[k] < 1.05 * min("), "lean": ("k = k + ph / (2 * np.pi)", "k = k + 0 * ph"), "halfrib": ("count -= 1; own", "count -= 1.5; own"), "bad": ("== sh * sw)", ">= 0)"), "joins": ("p = P[err.argmin()]; keep = np.zeros((sh, sw), bool)", "p = P[0]; x_, x, y_, y = x, 0, y, 0; keep = np.zeros((sh, sw), bool); x, y = x_, y_; least_cut = lambda e: np.zeros(len(e), int)"), "bent": ("yy = rows[:, None] + sh[None]", "yy = rows[:, None] + 0 * sh[None]"),
         "light": ("return s * np.asarray(colour) / np.maximum(c, 1)", "return s"), "crease": ("        if (np.convolve(", "        return np.ones(len(c), bool)\n        if (np.convolve("), "noseam": ("if not 0.1 < dark < 0.3:", "if not dark < 0.3:"), "overlap": ("if not 0.1 < dark < 0.3:", "if not 0.1 < dark:"), "deepest": ("float(min(deep))", "float(max(deep))"), "bothsides": ("tuple(float(k[t.argmax()]) if t.max() > 1.3 else None for t in tops)", "(float(np.mean([k[t.argmax()] for t in tops])) if np.mean([t.max() for t in tops]) > 1.3 else None,) * 2"), "outline": ("if sample(M, x, y).min() < 0.99:", "if sample(M, x, y).min() < -1:"), "nostitch": ("> 1.3 else None", "> 0 else None"), "glare": ("np.minimum(tone / np.median(tone), 1)", "tone / np.median(tone)"),
         "smudge": ("* 0.5, 3)); q = binary_opening", "* 0.0, 1)); q = binary_opening"), "dark": ("np.clip(np.asarray(colour, float) / np.maximum(light, 1), 0.5, 3)", "1"), "creased": ("return plain * (tone", "return s * (tone"), "shine": ("(c[:, None] * (1 + k", "((0 * c + t)[:, None] * (1 + k"), "tinted": ("return np.asarray(colour, float) * (c[:, None] * (1 + k * (r - 1)))[..., None]", "return s * (c / t)[:, None, None]"), "blotch": ("< 0.2 * f[inner]", "< 0 * f[inner]"), "corner": ("np.vstack([q[0] + t * a, q, q[-1] + t[::-1] * b]), np.r_[-t[:, 0], u, u[-1] + t[::-1, 0]]", "q, u")}
if FAULT:
    assert (src + ft).count(PLANT[FAULT][0]) == 1, "the fault has no place"; src, ft = src.replace(*PLANT[FAULT]), ft.replace(*PLANT[FAULT])
cp = {}; exec(compile(src, "cloth_pieces.py", "exec"), cp); ns = {"np": np, "length": lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]}
exec(next(ast.get_source_segment(ft, f) for f in ast.parse(ft).body if isinstance(f, ast.FunctionDef) and f.name == "carried_on"), ns)
for case in range(8):
    r = np.random.default_rng(20000 + 1000 * seed + case); px = r.uniform(24, 36); H, W = 260, 320; yy, xx = np.mgrid[:H, :W]; c = r.uniform(60, 190, 3); good = np.ones((H, W), bool); good[:20] = False; grain = gaussian_filter(r.normal(0, 1, (H, W)), 0.7); grain *= 0.05 / grain.std()
    wave = 0.04 * np.sin(2 * np.pi * xx / (r.uniform(0.4, 0.8) * px) + r.uniform(0, 6)); stripe = 0.12 * np.sin(2 * np.pi * xx / (1.2 * px)); mark = np.zeros((H, W)); mark[120:122, 150:150 + int(0.4 * px)] = -0.45; a = c * (1 + grain + stripe + mark)[..., None] * (1 + wave[..., None] * np.array([1, 0, -1])); a[:20] = [9, 9, 200]
    o = cp["one_dye"](a, good, c, px); q = o[20:]; hue = q / q.sum(2, keepdims=True); L = o.mean(2) / c.mean() - 1; col_ = gaussian_filter1d(L[30:].mean(0), 2)[20:-20]; hi = L - gaussian_filter(L, 2); far = np.abs(yy - 121) > 12; deep = np.abs(hi[119:123, 150:150 + int(0.4 * px)]).mean(1).max() / np.abs(hi[40:][far[40:]]).mean()
    keep = np.corrcoef(hi[150:].ravel(), (grain - gaussian_filter(grain, 2))[150:].ravel())[0, 1]; two = a.copy(); two[:, 160:] = np.roll(c, 1); same = np.array_equal(cp["one_dye"](two, good, c, px), two) or np.ptp(c / c.sum()) < 0.15
    if np.ptp(hue, axis=(0, 1)).max() > 1e-6 or np.abs(q.mean((0, 1)) / c - 1).max() > 0.06 or np.ptp(col_) > 0.16 or deep > 4 or keep < 0.85 or not np.array_equal(o[:20], a[:20]) or not same:
        bad.append(f"(20) seed {seed} case {case}: hue varies by {np.ptp(hue, axis=(0, 1)).max():.3f}, colour off {np.abs(q.mean((0, 1)) / c - 1).max():.2f}, stripes {np.ptp(col_):.2f} (were 0.24), the mark {deep:.1f} times the grain, grain kept {keep:.2f}, two dyes untouched {same}")
    e = r.uniform(0.6, 1.4, 3); own = r.uniform(0.02, 0.12, 3); u_ = gaussian_filter(r.normal(0, 1, (H, W)), 30); light = np.exp(0.35 * u_ / u_.std()); enc = lambda z: 255 * np.where(z <= 0.0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - 0.055); ph = enc(np.clip(own * light[..., None] ** e, 0, 1)); Y = ph.mean(2); g_ = np.ones((H, W), bool); k = cp["lit"](ph, g_, e)
    mid = np.median(ph[np.abs(Y - np.median(Y)) < 2], 0); top = np.median(ph[np.abs(Y - np.quantile(Y, 0.8)) < 2], 0); got = cp["brighter"](mid[None, None], k)[0, 0]
    if np.abs(got / top - 1).max() > 0.08 or np.abs(cp["brighter"](ph, np.ones(3)) - ph).max() > 0.1 or top.mean() < mid.mean():
        bad.append(f"(21) seed {seed} case {case}: {mid.round()} is brightened to {got.round()}, the photo's lit cloth is {top.round()}")
for case in range(12):
    r = np.random.default_rng(23000 + 1000 * seed + case); ppc_ = r.uniform(14, 26); y, x = np.mgrid[:260, :320].astype(float); c0 = 160 + r.uniform(-4, 4); deep = r.uniform(0.25, 0.5) if case % 2 else 0.0; pitch = r.uniform(0.3, 0.5) * ppc_; half = np.radians(r.uniform(30, 50))
    ribs_ = 1 + r.uniform(0.1, 0.25) * np.sin(2 * np.pi * (np.abs(x - c0) * np.sin(half) - y * np.cos(half)) / pitch); line_ = 1 - deep * np.exp(-((x - c0 - r.uniform(-0.04, 0.04) * (y - 130)) / (0.05 * ppc_)) ** 2); a = np.clip(np.array([90., 30, 45]) * (ribs_ * line_ * (1 + r.normal(0, 0.04, x.shape)))[..., None], 0, 255)
    got = cp["mitre_look"](a, 160, 90, 90 + 3 * ppc_, ppc_); want = deep * 0.8
    if (got > 0) != (deep > 0) or abs(got - want) > want / 2:
        bad.append(f"(23) seed {seed} case {case}: a seam {deep:.2f} deep is read as {got:.2f}")
import cv2
for case in range(8):
    r = np.random.default_rng(22000 + 1000 * seed + case); c = r.uniform(30, 120, 3); own_ = c + r.uniform(90, 130); k = r.uniform(1.5, 3.5); w, h = int(r.integers(60, 100)), int(r.integers(36, 60)); D = 8
    def big(plain=False, q=np.random.default_rng(r.integers(1 << 30))):      # the label at D times the first photo's size
        z = np.ones((h * D, w * D))
        while not plain and z.std() < 0.3:      # a print that shows
            x, y = q.integers(0, w * D - 60), q.integers(0, h * D - 40); z[y:y + int(q.integers(12, 40)), x:x + int(q.integers(20, 60))] = 0.15
        return z
    def shot(z, scale, H, W, x, y, dim=1.0):      # a photo of it, its upper left corner at x, y
        a = cv2.resize(z, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA); o = np.tile(c, (H, W, 1)) * (1 + r.normal(0, 0.03, (H, W, 1))); o[y:y + a.shape[0], x:x + a.shape[1]] = own_ * a[..., None]; return np.clip(cv2.GaussianBlur(o, (3, 3), 0.6) * dim, 0, 255)
    z1 = big(); x, y = int(r.integers(30, 120)), int(r.integers(30, 120)); a = shot(z1, 1, 260, 300, x, y); m_ = np.zeros(a.shape[:2], bool); m_[y:y + h, x:x + w] = True; X2, Y2 = int(r.integers(24, 60)), int(r.integers(24, 60)); near_ = shot(z1, k, 300, 440, X2, Y2, r.uniform(0.7, 1.2)); wrong = shot(big(), k, 300, 440, X2, Y2); import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        got, none, plain_ = cp["closeup"](a, m_, [wrong, near_]), cp["closeup"](a, m_, [wrong]), cp["closeup"](shot(big(True), 1, 260, 300, x, y), m_, [near_])
    why = "the label was not found" if got is None else "another label was taken for it" if none is not None else "something was found for a plain one" if plain_ is not None else ""
    if not why:
        b, solid, k_, x0, y0 = got; gx, gy = np.meshgrid(np.arange(x + 3, x + w - 3), np.arange(y + 3, y + h - 3)); S_ = cp["sample"](b, (gx - x0) * k_, (gy - y0) * k_); so = cp["sample"](solid[..., None], (gx - x0) * k_, (gy - y0) * k_); off = max((np.corrcoef(S_[2:-2, 2:-2].mean(2).ravel(), a[y + 5 + dy:y + h - 5 + dy, x + 5 + dx:x + w - 5 + dx].mean(2).ravel())[0, 1], abs(dx) + abs(dy)) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2))
        why = f"scale {k_:.2f}, not {k:.2f}" if abs(k_ / k - 1) > 0.02 else f"it lies {off[1]} px off" if off[1] > 1 else f"its colour is {S_.mean((0, 1)).round()}, not {a[m_].mean(0).round()}" if np.abs(S_.mean((0, 1)) / a[m_].mean(0) - 1).max() > 0.08 else "it has holes" if so[6:-6, 6:-6].min() < 0.99 else ""
    if why:
        bad.append(f"(22) seed {seed} case {case}: {why}")
for case in range(40):
    r = np.random.default_rng(18000 + 1000 * seed + case); c = r.uniform(60, 230, 3); c[r.integers(3)] *= 0.4; rib = lambda k: (k * (1 + 0.15 * np.sin(np.arange(200) / 3))[None, :, None] + r.normal(0, 4, (40, 200, 3))).clip(0, 255); other = np.roll(c, int(r.integers(1, 3)))
    l, k = r.uniform(0.6, 1.1), r.uniform(0.3, 0.68) if case % 2 else r.uniform(1.5, 2); near = (c * l + r.normal(0, 4, (20, 200, 3))).clip(0, 255); same = cp["same_cloth"]
    got = [same(rib(c * l), near, c), same(rib(other), near, c), same(rib(k * l * c), near, c) and k * l * c.max() < 220, same(rib(other), other * np.ones((20, 200, 1)), c)]
    if np.abs(other / other.sum() - c / c.sum()).max() > 0.15 and got != [True, False, False, False]:
        bad.append(f"(18) seed {seed} case {case}: cloth {c.round()}: its own rib, one of {other.round()}, one {k:.2f} times as light, and that other colour all over are called {got}, should be yes, no, no, no")
    edge = int(r.integers(6, 30)); on = np.zeros((60, 200)); on[edge + 4:] = 1; st = [cp["band_start"](np.where(np.arange(60)[:, None, None] < edge, 238.0, c * r.uniform(0.7, 1.2)) * np.ones((60, 200, 3)), 40, z) for z in (on, 0 * on)]
    if st[1] is not None or st[0] is None or abs(st[0] - edge - 2) > 1:
        bad.append(f"(25) seed {seed} case {case}: the edge at row {edge} of cloth {c.round()} begins at {st[0]}, not {edge + 2}; without a garment there {st[1]}")
for case in range(4):
    r = np.random.default_rng(1000 * seed + case); tagn = f"seed {seed} case {case}"; col = r.uniform(40, 200, 3)
    # (1)
    H, W = 260, 320; t = gaussian_filter(r.normal(0, 1, (H, W)), (3, 1)); t = t / t.std() * 0.06; a = col * (1 + t)[..., None]; good = np.ones((H, W), bool); x0, y0 = r.integers(120, 200), r.integers(60, 140); good[y0:y0 + 50, x0:x0 + 60] = False; a[~good] = 0
    o = cp["quilt"](a, good, 300, 400, 50, 14, r); d = lambda z: np.abs(np.diff(z.mean(2), axis=1)); jump, own = [d(o)[:, k * 36 - 1:k * 36 + 14].max(1).mean() for k in range(1, 10)], d(a[:, :x0 - 2])
    own = np.mean([own[:, k:k + 15].max(1).mean() for k in range(0, 90, 15)])
    if o.min() < 0.5 * col.min() or np.max(jump) > 1.25 * own:
        bad.append(f"(1) {tagn}: cloth as dark as {o.min():.0f} (its own colour {col.min():.0f}), a join {np.max(jump) / own:.2f} times as rough as the cloth")
    # (2) a rib 36 px high on an arc, its lit rim, 60-ish ribs of its own period, the body's cloth below its seam
    S = 420; yy, xx = np.mgrid[:S, :S].astype(float); R = r.uniform(130, 170); cy = 40.0; q = np.hypot(xx - S / 2, yy - cy); v, per = q - R, r.uniform(8, 12); u = np.arctan2(xx - S / 2, yy - cy) * R; rib, hi = 1 + 0.25 * np.sin(2 * np.pi * u / per), 36
    L = np.where(v < 0, 0.35, np.where(v < hi, rib, 1.0)) * np.where(np.abs(v - hi) < 1.5, 0.5, 1); ph = np.clip(gaussian_filter(L, 0.6)[..., None] * col * 0.8, 0, 255); th = np.linspace(-0.9, 0.9, 300); off = gaussian_filter1d(r.normal(0, 1, 300), 25); off = off / np.abs(off).max() * 5
    path = np.c_[S / 2 + (R + off) * np.sin(th), cy + (R + off) * np.cos(th)]; s, _ = cp["level"](cp["straighten"](ph, path, (S / 2, S), 70, -14), 9); k = cp["band_start"](s, 26); z = s[:, 25:-25].mean(2); row = np.array([gaussian_filter1d(z[:, c], 0.8)[k + hi - 12:k + hi + 13].argmin() for c in range(z.shape[1])]) - 12
    f = np.abs(np.fft.rfft(z[k + 8:k + 26].mean(0) - z[k + 8:k + 26].mean(), 8192)); got = 8192 / max(f[20:].argmax() + 20, 1)
    if row.std() > 1.2 or abs(np.median(row)) > 3 or abs(got / per - 1) > 0.05:
        bad.append(f"(2) {tagn}: the rib's seam is {np.median(row):.0f} px off its place and wanders by {row.std():.1f} px; ribs every {got:.1f} px ({per:.1f})")
    # (3)
    n = 500; x = np.arange(n); lit = 1 + 0.5 * np.sin(2 * np.pi * x / r.uniform(190, 280) + r.uniform(0, 6)); ribs = 1 + 0.25 * np.sin(2 * np.pi * x / per); s = np.ones((40, 1, 1)) * (lit * ribs)[None, :, None] * col * 0.5; e = cp["even_band"](s, col, 16, 8); c = e[20].mean(1)[60:-60]; low = gaussian_filter1d(c, 20)[40:-40]
    if np.abs(low / col.mean() - 1).max() > 0.12 or not 0.7 < (c / gaussian_filter1d(c, 20)).std() / (ribs.std()) < 1.15:
        bad.append(f"(3) {tagn}: the light still differs by {100 * np.abs(low / col.mean() - 1).max():.0f} %, ribs {(c / gaussian_filter1d(c, 20)).std() / ribs.std():.2f} of their strength")
    # (4)
    part = np.zeros(n, bool); g = int(r.integers(120, 260)); part[g:g + 200] = True; cr = gaussian_filter(r.normal(0, 1, (60, n)), (6, 4)); cr /= cr.std(); s = (1 + gaussian_filter(r.normal(0, 1, (60, n)), 0.6) * 0.04 + np.where(part, cr * 0.15, 0))[..., None] * col; ok = cp["quiet"](s, col, 20, 32); wrong = ok & part; wrong[:g + 10] = wrong[g + 190:] = False
    if ok.sum() < 32 or wrong.mean() > 0.02:
        bad.append(f"(4) {tagn}: {ok.sum()} columns chosen, {wrong.sum()} of them creased")
    # (5) the garment lies right of its slanted outline, whose rim is dark; the seam runs from the shoulder point down into it
    yy, xx = np.mgrid[:260, :300].astype(float); an = r.uniform(0.6, 0.95); w = -(xx - 100) * np.sin(an) + (yy - 60) * np.cos(an); u = (xx - 100) * np.cos(an) + (yy - 60) * np.sin(an); deep, off, shade5 = r.uniform(0.13, 0.26), r.uniform(0.36, 0.5), r.uniform(0.45, 0.8); rim = xx - 90 + (60 - yy) * 0.1; m5 = rim > 0
    grain5 = lambda: 1 + gaussian_filter(r.normal(0, 1, (260, 300)), 1) * 0.04; groove5 = 1 - deep * np.exp(-(w / 2.0) ** 2); st5 = 1 + 0.25 * np.sin(2 * np.pi * u / 3.3) * np.exp(-((np.abs(w) - off * 20) / 1.2) ** 2); edge5 = 1 - 0.7 * np.exp(-(rim / 2.0) ** 2)
    look = [cp["seam_look"]([(np.where(m5[..., None], np.clip((grain5() * k * edge5)[..., None] * col, 0, 255), 250), m5, (100, 60), 1) for _ in range(3)], 20) for k in (groove5 * st5, groove5, 1, 1 - shade5 * np.exp(-(w / 2.0) ** 2))]
    side5 = [cp["seam_look"]([(np.where(m5[..., None], np.clip((grain5() * groove5 * (1 + 0.25 * np.sin(2 * np.pi * u / 3.3) * np.exp(-((k * w - off * 20) / 1.2) ** 2)) * edge5)[..., None] * col, 0, 255), 250), m5, (100, 60), 1) for _ in range(3)], 20)[1] for k in (1, -1)]      # stitches on one side only: there, as far off as they are, and nowhere else
    if any(x[i] is None or abs(x[i] - off) > 0.08 or x[1 - i] is not None for x, i in zip(side5, (0, 1))):
        bad.append(f"(5) {tagn}: stitches at {off:.2f} cm on one side of the seam, then on the other: read as {side5}")
    two5 = [(np.where(m5[..., None], np.clip((grain5() * k * edge5)[..., None] * col, 0, 255), 250), m5, (100, 60), 1) for k in (1 - 0.13 * np.exp(-(w / 2.0) ** 2), 1 - 0.26 * np.exp(-(w / 2.0) ** 2))]; one5, all5 = [cp["seam_look"](v5, 20)[0] for v5 in (two5[:1], two5[::int(r.choice([1, -1]))])]
    if one5 is None or all5 is None or abs(all5 - one5) > 1e-6:
        bad.append(f"(5) {tagn}: a seam seen {one5} deep in one place and deeper in another is read as {all5}, not as the lesser")
    if look[0][0] is None or abs(look[0][0] - deep) > 0.13 or any(x is None or abs(x - off) > 0.08 for x in look[0][1]) or look[1][0] is None or look[1][1] != (None, None) or look[2] != (None, (None, None)) or look[3] != (None, (None, None)):
        bad.append(f"(5) {tagn}: a seam {100 * deep:.0f} % dark with stitches at {off:.2f} cm, the same without stitches, no seam, the shade of an overlap {100 * shade5:.0f} % dark: read as {look}")
    # (6)
    H, W = 300, 300; yy, xx = np.mgrid[:H, :W]; g = 0.55 + 0.45 * np.clip((xx - 60) / 200, 0, 1); tag = np.zeros((H, W), bool); tag[110:180, 100:190] = True; own = col * r.uniform(0.45, 0.65); a = np.where(tag[..., None], own, col) * g[..., None] * (1 + r.uniform(0.1, 0.15) * r.permutation([-1, 0, 1])); sm = np.zeros_like(tag); sm[130:150, 190:202] = True; a[sm] = own * 0.8; cut = tag | sm
    z, core = cp["label_piece"](a, cut, np.ones((H, W), bool), col, 20); err = np.abs(z[tag] / own - 1).mean(0).max()
    if err > 0.07 or not core[112:178, 102:188].all() or (core & ~tag).any():
        bad.append(f"(6) {tagn}: the label's colour is {100 * err:.0f} % off, {100 * core[tag].mean():.0f} % of it kept, {(core & ~tag).sum()} px that are not it")
    # (6b) the photo's dark channels are a level or two off: a white label on a deep wine or navy stays as white as it is
    deep6 = np.array([r.uniform(45, 90), r.uniform(5, 14), r.uniform(12, 30)])[r.permutation(3)]; white = np.full(3, r.uniform(215, 242)); off6 = r.uniform(0.5, 1.2, 3) * r.choice([-1, 1], 3); z, _ = cp["label_piece"](np.where(tag[..., None], white, deep6 + off6), tag, np.ones((H, W), bool), deep6, 20); got6 = np.median(z[tag], 0)
    if np.ptp(got6) / got6.mean() > 0.05:
        bad.append(f"(6b) {tagn}: a white label on cloth {np.round(deep6)} came out {np.round(got6)}")
    # (7)
    w, dep = r.uniform(6, 10), r.uniform(8, 18); q = np.linspace([0, 60 - dep], [w, 60], 800); P, along = ns["carried_on"](q); dn = (q[-1] - q[0]) / np.linalg.norm(q[-1] - q[0]); no = np.array([dn[1], -dn[0]]); L_ = np.linalg.norm(q[-1] - q[0]); t = r.uniform(-3, L_ + 3, 400); far = r.uniform(0, 3, 400)
    Z = q[0] + t[:, None] * dn + far[:, None] * no; D = np.linalg.norm(Z[:, None] - P[None], axis=2); i = D.argmin(1)
    if np.abs(D.min(1) - far).max() > 0.05 or np.abs(along[i] - t).max() > 0.1:
        bad.append(f"(7) {tagn}: the rib is up to {np.abs(D.min(1) - far).max():.2f} cm off its width, or {np.abs(along[i] - t).max():.2f} cm along it")
for case in range(4):
    r = np.random.default_rng(4000 + 1000 * seed + case); col = r.uniform(60, 200, 3); H, W, px = 64, 700, 20; grain = lambda: 1 + gaussian_filter(r.normal(0, 1, (H, W)), 0.6) * 0.05; row = int(r.integers(38, 52)); cr = gaussian_filter(r.normal(0, 1, (H, W)), (5, 6)); cr /= cr.std(); v, x = np.mgrid[:H, :W]
    st = 0.3 * np.sin(2 * np.pi * x / r.uniform(3.5, 5)) * np.exp(-((v - row) / 1.5) ** 2); s, bare = [(grain() * (1 + 0.12 * cr) * (1 + k))[..., None] * col for k in (st, 0)]; plain = grain()[..., None] * col; o, o2 = cp["stitched"](s, plain, px), cp["stitched"](bare, plain, px); rel = lambda z: z.mean(2) / col.mean() - 1; away = np.abs(v[:, 0] - row) > 8
    kept = np.corrcoef(rel(o)[row], st[row])[0, 1]; left = np.abs(np.polyfit(cr[away].ravel(), rel(o)[away].ravel(), 1)[0]) / 0.12; more = np.abs(rel(o2) - rel(plain)).max(); lit = rel(cp["stitched"](bare * np.where(v < 20, 1.3, 1)[..., None], plain, px))[5:15].mean()
    if kept < 0.85 or left > 0.15 or more > 0.12 or lit > 0.03:
        bad.append(f"(8) seed {seed} case {case}: stitches like the photo's {kept:.2f}, creases left {left:.2f}, a hem without stitches is {more:.2f} off plain cloth, one lit 30 % brighter at its edge still {100 * lit:.0f} %")
for case in range(4):
    r = np.random.default_rng(6000 + 1000 * seed + case); col = r.uniform(60, 160, 3); px = r.uniform(15, 26); H, W, seam = int(3 * px), 500, 1.5 * px; v, x = np.mgrid[:H, :W].astype(float); rib = 0.15 * np.sin(2 * np.pi * x / r.uniform(5, 9)) * (v < seam); notch = 1 - 0.4 * np.exp(-((v - seam) / (0.05 * px)) ** 2)
    shine = 1 + 0.5 * np.exp(-(v / (0.2 * px)) ** 2) + 0.4 * np.exp(-((v - seam + 0.35 * px) / (0.12 * px)) ** 2) - 0.45 * np.exp(-((v - seam - 0.6 * px) / (0.3 * px)) ** 2); s = ((1 + rib) * notch * shine)[..., None] * col; s = s + np.maximum(shine - 1, 0)[..., None] * 40 - np.maximum(1 - shine, 0)[..., None] * (col - col.max()) * -0.3; o = cp["unlit"](s, col, seam + 0.1 * px, px); tint = np.abs(o / o.mean(2, keepdims=True) / (col / col.mean()) - 1).max(); o = o.mean(2) / col.mean(); row = np.median(o, 1); row = row / np.median(row)
    away = np.abs(v[:, 0] - seam) > 0.35 * px; n = int(round(seam)); keep = (o[int(seam * 0.5)] / o[int(seam * 0.5)].mean() - 1).std() / (0.15 / 2 ** 0.5)
    if tint > 0.03 or np.abs(row[away] - 1).max() > 0.12 or row[n - 2:n + 3].min() > 0.8 or not 0.85 < keep < 1.15:
        bad.append(f"(9) seed {seed} case {case}: a row's colour {100 * tint:.0f} % off, rows still {100 * np.abs(row[away] - 1).max():.0f} % off the cloth, seam {100 * (1 - row[n - 2:n + 3].min()):.0f} % dark (40), ribs at {keep:.2f} of their strength")
    H, W = 300, 300; yy, xx = np.mgrid[:H, :W]; h_, w_ = int(r.integers(50, 80)), int(r.integers(80, 130)); tag = np.zeros((H, W), bool); tag[100:100 + h_, 90:90 + w_] = True; own = col * r.uniform(0.5, 0.75); bl = gaussian_filter(r.normal(0, 1, (H, W)), 6); bl = 1 + 0.12 * bl / bl.std(); pr = np.where((xx // 12 + yy // 12) % 2 > 0, 1.6, 0.4); ragged = tag & ~((yy < 104) & (np.sin(xx / 3.0) > 0.6))
    wide = int(r.integers(2, 6)); edge_ = gaussian_filter(np.where(tag[..., None], own * bl[..., None], col), (1.2, 1.2, 0)); core = cp["label_piece"](edge_, binary_dilation(tag, iterations=wide), np.ones((H, W), bool), col, 20)[1]; off = (core != tag).sum() / (2 * (h_ + w_))
    if off > 1.3:
        bad.append(f"(19) seed {seed} case {case}: a label cut {wide} px too wide is drawn {off:.1f} px off its outline")
    for what, pat in (("plain", bl), ("printed", pr)):
        a = np.where(tag[..., None], own * pat[..., None], col); z, core = cp["label_piece"](a, ragged, np.ones((H, W), bool), col, 20); i = np.zeros_like(tag); i[108:92 + h_, 98:82 + w_] = True; rough = (z[i].mean(1) / z[i].mean()).std() / (pat[i] / pat[i].mean()).std(); off = (core != tag).sum() / (2 * (h_ + w_))
        if (not 0.45 < rough < 0.75 if what == "plain" else rough < 0.95) or off > 1.5:
            bad.append(f"(10) seed {seed} case {case}: a {what} label keeps {rough:.2f} of its unevenness, its outline is {off:.1f} px off")
    d = r.uniform(0.35, 1.0) * px; H, W, high = int(5.5 * px), int(r.uniform(14, 26) * px), int(5 * px); v, x = np.mgrid[:H, :W].astype(float); fan = r.uniform(-0.2, 0.2) * (2 * x / W - r.uniform(0.7, 1.3)) ** 3 * v; wander = r.uniform(0, 0.4) * d * np.sin(2 * np.pi * x / W + r.uniform(0, 6)); ph = 2 * np.pi * (x + fan + wander) / d; true = W / ((ph[:high, -1] - ph[:high, 0]).mean() / (2 * np.pi))      # the knit's hem in the photo leans by 0.12 at its ends
    s = (1 - 0.5 * np.clip(np.cos(ph), 0, 1) ** 3 * (v < high) + r.normal(0, 0.06, (H, W)))[..., None] * col; total = int(W * 2.6); o, own = cp["rib_run"](s, high, total, px); u = np.arange(total); q = o[:high].mean(2); q = q / q.mean() - 1; w = int(2 * own)
    ang = np.stack([gaussian_filter1d((q[a:a + w].mean(0) * np.exp(-2j * np.pi * u / own)), own, mode="nearest") for a in range(0, high - w, w)])[:, w:-w]; mean = ang.sum(); off = np.abs(np.angle(ang * np.conj(mean))).max() / (2 * np.pi); weak = np.abs(ang).min() / np.median(np.abs(ang))
    if off > 0.12 or weak < 0.5 or abs(own / true - 1) > 0.05 or o.shape != (H, total, 3):
        bad.append(f"(11) seed {seed} case {case}: ribs up to {off:.2f} of their distance out of place, the weakest at {weak:.2f}; distance {own:.1f} px, {true:.1f} in the photo")
    deep = r.uniform(1.2, 3.6); v = np.arange(int(5 * px))[:, None] / px; light = 1 + 0.5 * np.exp(-(v / 0.3) ** 2) + r.uniform(-0.12, 0.12) * np.sin(v * r.uniform(0.5, 1.5)); rib = 1 + 0.2 * np.sin(2 * np.pi * np.arange(300)[None] / r.uniform(3, 12)) * (v < deep); line = 1 - r.uniform(0.25, 0.5) * np.exp(-((v - deep) / 0.06) ** 2) + 0.2 * np.exp(-((v - deep - 0.15) / 0.06) ** 2)
    for seam in (True, False):
        s = (light * rib * (line if seam else 1) * r.normal(1, 0.05, (len(v), 300)))[..., None] * col; z = cp["band_depth"](s, px)
        if (z is None or abs(z / px - deep) > 0.1) if seam else z is not None:
            bad.append(f"(12) seed {seed} case {case}: band {deep:.2f} cm deep, {'seam' if seam else 'no seam'}; found {None if z is None else round(z / px, 2)}")
    # (13) to (16)
    e = r.uniform(0.6, 1.4, 3); own = r.uniform(0.03, 0.2, 3); yy, xx = np.mgrid[:160, :200]; part = own * [0.2126, 0.7152, 0.0722]; far13 = (r.uniform(0.12, 0.3), r.uniform(0.4, 0.5), r.uniform(0.5, 0.8))[case % 3]      # the light 1.3 to 1.8, 2.2 to 2.7 or more times apart
    lum = np.exp(far13 / (e @ part / part.sum()) * np.sin(yy / r.uniform(15, 40) + xx / r.uniform(15, 40))); lin_ = own * lum[..., None] ** e; pl = np.ones(lum.shape, bool); lin_[40:70, 60:110] = r.uniform(0, 1, 3); pl[34:76, 54:116] = False
    srgb_ = lambda z: 255 * np.where(z <= 0.0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - 0.055); got = cp["light_colour"](srgb_(np.clip(lin_, 0, 1)), pl, 3); gl = np.log(lin_[pl] @ [0.2126, 0.7152, 0.0722]); want_ = np.clip([np.polyfit(gl, np.log(lin_[pl][:, c]), 1)[0] for c in range(3)], 0.5, 1.5)
    wide = np.ptp(np.quantile(gl, [0.05, 0.95])) / np.log(2)      # how far the light differs, in doublings; near one the blur decides
    want_ = want_ if wide > 1 else np.ones(3)
    if lin_[pl].max() < 1 and abs(wide - 1) > 0.08 and np.abs(got - want_).max() > 0.06 or not np.allclose(cp["light_colour"](np.full((50, 50, 3), 90.0), np.ones((50, 50), bool), 3), 1):
        bad.append(f"(13) seed {seed} case {case}: colour follows the light by {want_.round(2)}, read {got.round(2)}")
    sx, sy = r.uniform(-1, 1, 2); P_ = r.uniform(10, 40); B_ = cp["bumps"]((sx * np.arange(50)[None] - sy * np.arange(40)[:, None]) / P_ + r.uniform(0, 3), P_) / 255 * 2 - 1; true = np.array([-sx, -sy, 1]) / np.sqrt(1 + sx * sx + sy * sy)      # y up: rows run down
    if np.abs(B_ - true).max() > 0.012 or np.abs(cp["bumps"](np.full((9, 9), 2.0), P_).astype(int) - [128, 128, 255]).max() > 1:
        bad.append(f"(14) seed {seed} case {case}: cloth rising by {sx:.2f} to the right and {sy:.2f} upwards has the normal {B_[5, 5].round(2)}, not {true.round(2)}")
    b_ = col * r.normal(1, 0.15, (60, int(r.integers(150, 400)), 1)); at_ = r.uniform(25, 50); z = cp["fine_rib"](b_, at_); top_ = z[:int(at_) - 3]; own_ = b_[:int(at_) - 3].mean((0, 1)); run = np.abs(np.diff(np.r_["1", top_, top_][0].mean(1)))
    if np.ptp(top_, axis=0).max() > 1e-6 or np.abs(top_.mean((0, 1)) / own_ - 1).max() > 0.05 or not np.allclose(z[int(at_) + 1:], b_[int(at_) + 1:]) or run[b_.shape[1] - 1] > run.max() * 1.0001 or run.max() == 0:
        bad.append(f"(15) seed {seed} case {case}: the fine rib is not one colour with upright ribs above the seam and the photo's below it")
    n24 = int(r.integers(250, 400)); d24 = r.uniform(0.08, 0.3); per = r.uniform(2.1, 4); shade24 = 1 + 0.3 * np.sin(2 * np.pi * np.arange(n24) / r.uniform(120, 300)); wav = np.sin(2 * np.pi * np.arange(n24) / per); g24 = [cp["rib_depth"](((1 + k * wav) * shade24 * r.normal(1, 0.04, (40, n24)))[..., None] * col, 34) for k in (d24, 0)]
    if abs(g24[0] - d24) > max(0.2 * d24, 0.02) or g24[1] > 0.03:
        bad.append(f"(24) seed {seed} case {case}: ribs {d24:.2f} deep, {per:.1f} px apart, read as {g24[0]:.2f}; none as {g24[1]:.2f}")
    grain = r.normal(1, 0.02, (60, 400)); dots = np.sign(np.sin(2 * np.pi * np.arange(400) / r.uniform(5, 9))); mk = lambda k: ((1 - k * (0.5 + 0.5 * dots)[None] * np.exp(-((np.arange(60) - 38) / 1.5) ** 2)[:, None]) * grain)[..., None] * col; k1, k2 = r.uniform(0.12, 0.22), r.uniform(0.3, 0.5); f_ = [cp["firm"](mk(k), 24) for k in (0, k1, k2)]
    if not f_[0] < 0.5 * f_[1] or not f_[1] < f_[2]:
        bad.append(f"(16) seed {seed} case {case}: stitches of strength 0, {k1:.2f}, {k2:.2f} are given {np.round(f_, 2)}")
    if case % 4 == 0:
        yy, xx = np.mgrid[:260, :420]; amp = 0.03 + 0.05 * (0.5 + 0.5 * np.sin(xx / r.uniform(20, 45) + r.uniform(0, 6))); ph_ = np.clip(col * (1 + amp * gaussian_filter(r.normal(0, 1, (260, 420)), 0.6) / 0.42)[..., None], 0, 255); gd = np.ones((260, 420), bool); gd[:12] = gd[:, :12] = False
        fl = cp["even_grain"](ph_, gd); st_ = cp["quilt"](fl, gd, 200, 300, 65, 17, r); rough = lambda z: np.median(np.sqrt(gaussian_filter((z.mean(2) - gaussian_filter(z.mean(2), 2)) ** 2, 12))) / z.mean(); want_, got_ = rough(ph_[14:, 14:]), rough(st_)
        if not 0.8 < got_ / want_ < 1.25 or np.abs(st_.mean((0, 1)) / col - 1).max() > 0.05:
            bad.append(f"(17) seed {seed} case {case}: grain {100 * want_:.1f} % in the photo, {100 * got_:.1f} % in the sheet")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
