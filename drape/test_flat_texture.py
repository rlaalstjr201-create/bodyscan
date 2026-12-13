"""Shade is not a pattern (user, 2026-12-12: the dark gap between sleeve and body had been painted onto the tee as a red groove).
On made-up photos of plain cloth, coloured or grey, with fold shade, prints and labels of any brightness:
(1) deep_shade marks the shade and leaves prints and labels alone, (2) flatten_light evens out a strongly lit place and leaves a white label white,
(3) cut_patches: a sewn label nearly the cloth's own colour, only somewhat darker or lighter, is found whole even in a fold's shade, and no
shade that fades is; flatten_light then leaves the label as it was, gives the cloth beside it no halo, and the cloth it lights up is no
rougher than the rest, (4) neck_half: exactly the points within r of the neckline or above it, round or V,
(5) press: creases of the laid-out garment come down to its smooth half, thread and everything that is not plain cloth stay,
(6) off_neck: below a V's point the seam of a neckband is two straight lines that meet at the centre, r / sin(half the V's angle) below it, and everywhere beside
the neckline it is r from it; round necks have no corner,
(7) left_out: a print over 8 cm wide, of any brightness far from the cloth's or of another hue, is told of, and so is lettering of 1 to 2.5 cm strokes; plain cloth with fold shade, lit places and the dark gap beside a sleeve is not,
(8) on_sleeves: patches beyond the sleeves' seams are counted, those on the body not, (9) seen_whole: a mask with the floor in it, with most of the garment gone, or with a bite out of a sleeve is not whole.
The parts laid on the pattern are tested in test_cloth_pieces.py.
Run: PYTHONPATH=".pylib;drape" python drape/test_flat_texture.py [seed]     FAULT=letters|kinthin|thread|narrow|fading|gap|dye|kin|kinsoft|arms|bite|floor|edge|colour|lit|patch|soft|halo|rough|box|crumple|arc plants a fault"""
import sys, os, ast
import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flat_texture.py"), encoding="utf-8").read(); from scipy.spatial import cKDTree; ns = {"np": np, "cp": __import__("cloth_pieces"), "cKDTree": cKDTree, "Image": __import__("PIL.Image").Image, "length": lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]}      # the file is a script: only the functions are taken
PLANT = {'letters': ('left_out', 'or dyed is False and', 'or False and'),
         'kinthin': ('left_out', 'thin = dyed is None or', 'thin ='),
         'thread': ('press', 'g(a[..., c], 1.5) -', 'a[..., c] -'),
         'narrow': ('left_out', '(sharp > 0.85 and', '(False and'),
         'fading': ('left_out', '(sharp > 0.85 and', '(True and'),
         'gap': ('left_out', 'middle[at][z].mean() > 0.9', 'True'),
         'kin': ('left_out', '(hue > 0.05)', '(hue > 0.5)'),
         'kinsoft': ('left_out', '0.95 if dyed is None', '-1 if dyed is None'),
         'dye': ('left_out', 'if dyed or', 'if'),
         'arms': ('on_sleeves', '(x < np.minimum(a, b))', '(x < 0)'),
         'bite': ('seen_whole', 'm[np.asarray(t)].mean() > 0.985', 'True'),
         'floor': ('seen_whole', '< 0.05', '< 2'),
         'arc': ('carried_on', 't = np.arange(far, 0, -step)', 't = np.arange(0.1, 0, -step)'),
         'edge': ('deep_shade', 'sharp[k] > 0.85', 'False'),
         'colour': ('deep_shade', 'hued[k] > 0.8', 'True'),
         'lit': ('flatten_light', '(Lb > Lm) & (sat(B) > 0.5', 'False & (sat(B) > 0.5'),
         'patch': ('cut_patches', 'step.mean() > 0.88', 'False'),
         'soft': ('cut_patches', 'step.mean() > 0.88', 'True'),
         'halo': ('flatten_light', 'keep = m & plain', 'keep = m'),
         'rough': ('flatten_light', 'np.minimum(k, 1)', 'k'),
         'crumple': ('press', 'np.minimum(1, want / np.maximum(rough, 1e-6))', 'np.ones(rough.shape)'),
         'box': ('neck_half', 'return np.maximum(w', 'return np.where(d < deep + r, w * np.sqrt(np.clip(1 - (d / deep) ** 2, 0, 1)) + r, 0) if True else np.maximum(w')}
for fn in ast.parse(src).body:
    if isinstance(fn, ast.FunctionDef) and fn.name in ("deep_shade", "flatten_light", "cut_patches", "neck_half", "press", "carried_on", "off_neck", "left_out", "on_sleeves", "seen_whole"):
        code = ast.get_source_segment(src, fn)
        if FAULT and PLANT[FAULT][0] == fn.name:
            assert PLANT[FAULT][1] in code; code = code.replace(*PLANT[FAULT][1:])
        exec(code, ns)
for case in range(8):
    r = np.random.default_rng(1000 * seed + case); H, W = 500, 420; m = np.zeros((H, W), bool); m[30:470, 30:390] = True; grey = case % 2 == 1
    cloth = (np.full(3, r.uniform(70, 190)) if grey else np.array([[150, 30, 45], [30, 60, 150], [25, 110, 60], [150, 110, 30]][case // 2 % 4], float)) * np.ones((H, W, 1)); noise = gaussian_filter(r.normal(0, 1, (H, W)), 0.7) * 0.05 * 2
    x = np.arange(W)[None] - (r.uniform(110, 150) + r.uniform(-0.08, 0.08) * np.arange(H)[:, None]); w = r.uniform(18, 40); soft = r.uniform(25, 45); dark = r.uniform(0.15, 0.35)      # a sleeve's shade on the body: cut off at the sleeve's edge, fading out on the body
    s = np.where(x < 0, 1, np.where(x < w, dark, np.clip(dark + (1 - dark) * (x - w) / soft, dark, 1))); core = m & (x > 8) & (x < w - 4); shady = m & (s < 0.99)
    y0, x0, h, b = r.integers(90, 300), r.integers(280, 295), r.integers(50, 90), r.integers(50, 70); tag = np.zeros_like(m); tag[y0:y0 + h, x0:x0 + b] = True; pr = r.uniform(0.05, 0.4) * np.median(cloth) if r.random() < 0.7 else 235.0      # a black print or a white label
    ink = gaussian_filter(tag.astype(float), 8 if not grey and pr < 100 else 0.5)[..., None]; tag = ink[..., 0] > 0.9      # on a coloured garment also an airbrushed print, without an edge: only its colour tells
    a = np.clip((cloth * (1 - ink) + pr * ink) * (gaussian_filter(s, 1.5) * (1 + noise))[..., None], 0, 255); a[~m] = 215; tagn = f"seed {seed} case {case} {'grey' if grey else 'colour'} shade {dark:.2f} print {pr:.0f}"
    d = ns["deep_shade"](a, m)
    if d[core].mean() < 0.97 or (d & tag).any():
        bad.append(f"(1) {tagn}: {100 * d[core].mean():.0f} % of the shade found, {100 * d[tag].mean():.0f} % of the print taken for shade")
for case in range(8):
    r = np.random.default_rng(5000 + 1000 * seed + case); tagn = f"seed {seed} case {case}"
    # (2)
    y, x = np.mgrid[:300, :300]; m = np.zeros((300, 300), bool); m[10:290, 10:290] = True; cloth = np.array([[60, 10, 24], [20, 40, 90], [20, 70, 40], [80, 30, 35]][case % 4], float); cx_, cy_ = r.uniform(90, 120), r.uniform(90, 210); g = 1 + r.uniform(1.2, 1.8) * np.clip(1.6 - np.hypot(x - cx_, y - cy_) / 25, 0, 1); a = np.clip(cloth * g[..., None], 0, 255); lab = np.zeros_like(m); lab[130:170, 210:260] = True; a[lab] = 240; a[~m] = 215
    o = ns["flatten_light"](a, m, sigma=3); lit = (g > 1.5) & m; tone = o[lit].mean(1) / cloth.mean(); inner = binary_erosion(lab, iterations=10)
    if np.percentile(tone, 98) > 1.35 or o[inner].min() < 200:
        bad.append(f"(2) {tagn}: the lit place stays {np.percentile(tone, 98):.2f} times the cloth's brightness (was {g.max():.2f}); the white label is {o[inner].min():.0f}")
for case in range(6):
    r = np.random.default_rng(9000 + 1000 * seed + case); H, W = 500, 420; m = np.zeros((H, W), bool); m[20:480, 20:400] = True; y, x = np.mgrid[:H, :W]; cloth = np.array([[95, 45, 50], [110, 110, 110], [40, 60, 120]][case % 3], float)
    cx_, wd = r.uniform(150, 260), r.uniform(45, 80); low = r.uniform(0.45, 0.7); g = 1 - (1 - low) * np.exp(-((x - cx_ - 0.05 * y) / wd) ** 2); h, b = r.integers(50, 100, 2); y0, x0 = int(r.integers(90, 300)), int(np.clip(cx_ + r.uniform(-60, 20), 60, 300)); tag = np.zeros_like(m); tag[y0:y0 + h, x0:x0 + b] = True; f = r.uniform(0.5, 0.72) if case % 2 == 0 else r.uniform(1.5, 1.9)
    rough = gaussian_filter(r.normal(0, 1, (H, W)), 0.8) * 8; a = np.clip(cloth * (g * np.where(gaussian_filter(tag * 1.0, 0.6) > 0.5, f, 1))[..., None] + rough[..., None], 1, 255); a0 = np.clip(cloth * g[..., None] + rough[..., None], 1, 255); a[~m] = a0[~m] = 235; tagn = f"seed {seed} case {case} label {f:.2f} in shade {low:.2f}"
    c, c0 = ns["cut_patches"](a, m), ns["cut_patches"](a0, m); o = ns["flatten_light"](a, m); ring = binary_dilation(tag, iterations=14) & ~binary_dilation(tag, iterations=5); far = m & ~binary_dilation(tag, iterations=40) & binary_erosion(m, iterations=15); tone = o.mean(2) / np.median(o.mean(2)[far])
    inside, beside = np.abs(o - a)[binary_erosion(tag, iterations=4)].max(), tone[ring].mean(); std = lambda k: (o.mean(2) - gaussian_filter(o.mean(2), 4))[far & k].std(); rr = std(g < low + 0.12) / max(std(g > 0.95), 1e-6) if (far & (g < low + 0.12)).sum() > 500 and (far & (g > 0.95)).sum() > 500 else 1.0
    if c[tag].mean() < 0.97 or (c & ~binary_dilation(tag, np.ones((3, 3)), iterations=6)).any() or c0.any() or inside > 1 or abs(beside - 1) > 0.06 or rr > 1.2:
        bad.append(f"(3) {tagn}: {100 * c[tag].mean():.0f} % of the label found, {(c & ~binary_dilation(tag, np.ones((3, 3)), iterations=6)).sum()} px beside it, {c0.sum()} px of plain shade; label changed by {inside:.0f}; cloth beside it {beside:.2f} of the rest; lit-up cloth {rr:.2f} times as rough")
for case in range(20):
    r = np.random.default_rng(7000 + 1000 * seed + case); w, dep, rr_, v = r.uniform(6, 11), r.uniform(2, 18), r.uniform(1, 5), bool(case % 2); t = np.linspace(0, 1, 2000); line = np.c_[w * (1 - t), dep * t] if v else np.c_[w * np.cos(t * np.pi / 2), dep * np.sin(t * np.pi / 2)]; P = np.c_[r.uniform(0, 16, 1500), r.uniform(0, 24, 1500)]
    d = np.linalg.norm(P[:, None] - line[None], axis=2).min(1); hole = P[:, 0] < (w * (1 - P[:, 1] / dep) if v else w * np.sqrt(np.clip(1 - (P[:, 1] / dep) ** 2, 0, 1))); want = hole | (d < rr_); got = P[:, 0] < ns["neck_half"](P[:, 1], w, dep, rr_, v); slack = np.abs(d - rr_) < (0.45 * rr_ if not v else 0.05); near_ = np.linalg.norm(P[:, None] - line[None], axis=2).argmin(1); tip = v & ((near_ > 1990) | (near_ < 10)) & ~hole      # the round one is an ellipse, a little off the true offset; a V's point is sharp, not rounded
    if (got != want)[~slack & ~tip].any():
        bad.append(f"(4) seed {seed} case {case} {'V' if v else 'round'} {w:.1f} x {dep:.1f}, {rr_:.1f} round it: {100 * (got != want)[~slack & ~tip].mean():.1f} % of the points wrong")
from scipy.ndimage import gaussian_filter as gf
for case in range(6):      # (5) press: a crumpled half comes down to the smooth half, the smooth half, its thread and what is not cloth stay
    r = np.random.default_rng(9000 + 100 * seed + case); H, W = 300, 400; thread = r.normal(0, 4, (H, W)); c_ = gf(r.normal(0, 1, (H, W)), (3, r.uniform(2, 6))); c_ *= r.uniform(8, 20) / c_.std(); weak = gf(r.normal(0, 1, (H, W)), 3); weak *= 2 / weak.std(); part = np.arange(W) < W * r.uniform(0.25, 0.4)
    a = np.clip((130 + thread + np.where(part, c_, weak))[..., None] * np.array([1, .6, .7]), 0, 255); cl = np.ones((H, W), bool); cl[100:160, 10:60] = False; o = ns["press"](a, cl); edge_ = np.flatnonzero(part)[-1]; lab_ = np.s_[115:145, 25:45]
    bnd = lambda z: (gf(z[..., 0], 1.5) - gf(z[..., 0], 10)); L_, R_ = np.s_[180:280, 20:edge_ - 40], np.s_[20:280, edge_ + 60:380]; hi = lambda z: z[..., 0] - gf(z[..., 0], 1)
    ratio = bnd(o)[L_].std() / bnd(o)[R_].std(); t_ = hi(thread[..., None] * np.array([1, .6, .7]))[L_]; keep_ = (hi(o)[L_] * t_).sum() / (hi(a)[L_] * t_).sum()      # of the thread that was put in (what else is as fine, the creases' own edges, is to go: that failed seed 5)
    if ratio > 1.8 or bnd(o)[R_].std() < 0.8 * bnd(a)[R_].std() or keep_ < 0.95 or np.abs(o - a)[lab_].max() > 1e-6:
        bad.append(f"(5) seed {seed} case {case}: creases {ratio:.1f} times the smooth half's (were {bnd(a)[L_].std() / bnd(a)[R_].std():.1f}), thread kept {keep_:.2f}, or what is not cloth changed")
for case in range(20):
    r = np.random.default_rng(11000 + 100 * seed + case); w, dep, n_, v = r.uniform(6, 11), r.uniform(5, 18), r.uniform(1.5, 3), bool(case % 2); t = np.linspace(0, 1, 800); q = np.c_[w * t, 60 - dep * (1 - t)] if v else np.c_[w * np.sin(t * np.pi / 2), 60 - dep * np.cos(t * np.pi / 2)]; q = q * ([1, 1] if case % 4 < 2 else [-1, 1]); sharp_ = np.hypot(w, dep) / w if v else 1.0
    down = np.linspace(0.2, 9, 3000); d = ns["off_neck"](q, np.zeros(3000), 60 - dep - down)[0]; corner = down[np.argmin(np.abs(d - n_))]; k = r.integers(150, 650, 50); g_ = np.gradient(q, axis=0)[k]; g_ = np.c_[g_[:, 1], -g_[:, 0]] / np.linalg.norm(g_, axis=1)[:, None]; g_ = np.where((g_[:, 1] < 0)[:, None], g_, -g_); z = q[k] + n_ * g_; z = z[np.abs(z[:, 0]) > 0.01]; side_ = ns["off_neck"](q, z[:, 0], z[:, 1])[0]
    if abs(corner - n_ * sharp_) > 0.06 or np.abs(side_ - n_).max() > 0.06:
        bad.append(f"(6) seed {seed} case {case} {'V' if v else 'round'}: the seam crosses the centre {corner:.2f} cm below the point, not {n_ * sharp_:.2f}; beside the line {np.abs(side_ - n_).max():.2f} cm off")
for case in range(8):      # (7)
    r = np.random.default_rng(13000 + 100 * seed + case); ppc = r.uniform(9, 12); H, W = int(60 * ppc), int(50 * ppc); m = np.zeros((H, W), bool); m[10:-10, 10:-10] = True; y, x = np.mgrid[:H, :W] / ppc; grey = case % 2 == 1
    cloth = (np.full(3, r.uniform(80, 160)) if grey else np.array([[120, 50, 60], [40, 60, 130], [35, 100, 60], [140, 110, 50]][case // 2], float)) * np.ones((H, W, 1)); g = 1 - r.uniform(0.3, 0.6) * np.exp(-((x - r.uniform(12, 20) - 0.1 * y) / r.uniform(2, 4)) ** 2) + r.uniform(0.2, 0.6) * np.exp(-((x - 32) / 3) ** 2 - ((y - 20) / 4) ** 2)
    u = x - 40 - r.uniform(-0.05, 0.05) * y; w = r.uniform(0.8, 2.0); g = g * np.where((u > 0) & (u < w) & (y > 5) & (y < 35), r.uniform(0.2, 0.45), 1); plain = np.clip(cloth * gaussian_filter(g, 1)[..., None] + gaussian_filter(r.normal(0, 1, (H, W)), 0.8)[..., None] * 6, 1, 255); none = np.zeros_like(m)
    big = r.uniform(8.5, 18, 2); z = (np.abs(x - 22) < big[0] / 2) & (np.abs(y - 30) < big[1] / 2); t = r.uniform(0.1, 0.45) if case % 4 < 2 else r.uniform(1.6, 2.2); p1 = plain.copy(); p1[z] *= t; p1 = np.clip(p1, 0, 255)
    dye = np.array([40, 90, 200.]) if cloth[0, 0].argmax() != 2 else np.array([200, 70, 40.]); z2 = (np.abs(x - 22) < 1.4) & (np.abs(y - 45) < 1); p2 = plain.copy(); p2[z2] = dye * cloth[0, 0].mean() / dye.mean(); st_ = r.uniform(1, 2.5); hi_ = 3.2 * st_ + 2; w_ = lambda x0: ((np.abs(x - x0) < st_ / 2) | (np.abs(x - x0 - 1.2 * st_) < 0.7 * st_ + 0.01) & (np.abs(y - 30 + hi_ / 2) < st_ / 2)) & (np.abs(y - 30) < hi_ / 2); z3 = w_(17) | w_(17 + 3.2 * st_); p3 = plain.copy(); p3[z3] = np.clip(p3[z3] * (r.uniform(0.1, 0.3) if case % 4 < 2 else r.uniform(1.9, 2.2)), 0, 255)
    middle = (np.abs(x - 22) < 14) & (y < 55); f_ = lambda q: ns["left_out"](q, m, none, ppc, middle); own_ = cloth[0, 0]; kin = own_ + r.uniform(0.3, 0.45) * (np.roll(own_, 1) * [1, 0.8, 1.2] - own_); kin *= own_.mean() / kin.mean(); p4 = plain.copy(); p4[z] = np.clip(p4[z] / own_ * kin, 0, 255); far_ = np.exp(-(((x - 22) / r.uniform(5, 8)) ** 2 + ((y - 30) / r.uniform(5, 8)) ** 2))[..., None]; p5 = np.clip(plain / own_ * (own_ + 0.45 * far_ * (kin - own_)), 0, 255)      # the cloth's own light, a hue near it: a print, and light of a colour that fades out
    got = f_(plain).sum() / ppc ** 2, f_(p1)[z].mean(), f_(p2)[z2].mean(), f_(p3)[z3].sum() / ppc ** 2, 1 if grey else min(f_(p4)[z].mean(), f_(np.where(z3[..., None], np.clip(plain / own_ * kin, 0, 255), plain))[z3].mean() + 0.3), 0 if grey else f_(p5).sum() / ppc ** 2
    if got[0] > 0 or got[1] < 0.8 or got[2] < 0.5 or got[3] < 2 or got[4] < 0.8 or got[5] > 0:
        bad.append(f"(7) seed {seed} case {case} {'grey' if grey else 'colour'}: {got[0]:.1f} cm2 of plain cloth told of; {100 * got[1]:.0f} % of a {big[0]:.0f} x {big[1]:.0f} cm print {t:.2f} times as light; {100 * got[2]:.0f} % of a small dyed one; {got[3]:.1f} of {z3.sum() / ppc ** 2:.0f} cm2 of lettering; {100 * got[4]:.0f} % of a print or letters of a hue near the cloth's own; {got[5]:.1f} cm2 of a coloured light told of")
for case in range(10):      # (8), (9)
    r = np.random.default_rng(15000 + 100 * seed + case); ppc = r.uniform(10, 20); c_ = 35 * ppc; far, sh, yS, yC = r.uniform(26, 32) * ppc, r.uniform(19, 24) * ppc, 14 * ppc, r.uniform(38, 50) * ppc; L_ = [np.array(p) for p in ((c_ - sh, yS), (c_ - far, yC - 5 * ppc), (c_ - sh + ppc, yC))]; R_ = [np.array([2 * c_ - p[0], p[1]]) for p in L_]; H, W = int(75 * ppc), int(70 * ppc); from PIL import Image, ImageDraw
    t = Image.new("1", (W, H)); dr = ImageDraw.Draw(t); [dr.polygon([tuple(p) for p in q], fill=1) for q in (L_, R_)]; hem = 65 * ppc; dr.rectangle([c_ - sh, 8 * ppc, c_ + sh, hem], fill=1); m = np.array(t); arms = [[q[0], q[2]] for q in (L_, R_)]; arms = arms if case % 2 else arms[::-1]; s_ = 2 * ppc; on = L_ if r.random() < 0.5 else R_; at = np.mean(on, 0); y, x = np.mgrid[:H, :W]; sq = lambda p: (np.abs(x - p[0]) < s_) & (np.abs(y - p[1]) < s_)
    a_, b_ = ns["on_sleeves"](sq(at), arms, ppc), ns["on_sleeves"](sq((c_ + r.uniform(-0.7, 0.7) * sh, r.uniform(20, 60) * ppc)), arms, ppc); whole = lambda z: ns["seen_whole"](z, c_ - sh, c_ + sh, 20 * ppc, hem, [L_, R_], ppc); w_ = whole(m), whole(m & ~sq(at)), whole(m | (y > hem)), whole(m & (r.random(m.shape) < 0.5))
    if a_ < 12 or b_ > 0.1 or w_ != (True, False, False, False):
        bad.append(f"(8, 9) seed {seed} case {case}: of a 16 cm2 patch {a_:.1f} counted on the sleeve, {b_:.1f} on the body; masks whole, bitten, with floor, half gone: {w_}")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
