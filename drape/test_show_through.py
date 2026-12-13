"""A label sewn to the inside of the cloth, on random made-up garments whose truth is known:
(1) cloth_pieces.over_black: one layer of cloth over black is as bright as a stack of 40000 thin sheets that each throw back and let through a little, added up one by one (1 %);
(2) cloth_pieces.show_through: from one picture tinted in two colours, the darker one's label told from the paler one's, what is left of the darker cloth's colour over the label is
what the stack of sheets gives (0.03); a photo of another garment or of another size among the others changes nothing, and without the paler picture nothing is told;
(3) a label on the outside is never said to show through: black, navy, brown, cream or grey while only the cloth changes colour, with letters in a picture tinted whole, paler than
its cloth; nor is a dark shape on a smooth ground the same picture as another;
(4) cloth_pieces.sewn_behind: away from the outline the cloth keeps that share of its colour, outside the label all of it, and the stitches stay: dark where the photo has them, not
between, and nine in ten of them are there though the row wanders up to 2 mm from the outline.
Run: PYTHONPATH=".pylib;drape" python drape/test_show_through.py [seed]     FAULT=opaque|tint|stranger|spill|bare|broken plants a fault"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cloth_pieces as cp
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []; strong = []
code = lambda q: np.where(q <= 0.0031308, 12.92 * q, 1.055 * np.maximum(q, 1e-9) ** (1 / 2.4) - 0.055) * 255


def stack(R, sx, n=40000):
    """n thin sheets on black, each throwing back s and taking in k of what falls on it"""
    R = np.asarray(R, float); s = sx / n; k = s * (1 - R) ** 2 / (2 * R); out = np.zeros(R.shape)
    for _ in range(n):
        out = s + (1 - s - k) ** 2 * out / (1 - s * out)
    return out


if FAULT == "opaque":
    cp.over_black = lambda R, sx: np.asarray(R, float) * np.tanh(sx)
for case in range(25):
    r = np.random.default_rng(1000 * seed + case); s = f"seed {seed} case {case}: "
    # (1)
    R1, s1 = r.uniform(0.01, 0.92, 6), np.exp(r.uniform(np.log(0.1), np.log(8))); e1 = np.abs(cp.over_black(R1, s1) / stack(R1, s1) - 1).max()
    if e1 > 0.01:
        bad.append(s + f"(1) {100 * e1:.1f} % off the stack of sheets at {s1:.2f}")
    # (2) the garment is photographed in the pale colour and tinted: every brightness goes along one curve
    H, W = 150, 190; px = int(r.integers(18, 28)); hh, ww = int(r.integers(60, 85)), int(r.integers(70, 110)); z = np.zeros((H, W), bool); z[25:25 + hh, 30:30 + ww] = True; pale = r.uniform(0.6, 0.88); sx = r.uniform(1.0, 6); dark = r.uniform(0.01, 0.35, 3) if case % 2 else r.uniform(0.35, 0.5) * r.uniform(0.85, 1.15, 3)      # every other one so pale that the label shows through it too
    if case % 5 == 1:      # thin cloth: the label takes a third to a half of the darker colour too, as on the tee
        sx = r.uniform(0.35, 0.6); dark = r.uniform(0.3, 0.45, 3)
    while stack(pale, sx) > 0.97 * pale:      # a label that does not show in the pale colour either is no patch in the photo
        sx *= 0.8
    weave = 1 + 0.05 * gaussian_filter(r.normal(0, 1, (H, W)), 0.7) / 0.4; t = cp.edt(z); yy, xx = np.mgrid[:H, :W]; dy, dx = np.minimum(yy - 24, 25 + hh - yy), np.minimum(xx - 29, 30 + ww - xx); on = (np.where(dy < dx, xx, yy) % 6 < 3) * 1.0; side = np.abs(dy - dx) > 0.5 * px; mid = np.isin(np.where(dy < dx, xx, yy) % 6, (1, 4)) & side      # stitches of 3 px, 3 px apart along each side; corners are not looked at
    bend = np.abs(t - (0.1 + 0.1 * np.sin(np.add(*np.mgrid[:H, :W]) * r.uniform(0.05, 0.12))) * px) < 1; dots = 1 - 0.45 * bend * on * z      # the row of stitches wanders
    over = lambda q: np.where(z, q, pale) * weave * dots; tinted = lambda p: code(np.clip(dark * (p[..., None] / pale) ** r.uniform(3, 6), 0, 1)); shot = lambda p: code(np.clip(np.repeat(p[..., None], 3, 2), 0, 1))
    p = over(float(stack(pale, sx))); a = tinted(p); ring = cp.edt(~z); colour = code(dark); left = stack(dark, sx) / dark
    strange = shot(np.where(z, 0.2, 0.95) * (1 + 0.05 * gaussian_filter(r.normal(0, 1, (H, W)), 0.7) / 0.4)); rest = [strange, shot(p)[:-7], a * 0.9]
    got = cp.show_through(a, z, rest + [shot(p)], colour, *([-1] if FAULT == "stranger" else [])); got = np.array([0.4, 0.4, 0.4]) if FAULT == "tint" else got
    strong = strong + [left.max()]
    if got is None or np.abs(got - left).max() > 0.03:
        bad.append(s + f"(2) left of the colour {got}, by the sheets {left.round(3)}")
    if FAULT != "stranger" and cp.show_through(a, z, rest, colour) is not None:
        bad.append(s + "(2) told from photos that do not show it")
    # (3)
    d3 = r.uniform(0.02, 0.35, 3); own = np.array([[0.02] * 3, [0.02, 0.03, 0.09], [0.16, 0.06, 0.03], [0.75, 0.7, 0.58], [0.35] * 3][case % 5]) * r.uniform(0.9, 1.1); grain = (weave * dots)[..., None]; worn = lambda c: code(np.clip(np.where(z[..., None], own, c) * grain, 0, 1))
    if cp.show_through(worn(d3), z, [worn(np.full(3, pale))], code(d3)) is not None:
        bad.append(s + f"(3) an outside label {own.round(2)} on {d3.round(2)} shows through")
    word = z & (t > 0.5 * px) & (xx // 5 % 3 == 0); p3 = np.where(word, 0.8 * pale, np.where(z, 0.03, pale)) * weave
    if cp.show_through(tinted(p3), z, [shot(p3)], colour) is not None:
        bad.append(s + "(3) a label with letters shows through")
    if cp.show_through(a, z, [shot(np.where(z, 0.95, pale) * weave * dots)], colour) is not None:
        bad.append(s + "(3) a pale label shows through")
    tan = np.array([0.6, 0.35, 0.18]) * r.uniform(0.7, 1.1); leather = lambda c, k: code(np.clip(np.where(z[..., None], tan * k, c) * grain, 0, 1))      # a label of another hue, darkened along with its cloth; and one that stays the brighter of the two
    if cp.show_through(leather(dark, 0.3 * dark.mean()), z, [leather(np.full(3, pale), 1)], colour) is not None:
        bad.append(s + "(3) a label of another hue than its cloth shows through")
    half = lambda c, v: code(np.clip(np.where(z[..., None], v, c) * grain, 0, 1)); d4 = np.full(3, r.uniform(0.02, 0.06))
    if cp.show_through(half(d4, 0.12), z, [half(np.full(3, pale), 0.5 * pale)], code(d4)) is not None:
        bad.append(s + "(3) a label brighter than its cloth shows through")
    if any(cp.show_through(a, z, [q3], colour) is not None for q3 in (np.where(z[..., None], shot(p), strange), np.where(z[..., None], strange, shot(p)))):
        bad.append(s + "(3) the same label on another garment, or another label on the same, is taken for the same picture")
    flat3 = cp.show_through(a, z, [shot(np.where(gaussian_filter(z * 1.0, 1) > 0.5, r.uniform(0.03, 0.5), 0.95) * np.ones((H, W)))], colour)
    if flat3 is not None:
        bad.append(s + "(3) a smooth dark shape is taken for the same picture")
    # (4)
    by, line = cp.sewn_behind(a, z, left, px); by = np.where(z[..., None], by, 0.9) if FAULT == "spill" else np.ones(by.shape) if FAULT == "bare" else by; deep = t > 0.35 * px; k = code(left * 0.2) / code(0.2); at = (np.abs(t - 0.1 * px) < 0.6) & mid; dot, gap = (by[at & (on == v)].mean() for v in (1, 0)); held = (by[at & (on == 1)].mean(1) / k.mean() < 0.9).mean(); held = held * (FAULT != "broken")
    if np.abs(by[deep] / k - 1).max() > 0.02 or np.abs(by[~z] - 1).max() > 1e-9 or dot > gap - 0.08 or held < 0.9 or line[~z].any() or line[deep].max() > 0.01:
        bad.append(s + f"(4) inside {np.abs(by[deep] / k - 1).max():.3f} off, outside {np.abs(by[~z] - 1).max():.3f}, stitches {dot:.2f} against {gap:.2f} between them, {100 * held:.0f} % of them there")
if sum(x < 0.9 for x in strong) < 4:
    bad.append(f"only {sum(x < 0.9 for x in strong)} of the garments let the label show much: the test looks at nothing")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)