"""The garment cut out of a studio photo (flat_texture.garment_box), on made-up photos: a coloured tee on uneven grey with
its own soft shadow and a black to charcoal collar and hem. The box must reach that hem and must not take the shadow along. The same for light cloth (beige, pink, yellow, sky blue) with a rib of its own colour, and for cloth without a colour, grey 90 to 130, on the shadow a real studio photo has (0.73 of the floor's light), and black to charcoal on a darker one (0.5 to 0.65).
Run: PYTHONPATH=".pylib;drape" python drape/test_garment_box.py [seed]     FAULT=nogrey|onlylarger|halfway|trim|shadow|darkonly plants a fault"""
import sys, os, ast
import numpy as np
import cutout
cutout.answer = lambda a: None      # what the colour rules do alone, as where the model is not sure (test_cutout.py has the model's part)
from scipy.ndimage import gaussian_filter
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flat_texture.py"), encoding="utf-8").read(); fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "garment_box"); code = ast.get_source_segment(src, fn) + "\n" + ast.get_source_segment(src, next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "grey_garment"))      # the file is a script: only the function is taken
for a, b in {"nogrey": [("if grey is not None:", "if False:")], "onlylarger": [("if grey is not None:", "if grey is not None and max(m.sum(), light.sum()) < 0.9 * grey.sum():")], "halfway": [("watershed(G, mark) == 1", "m")], "trim": [(" | (lum < 0.45 * np.median(lum[~m]))", "")], "shadow": [("if s0 > 0.3:", "if False:")], "darkonly": [("m.sum() < 0.6 * light.sum()", "False")]}.get(FAULT, []):
    assert a in code; code = code.replace(a, b)
ns = {"np": np}; exec(code, ns)
for case in range(24):
    r = np.random.default_rng(1000 * seed + case); H, W = 800, 700; x0, x1, y0, y1 = r.integers(90, 130), r.integers(560, 610), r.integers(60, 100), r.integers(680, 720); hem = r.integers(8, 40)
    a = np.full((H, W, 3), r.uniform(195, 225) if case < 10 else r.uniform(228, 240)) + np.linspace(-12, 12, W)[None, :, None]; m = np.zeros((H, W), bool); m[y0:y1, x0:x1] = True
    sh = np.zeros((H, W)); sh[y0 + 20:y1 + 25, x0 - 25:x1 + 25] = 1; a *= 1 - (r.uniform(0.42, 0.48) if case < 10 else r.uniform(0.15, 0.27) if case < 16 else r.uniform(0.35, 0.5)) * gaussian_filter(sh, 6)[..., None]; col = np.array(([[150, 25, 40], [20, 60, 150], [20, 110, 60]] * 2 + [[190, 165, 130], [220, 160, 170], [225, 205, 90], [120, 165, 210]] + [[g_, g_, g_ * 1.02] for g_ in (100, 110, 116, 122, 128, 134, 35, 45, 55, 62, 70, 78, 86, 94)])[case], float) * (r.uniform(0.85, 1.15) if case < 6 else r.uniform(0.95, 1.03)); a[m] = col * (r.uniform(0.85, 1.15, (m.sum(), 1)) if case < 6 else r.uniform(0.95, 1.05, (m.sum(), 1))); a[m & (case > 9) & (np.abs(np.arange(W)[None] - r.uniform(250, 450)) < 70)] *= 1.2; blk = np.zeros_like(m); blk[y1 - hem:y1, x0:x1] = True; blk[y0:y0 + 20, 250:450] = True; a[blk] = (r.uniform(12, 70) if case < 6 else col * 0.85) + r.normal(0, 2, (blk.sum(), 3))
    box, mask = ns["garment_box"](np.clip(a, 0, 255)); off = np.abs(box - [x0, y0, x1 - 1, y1 - 1]); out = (mask & ~m).sum()
    if off.max() > 4 or out or mask[m].mean() < 0.95:
        bad.append(f"seed {seed} case {case}: box {box.astype(int)} should be {[x0, y0, x1 - 1, y1 - 1]}, {out} points off the garment, {100 * mask[m].mean():.0f} % of it taken")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
