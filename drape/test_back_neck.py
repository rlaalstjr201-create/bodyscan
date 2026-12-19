"""back_neck.py on drawn backs of tees: a body, sloping shoulders, a neck dip of known depth and width, the garment a little
off the middle, the photo tilted by up to a degree, the back photo at its own scale.
  (1) property: the depth read is the drawn one within 0.15 cm (one pixel at 10 px a cm is 0.1)
  (2) property: read() gives the same depth whatever the back photo's scale against the front's (0.94 to 1.06)
Planted faults that must fail: FAULT=fixed (a 12 cm search window, whatever the neck's width), FAULT=one (the shoulder taken on one side only), FAULT=scale (the front's scale used
for the back photo). Run: python drape/test_back_neck.py <seed>"""
import os, sys, tempfile
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import back_neck as b

FAULT = os.environ.get("FAULT", "")
if FAULT == "one":
    def one_side(m, middle, ppc, half_cm):
        h = int(round(half_cm * ppc))
        xs = np.arange(int(middle) - h, int(middle) + h + 1)
        top = np.array(b.top_edge(m, xs[0], xs[-1]), float)
        left = int(np.argmin(top[:len(xs) // 2]))
        return (top[left:].max() - top[left]) / ppc, top[left], top[left:].max()
    b.back_depth = one_side
if FAULT == "fixed":
    _depth = b.back_depth
    b.back_depth = lambda m, middle, ppc, half_cm: _depth(m, middle, ppc, 12.0)
if FAULT == "scale":
    b.back_scale = lambda fm, bm: 1.0


def drawn(r, ppc, depth, scale=1.0, nw_cm=None):
    """(cloth mask of a tee's back, its middle x, the neck's width in cm): depth cm dip below the neck's corners; necks 8 to 32 cm wide (photo_sizes.py)"""
    p = ppc * scale
    H, W = int(90 * p), int(110 * p)
    cx, top = W / 2 + r.uniform(-5, 5) * p, 8 * p
    nw = (nw_cm if nw_cm else r.uniform(4, 16)) * p
    sh, slope, tilt = max(r.uniform(18, 26) * p, nw + 4 * p), r.uniform(0.15, 0.35), np.radians(r.uniform(-1, 1))
    y, x = np.mgrid[:H, :W].astype(float)
    x, y = x - cx, y - top
    x, y = x * np.cos(tilt) + y * np.sin(tilt), y * np.cos(tilt) - x * np.sin(tilt)
    edge = np.where(np.abs(x) < nw, depth * p * np.sqrt(np.clip(1 - (x / nw) ** 2, 0, 1)), (np.abs(x) - nw) * slope)
    m = (y >= edge) & (np.abs(x) < sh) & (y < 70 * p)
    m |= (y >= edge) & (np.abs(x) >= sh) & (np.abs(x) < sh + 14 * p) & (y < 18 * p + (np.abs(x) - sh) * 0.3)      # sleeves
    return m, cx, 2 * nw / p


def main(seed):
    r = np.random.default_rng(seed)
    for case in range(25):
        ppc, depth = r.uniform(9, 22), r.uniform(1.0, 4.5)
        m, cx, w = drawn(r, ppc, depth)
        got = b.back_depth(m, cx, ppc, w / 2 + 4)[0]
        assert abs(got - depth) < 0.15, f"(1) case {case}: drawn {depth:.2f} cm, read {got:.2f}"
    with tempfile.TemporaryDirectory() as t:
        for case in range(6):
            ppc, depth, k = r.uniform(9, 14), r.uniform(1.5, 4.0), r.uniform(0.94, 1.06)
            s = r.integers(1 << 30)
            fm, _, w = drawn(np.random.default_rng(s), ppc, depth)
            bm, _, _ = drawn(np.random.default_rng(s), ppc, depth, k, w / 2)
            for name, mk in (("f", fm), ("b", bm)):
                Image.fromarray(np.where(mk[..., None], [120, 20, 40], [236, 237, 239]).astype(np.uint8)).save(f"{t}/{name}.png")
            got = b.read(f"{t}/f.png", f"{t}/b.png", ppc, w)
            assert abs(got - depth) < 0.15, f"(2) case {case}: back photo at {k:.3f} of the front, drawn {depth:.2f} cm, read {got:.2f}"
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
