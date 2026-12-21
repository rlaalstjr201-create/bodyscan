"""The background remover's place in the pipeline, with a made-up answer in the model's place (it is not run):

  (1) a garment of a colour of its own is read by its colour: the model is not asked
  (2) a white tee on a light ground, whatever its folds and shadow: cloth_mask gives the garment the model cut out, ok, no shadow
      in it; garment_mask the same; flat_candidates finds the photo
  (3) an answer that is not one whole garment clear of the frame and surely told is refused: ok stays False, no candidate
  (4) no model on the machine: as before, ok False

    python drape/test_cutout.py [seed]      FAULT=always|trust|unused plants a fault it must catch
"""
import os
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

import cloth_mask as cm
import cutout
import flat_photos as fp

FAULT = os.environ.get("FAULT", "")
TEE = [(0.3, 0), (0.7, 0), (1, 0.4), (0.88, 0.5), (0.78, 0.35), (0.78, 1), (0.22, 1), (0.22, 0.35), (0.12, 0.5), (0, 0.4)]
asked = []


def faults():
    if FAULT == "always":      # the model for every photo
        cm.by_colour = fp.by_colour = lambda rgb, *q: (np.zeros(rgb.shape[:2], bool),) * 2 + (False,)
    if FAULT == "trust":      # any answer taken
        cutout.garment = lambda y: y > 0.5
    if FAULT == "unused":
        fp.alike = lambda im: []


def tee(r, W, H):
    x, y, w, h = W * r.uniform(0.08, 0.2), H * r.uniform(0.08, 0.2), W * 0.7, H * 0.7
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([(x + a * w, y + b * h) for a, b in TEE], fill=1)
    return np.asarray(im).astype(bool)


def photo(r, m, colour, ground):
    """the tee with soft folds and its shadow to the lower right"""
    far = gaussian_filter(np.roll(m, (12, 10), (0, 1)).astype(float), 8)
    a = np.ones((*m.shape, 3)) * ground * (1 - 0.25 * far)[..., None]
    folds = gaussian_filter(r.normal(size=m.shape), 25)
    lit = 1 + 0.03 * folds / np.abs(folds).max()
    a[m] = (np.array(colour) * lit[..., None])[m]
    return np.clip(a, 0, 255).astype(np.uint8)


def model(y):
    def answer(a):
        asked.append(a.shape)
        return y
    cutout.answer = answer


def candidates(a):
    d = pathlib.Path(tempfile.mkdtemp())
    Image.fromarray(a).save(d / "p.png")
    return fp.flat_candidates([d / "p.png"], d)


def one(r):
    W, H = int(r.integers(420, 700)), int(r.integers(500, 800))
    m = tee(r, W, H)
    ground = np.full(3, int(r.integers(228, 242)))
    sure = gaussian_filter(m.astype(float), 0.7)
    model(sure)
    asked.clear()
    coloured = photo(r, m, r.permutation([190, 90, 40]), ground)
    assert cm.cloth_mask(coloured)[2] and fp.garment_mask(coloured).any() and not asked, "(1) the model was asked for a coloured tee"
    a = photo(r, m, ground + r.integers(-3, 9), ground)
    cloth, shadow, ok = cm.cloth_mask(a)
    assert ok and (cloth ^ m).sum() < 0.01 * m.sum() and not (shadow & cloth).any(), "(2) the white tee was not cut out"
    assert (fp.garment_mask(a) ^ m).sum() < 0.01 * m.sum(), "(2) garment_mask reads something else"
    assert len(candidates(a)) == 1, "(2) the photo of the white tee was not found"
    half, blur, two = sure.copy(), gaussian_filter(sure, 40), sure.copy()
    half[-6:, W // 3:W // 2] = 1
    half[int(H * 0.6):, W // 3:W // 2] = 1
    two[: H // 12, : W // 3] = 1
    for what, y in (("cut off by the frame", half), ("a blur", blur), ("in two pieces", two), ("nothing", 0 * sure), ("everything", 0 * sure + 1)):
        model(y)
        assert not cm.cloth_mask(a)[2] and not candidates(a), f"(3) {what} was taken for a garment"
    model(None)
    assert not cm.cloth_mask(a)[2] and not candidates(a), "(4) without the model the white tee was read"


def main(seed):
    faults()
    for case in range(8):
        one(np.random.default_rng([seed, case]))
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
