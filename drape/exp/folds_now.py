"""foldmap.py's fold strength for the six pictures as they are framed since 2026-12-23 (by the figure's height), against the green tee's
worn photo: python drape/exp/folds_now.py <folder with view_1.png and view_3.png> ...      m6120599 on the 182 cm body only"""
import sys

from PIL import Image

import foldmap as f

S = 456 / 857      # the back from collar to hem in the photo and in our picture: one ruler for both (it was 0.586, too large; code review, 2026-12-23)
at = lambda *b: tuple(int(round(S * v)) for v in b)
WHERE = {"front": (1, at(306, 302, 590, 1003)), "back": (3, at(297, 261, 616, 984))}      # the same cloth as PHOTO's boxes
PRINT = [at(*b) for b in ((318, 390, 402, 460), (565, 505, 660, 565), (405, 575, 430, 605), (265, 645, 390, 875), (540, 922, 565, 950))]

if __name__ == "__main__":
    real = f.table("photo", f.PHOTO, lambda i: Image.open(f.b + f"{i}.png"), f.PRINT["photo"])
    for d in sys.argv[1:]:
        f.table(d[-8:], WHERE, lambda i: Image.open(f"{d}/view_{i}.png").convert("RGB").resize(at(900, 1100), Image.LANCZOS), PRINT, real)
