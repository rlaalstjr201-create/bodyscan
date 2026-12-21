"""rib_detect.rib_top on made-up ridge maps, 200 a seed:

  (1) ridges, then plain cloth above them: the height of the change, within 6 px
  (2) ridges up to the end of the cloth, no plain cloth above them (a search that runs off a slanted sleeve: two tees stopped the
      build there, 2026-12-21): no reading, and never a number that is none

    python drape/test_rib_detect.py [seed]      FAULT=off plants the old reading
"""
import os
import sys

import numpy as np

import rib_detect


def one(r):
    H, W = 500, 120
    bottom, tall = int(r.integers(420, 490)), int(r.integers(60, 100))
    ridges, plain = r.uniform(0.75, 0.95), r.uniform(0.2, 0.4)
    coh = np.full((H, W), plain) + r.normal(0, 0.03, (H, W))
    coh[bottom - tall:bottom + 1] += ridges - plain
    top = bottom - tall
    off = r.random() < 0.5
    if off:      # plain cloth is seen far above only, past a gap where there is none
        coh[top - int(r.integers(15, 60)):top] = np.nan
    y = rib_detect.rib_top(coh, W / 2, bottom, r.uniform(10, 40), r.uniform(300, 400))[0]
    if off:
        assert y is None, f"(2) read {y} where the cloth ends at {top}"
    else:
        assert y is not None and abs(y - top) < 6, f"(1) read {y}, the ridges end at {top}"


def main(seed):
    if os.environ.get("FAULT") == "off":
        old = rib_detect.rib_top

        def rib_top(*q):
            y, plain, rib = old(*q)
            return (float("nan") if y is None else y), plain, rib
        rib_detect.rib_top = rib_top
    for case in range(200):
        one(np.random.default_rng([seed, case]))
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
