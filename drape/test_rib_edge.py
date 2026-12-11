"""Properties of the texture/outline helpers used by product_build's hybrid points, on generated inputs:
  (1) rib_detect.rib_top: a coherence image with plain fabric (low) over a rib band (high) up to a garment edge (nan
      below): the found top is within 1.5 px of the true one, for random levels, noise, band heights and widths;
      a band with too little contrast gives None, never a made-up height
  (2) cloth_mask.follow_edge_up: a sleeve edge (a straight line of random slope) followed up from its bottom corner
      lands within 0.15 cm of the line at the target height (pixel edges: 1-2 px at 15 px/cm), also where the gap to the body closes (the line is carried
      on, at most as far as it was followed: further it says None), and never slides onto the body's edge (cloth on the other side) next to it
Run: PYTHONPATH=".pylib;drape" python drape/test_rib_edge.py
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rib_detect, cloth_mask

rng = np.random.default_rng(int(os.environ.get("SEED", 0)))
bad = []

# (1)
for it in range(300):
    H, W = 400, 200; edge = int(rng.integers(300, 390)); top = edge - int(rng.integers(30, 150))
    plain, rib = rng.uniform(0.05, 0.4), rng.uniform(0.65, 0.95); noise = rng.uniform(0, 0.05)
    coh = np.full((H, W), plain) + rng.normal(0, noise, (H, W))
    coh[top:edge] = rib + rng.normal(0, noise, (edge - top, W))
    coh[edge:] = np.nan
    y, _, _ = rib_detect.rib_top(coh, W / 2, edge + 3, 30, edge + 3 - 20)
    if y is None or abs(y - top) > 1.5:
        bad.append(f"(1) it {it}: top {top}, found {y}"); break
    flat = np.full((H, W), plain) + rng.normal(0, 0.02, (H, W)); flat[top:edge] += 0.1; flat[edge:] = np.nan
    y2, _, _ = rib_detect.rib_top(flat, W / 2, edge + 3, 30, edge + 3 - 20)
    if y2 is not None:
        bad.append(f"(1) it {it}: contrast 0.1 gave a rib top {y2}"); break

# (2)
for it in range(300):
    H, W = 300, 300; ppc = 15.0
    x0, y0 = float(rng.uniform(100, 150)), 280                 # the sleeve's inner bottom corner (sleeve to its left)
    k = float(rng.uniform(-0.25, 0.25))                         # dx per row going up
    yy, xx = np.mgrid[0:H, 0:W]
    sleeve_edge = x0 + k * (y0 - yy)                            # x of the sleeve's edge at each row
    gap_top = int(rng.integers(150, 250))                       # above this the sleeve touches the body
    body_x = sleeve_edge + np.where(yy > gap_top, 2 + (yy - gap_top) * 0.4, 0)   # the body's edge right of the gap
    cloth = (xx < sleeve_edge) | (xx >= body_x)
    cloth[y0 + 1:] = False                                      # below the corner: background
    y_to = int(rng.integers(100, gap_top))
    x, _ = cloth_mask.follow_edge_up(cloth, (x0, y0), y_to, ppc, -1)
    want = x0 + k * (y0 - y_to)
    followed = y0 - gap_top                                     # rows of open edge before the gap closes
    if x is None and gap_top - y_to >= followed - 2:           # refused a carry about as long as the followed edge: right
        continue
    if x is None or abs(x - want) > 0.15 * ppc:
        bad.append(f"(2) it {it}: want x {want:.1f} at y {y_to}, got {x} (slope {k:.2f}, gap closes at {gap_top})"); break
    xb, _ = cloth_mask.follow_edge_up(cloth, (x0, y0), y_to, ppc, +1)     # wrong side: must not report the sleeve
    if xb is not None and abs(xb - want) < 1.0:
        bad.append(f"(2) it {it}: the body-side search returned the sleeve's edge {xb}"); break

print("\n".join(bad) or "PASS")
sys.exit(1 if bad else 0)
