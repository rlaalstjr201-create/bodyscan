"""Mark where a patch or label sits on the draped garment, in a render, so the image AI puts it there.

The place is measured on the product's flat-lay photo (from the panel's top = the shoulder-neck point, and across from
the centre front), found on that pattern panel, carried onto the draped cloth through the triangle it falls in, and
drawn as a mid-grey box with a thin dark edge on the white render of that view (render_cycles camera, bake_views).
Usage: python drape/label_guide.py <draped.npz> <pattern.json> <panel> <x cm from centre> <y cm below top> <w cm> <h cm>
          <render.png> <out.png> [az deg] [x0,y0,x1,y1 crop]
Prints the box's corners in the output image."""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
from bake_views import camera


def main():
    draped, patf, panel = sys.argv[1:4]
    xc, yd, w, h = (float(v) for v in sys.argv[4:8]); src, out = sys.argv[8:10]
    az = np.radians(float(sys.argv[10])) if len(sys.argv) > 10 else 0.0
    crop = [int(v) for v in sys.argv[11].split(",")] if len(sys.argv) > 11 else None
    D = np.load(draped); V, F, UV = D["V"], D["F"], D["UV"]
    pid = np.load(draped.replace("draped.npz", "box_mesh.npz"))["pid"]
    names = list(json.load(open(patf))["panels"]); k = names.index(panel); m = pid == k
    Pv = np.array(json.load(open(patf))["panels"][panel]["vertices"]) / 100      # pattern (m), panel's own frame
    # UV is the pattern itself, in metres, in the panel's own frame (the neck rib grows past the panel's top)
    sgn = 1.0 if Pv[:, 0].max() > -Pv[:, 0].min() else -1.0                     # centre front at x = 0, panel to + or -
    top = Pv[:, 1].max()
    pts = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        p = np.array([sgn * (xc + dx), top * 100 - (yd + dy)]) / 100
        q = p
        Fk = F[(pid[F] == k).all(1)]
        a, b, c = UV[Fk[:, 0]], UV[Fk[:, 1]], UV[Fk[:, 2]]
        v0, v1, v2 = b - a, c - a, q - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1); d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01; s_ = (d11 * d20 - d01 * d21) / den; t_ = (d00 * d21 - d01 * d20) / den
        inside = (s_ >= -1e-6) & (t_ >= -1e-6) & (s_ + t_ <= 1 + 1e-6)
        assert inside.any(), f"corner {p * 100} cm is not on panel {panel}"
        j = np.nonzero(inside)[0][0]
        pts.append(V[Fk[j, 0]] * (1 - s_[j] - t_[j]) + V[Fk[j, 1]] * s_[j] + V[Fk[j, 2]] * t_[j])
    proj, _ = camera(az); xy = proj(np.array(pts))[:, :2]
    if crop:
        xy -= crop[:2]
    img = Image.open(src).convert("RGB"); d = ImageDraw.Draw(img)
    d.polygon([tuple(p) for p in xy], fill=(128, 128, 128), outline=(40, 40, 40))
    img.save(out)
    print("label box corners (px):", np.round(xy).astype(int).tolist())


if __name__ == "__main__":
    main()
