"""How strong the cloth's light and shade are by the width of the fold, a picture of ours against a worn photo of the green tee (m6120599):
  python drape/exp/light_bands.py <folder of worn_2.jpg, worn_4.jpg> <picture> front|back ...      share of the photo's, at widths of 0.4-0.8, 0.8-1.6, 1.6-3.2 and 3.2-6 cm
The photo and ours are brought to 5.2 points a cm, on the same places of the tee: the middle third of its width, 0.45 to 0.75 and 0.70 to 0.95 of its length."""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

PPC, LONG = 5.2, 68.0
WIDTHS = ((0.4, 0.8), (0.8, 1.6), (1.6, 3.2), (3.2, 6.0))


def tee(path):
    """(picture, column of the tee's middle, its hem's row)"""
    im = Image.open(path)
    a = np.asarray(im.convert("HSV")).astype(int)
    hue = a[..., 0] * 360 / 255
    m = (hue > 125) & (hue < 200) & (a[..., 1] > 50) & (a[..., 2] > 50)
    mid = int(np.median(np.nonzero(m)[1]))
    return im.convert("RGB"), mid, np.nonzero(m[:, mid - 4:mid + 5].mean(1) > 0.5)[0].max()


def bands(path, long):
    im, mid, hem = tee(path)
    out = []
    for low, high in ((0.45, 0.75), (0.70, 0.95)):
        box = [int(mid - 0.11 * long), int(hem - (1 - low) * long), int(mid + 0.15 * long), int(hem - (1 - high) * long)]
        p = im.crop(box)
        k = PPC * LONG / long
        p = p.resize((round(p.width * k), round(p.height * k)), Image.LANCZOS)
        a = np.asarray(p).astype(float) @ [0.2126, 0.7152, 0.0722]
        a = a / gaussian_filter(a, PPC * 2.5)
        f = np.fft.rfft2((a - a.mean()) * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])))
        per_cm = np.hypot(np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None]) * PPC
        out.append([np.sqrt((abs(f) ** 2)[(per_cm > 1 / b) & (per_cm <= 1 / s)].sum()) / a.size for s, b in WIDTHS])
    return np.array(out)


def main(args):
    photos = {"front": ("worn_2.jpg", 363), "back": ("worn_4.jpg", 399)}
    here, args = args[0], args[1:]
    for path, side in zip(args[::2], args[1::2]):
        name, long = photos[side]
        r = bands(path, 752) / bands(f"{here}/{name}", long)
        print(path[-34:], side, "middle", np.round(r[0], 2), "low", np.round(r[1], 2))


if __name__ == "__main__":
    main(sys.argv[1:])
