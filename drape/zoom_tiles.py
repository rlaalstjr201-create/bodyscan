"""Zoomed tiles with a pixel ruler, for reading a point by eye (the session's Claude reads them).
    tile(img, (x, y), half_px, zoom, out_png, label)   grid every 10 px with labels, a red ring at the guess
"""
from PIL import Image, ImageDraw, ImageEnhance


def tile(img, guess, half, zoom, out, label="", brighten=1.0):
    im = Image.open(img).convert("RGB") if isinstance(img, str) or hasattr(img, "__fspath__") else img
    if brighten != 1.0:
        im = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(brighten)).enhance(1.5)
    x0, y0 = int(guess[0]) - half, int(guess[1]) - half; S = 2 * half
    t = im.crop((x0, y0, x0 + S, y0 + S)).resize((S * zoom, S * zoom), Image.LANCZOS); d = ImageDraw.Draw(t)
    step = 10 if half <= 60 else 20
    for k in range((-x0) % step, S, step):
        d.line(((k * zoom, 0), (k * zoom, S * zoom)), fill=(0, 160, 255)); d.text((k * zoom + 2, 2), str(x0 + k), fill=(255, 220, 0))
    for k in range((-y0) % step, S, step):
        d.line(((0, k * zoom), (S * zoom, k * zoom)), fill=(0, 160, 255)); d.text((2, k * zoom + 2), str(y0 + k), fill=(255, 220, 0))
    cx, cy = (guess[0] - x0) * zoom, (guess[1] - y0) * zoom; d.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=(255, 0, 0), width=2)
    if label:
        d.rectangle((0, S * zoom - 18, S * zoom, S * zoom), fill=(255, 255, 255)); d.text((4, S * zoom - 16), label, fill=(0, 0, 0))
    t.save(out)
    return out
