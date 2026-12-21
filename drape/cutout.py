"""A garment of its background's colour (white on white, grey on grey) cut out of its photo by a trained background remover, where
colour cannot (cloth_mask.cloth_mask: ok False). Three of ten new tees stopped there (2026-12-21).

    photo_mask(rgb)   the garment, or None: no model on this machine, or its answer is not one whole garment, clear of the frame

The model: BiRefNet general, swin tiny, epoch 232 (MIT), as ONNX from github.com/danielgatis/rembg (release v0.0.0), checked by its
hash, in models/birefnet; onnxruntime 1.32.0 in .pylib-onnx. It runs here, in a process of its own (its memory is given back), about
half a minute a photo; answers are kept by the photo's own hash. No photo leaves the machine.
"""
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/birefnet/birefnet_tiny_232.onnx"
SHA = "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333"
KEPT = ROOT / "models/birefnet/kept"
SIDE = 1024                        # px: the picture the model was trained on
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WHOLE = 0.97       # of what is cut out lies in one piece
UNSURE = 0.015     # of the photo: the model is torn there (0.1 to 0.9). 0.004 to 0.005 on nine shop photos, 0.007 with a person in it
SHARE = (0.12, 0.9)      # of the photo: a garment shown whole (flat_photos.garments)
CLEAR = 3          # px from the frame and no more: cut off by it


def run(photo, out):
    """the model's answer for the picture file `photo`, 0 to 255 of cloth, to the file `out`"""
    sys.path.insert(0, str(ROOT / ".pylib-onnx"))
    import onnxruntime
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        sys.exit(f"{MODEL} is not the file it should be")
    im = Image.open(photo).convert("RGB")
    x = (np.asarray(im.resize((SIDE, SIDE), Image.LANCZOS)) / 255 - MEAN) / STD
    net = onnxruntime.InferenceSession(data, providers=["CPUExecutionProvider"])
    y = net.run(None, {net.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[-1].squeeze()
    if y.min() < 0 or y.max() > 1:      # some exports leave the last step out
        y = 1 / (1 + np.exp(-y))
    Image.fromarray((y * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR).save(out)


def answer(a):
    """the model's answer for a photo, 0 to 1 of cloth, kept from the last time it was asked; None without the model"""
    if not MODEL.exists():
        return None
    KEPT.mkdir(exist_ok=True)
    out = KEPT / f"{hashlib.sha256(repr(a.shape).encode() + a.tobytes()).hexdigest()[:24]}.png"
    if not out.exists():
        with tempfile.TemporaryDirectory() as t:
            Image.fromarray(a).save(f"{t}/a.png")
            subprocess.run([sys.executable, os.path.abspath(__file__), f"{t}/a.png", f"{t}/b.png"], check=True, timeout=900)
            os.replace(f"{t}/b.png", out)
    return np.asarray(Image.open(out)) / 255


def garment(y):
    """the garment in an answer, or None where it is not one whole garment, clear of the frame and surely told"""
    m = y > 0.5
    lab, n = nd.label(m)
    if not n:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    one = nd.binary_fill_holes(lab == sizes.argmax() + 1)
    rows, cols = np.nonzero(one.any(1))[0], np.nonzero(one.any(0))[0]
    room = min(rows[0], cols[0], one.shape[0] - 1 - rows[-1], one.shape[1] - 1 - cols[-1])
    if sizes.max() < WHOLE * m.sum() or room <= CLEAR or not SHARE[0] < one.mean() < SHARE[1]:
        return None
    return one if ((y > 0.1) & (y < 0.9)).mean() <= UNSURE else None


def photo_mask(rgb):
    y = answer(np.ascontiguousarray(np.asarray(rgb)[..., :3].astype(np.uint8)))
    return None if y is None else garment(y)


if __name__ == "__main__":
    run(*sys.argv[1:3])
