"""DeepFashion2 clothing landmarks (OpenMMLab res50 256x192 checkpoints, models/deepfashion2/) run in plain torch,
no mmpose: torchvision ResNet-50 + three deconv layers + a 1x1 conv to 294 heatmaps (all 13 categories; each
checkpoint was trained on one category, so only that category's channels mean anything).
Input: the garment's box (from the shadow-free cloth mask), padded x1.25 to 192:256, ImageNet-normalised. Output:
the heatmap maximum with mmpose's 'default' quarter-pixel shift, flip test averaged, in photo pixels.

    pts = predict(img_path_or_rgb, "long_sleeved_shirt")   -> (K, 3): x, y, score
Licence: DeepFashion2 is for non-commercial research. A coarse first guess only: the build refines points on the
outline (cloth_mask) and checks the rest.
"""
import os, numpy as np, torch, torchvision
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CKPT = {"short_sleeved_shirt": "res50_deepfashion2_short_sleeved_shirt_256x192-21e1c5da_20221208.pth",
        "long_sleeved_shirt": "res50_deepfashion2_long_sleeved_shirt_256x192-8679e7e3_20221208.pth",
        "trousers": "res50_deepfashion2_trousers_256x192-3e632257_20221208.pth"}
# DeepFashion2's channel order: categories 1..13 with these keypoint counts (sum 294)
COUNTS = [("short_sleeved_shirt", 25), ("long_sleeved_shirt", 33), ("short_sleeved_outwear", 31),
          ("long_sleeved_outwear", 39), ("vest", 15), ("sling", 15), ("shorts", 10), ("trousers", 14), ("skirt", 8),
          ("short_sleeved_dress", 29), ("long_sleeved_dress", 37), ("vest_dress", 19), ("sling_dress", 19)]
START = {}; _s = 0
for _n, _k in COUNTS:
    START[_n] = (_s, _k); _s += _k


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet50(weights=None)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        L = []
        for i in range(3):
            L += [nn.ConvTranspose2d(2048 if i == 0 else 256, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)]
        self.deconv = nn.Sequential(*L); self.final = nn.Conv2d(256, 294, 1)

    def forward(self, x):
        return self.final(self.deconv(self.backbone(x)))


_NETS = {}


def net(cat):
    if cat not in _NETS:
        from df2_load import load_ckpt
        sd = load_ckpt(os.path.join(ROOT, "models", "deepfashion2", CKPT[cat]))["state_dict"]
        m = Net(); names = ["conv1", "bn1", None, None, "layer1", "layer2", "layer3", "layer4"]
        new = {}
        for k, v in sd.items():
            if k.startswith("backbone."):
                head, rest = k[9:].split(".", 1)
                new[f"backbone.{names.index(head)}.{rest}"] = v
            elif k.startswith("keypoint_head.deconv_layers."):
                new["deconv." + k[len("keypoint_head.deconv_layers."):]] = v
            elif k.startswith("keypoint_head.final_layer."):
                new["final." + k[len("keypoint_head.final_layer."):]] = v
        missing, unexpected = m.load_state_dict(new, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint does not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")
        _NETS[cat] = m.eval()
    return _NETS[cat]


def _crop(rgb, box, W=192, H=256, pad=1.25):
    x0, y0, x1, y1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; w, h = (x1 - x0) * pad, (y1 - y0) * pad
    if w / h > W / H:
        h = w * H / W
    else:
        w = h * W / H
    s = w / W                                                   # photo px per input px
    import cv2
    A = np.array([[1 / s, 0, W / 2 - cx / s], [0, 1 / s, H / 2 - cy / s]], np.float32)
    im = cv2.warpAffine(np.ascontiguousarray(rgb), A, (W, H), flags=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR,
                        borderValue=tuple(int(v) for v in np.median(rgb.reshape(-1, 3), 0)))
    return im, (cx, cy, s)


def _decode(hm):
    """(K, h, w) -> (K, 3) x, y in heatmap px with mmpose's quarter-pixel shift towards the higher neighbour, score"""
    K, h, w = hm.shape; out = np.zeros((K, 3))
    for k in range(K):
        i = int(np.argmax(hm[k])); y, x = divmod(i, w); px, py = float(x), float(y)
        if 0 < x < w - 1:
            px += 0.25 * np.sign(hm[k, y, x + 1] - hm[k, y, x - 1])
        if 0 < y < h - 1:
            py += 0.25 * np.sign(hm[k, y + 1, x] - hm[k, y - 1, x])
        out[k] = px, py, hm[k, y, x]
    return out


def predict(img, cat, box=None, flip=True):
    from PIL import Image
    rgb = np.asarray(Image.open(img).convert("RGB")) if isinstance(img, (str, os.PathLike)) else np.asarray(img)
    if box is None:
        import cloth_mask
        cl, _, _ = cloth_mask.cloth_mask(rgb); ys, xs = np.nonzero(cl); box = (xs.min(), ys.min(), xs.max(), ys.max())
    im, (cx, cy, s) = _crop(rgb, box)
    x = (im.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None]
    a, k = START[cat]
    with torch.no_grad():
        hm = net(cat)(x)[0, a:a + k].numpy()
        if flip:
            hf = net(cat)(torch.flip(x, [3]))[0, a:a + k].numpy()[:, :, ::-1]
            hf = np.roll(hf, 1, axis=2)                        # shift_heatmap=True (mmpose)
            hm = (hm + hf[flip_index(cat)]) / 2
    p = _decode(hm)
    st = 256 / hm.shape[1]                                      # input px per heatmap px (4)
    X = (p[:, 0] * st - 192 / 2) * s + cx; Y = (p[:, 1] * st - 256 / 2) * s + cy
    return np.c_[X, Y, p[:, 2]]


_FLIP = {}


def flip_index(cat):
    """left-right swap of the category's keypoints, from the checkpoint config's 'swap' names"""
    import re
    from df2_load import load_ckpt
    if cat not in _FLIP:
        cfg = load_ckpt(os.path.join(ROOT, "models", "deepfashion2", CKPT[cat]))["meta"]["config"]
        names = re.findall(r"name='(\w+)',\s*id=(\d+)", cfg); sw = dict(re.findall(r"name='(\w+)'[^}]*?swap='(\w*)'", cfg))
        idx = {n: int(i) for n, i in names}; a, k = START[cat]
        f = []
        for j in range(a, a + k):
            n = [nm for nm, i in idx.items() if i == j][0]; t = sw.get(n) or n
            f.append(idx[t] - a)
        assert sorted(f) == list(range(k)), f"{cat}: swap list is not a permutation"
        _FLIP[cat] = f
    return _FLIP[cat]
