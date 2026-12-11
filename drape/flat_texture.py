"""The look of a top straight from the product's flat-lay photos: every pattern piece takes its colours from where it
lies in the photo (front torso and front sleeves from the front photo, back ones from the back photo). Ribbing, hems,
cuffs and the label come out as photographed; the 3D viewer's light does the shading. No AI picture, no painting.
Usage: python drape/flat_texture.py <draped.npz> <pattern.json> <products dir with flat_points.json> <out prefix>
Writes <prefix>.png (front photo | back photo) and <prefix>_uv.npz (uv per draped vertex, for export_viewer tex=)."""
import sys, json
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

draped, patf, pdir, out = sys.argv[1:5]
P = json.load(open(f"{pdir}/flat_points.json", encoding="utf-8"))
pat = json.load(open(patf, encoding="utf-8")); pat = pat.get("pattern", pat); names = list(pat["panels"])
D = np.load(draped); UV = D["UV"] * 100                                  # pattern cm, each panel's own frame
_G = np.load(draped.replace("draped.npz", "box_mesh.npz")); pid = _G["pid"]
if "names" in _G.files:        # the box mesh's own panel order: the pattern file's changes between builds (2026-12-12)
    names = [str(x) for x in _G["names"]]


def garment_box(a):
    """the garment: the largest dark connected region (the studio grey is uneven and a page may carry thumbnails),
    shrunk 4 px so anti-aliased and rim-lit edge pixels are not taken as cloth (2 px left a light spot on the back)"""
    from scipy.ndimage import label, binary_erosion, binary_fill_holes
    m = a.sum(2) < 400; lab, n = label(m); m = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
    m = binary_fill_holes(m); ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), binary_erosion(m, iterations=4)


def flatten_light(a, m, sigma=10):
    """the flat lay's own light (lit fold edges, shade under a sleeve) would be painted onto the 3D cloth where the 3D
    light shades it again: divide the brightness by its blur over the garment, keeping the knit and the label. The
    factor is held to 0.75-1.3 so the label stays white."""
    from scipy.ndimage import gaussian_filter
    L = a.mean(2); w = gaussian_filter(m.astype(float), sigma) + 1e-6
    Lb = gaussian_filter(L * m, sigma) / w; k = np.clip(np.median(L[m]) / np.maximum(Lb, 1), 0.75, 1.3)
    return np.clip(a * k[..., None], 0, 255)


def fill_background(a, m):
    """background pixels take the nearest garment pixel's colour: edge texels never sample the studio grey"""
    _, (iy, ix) = distance_transform_edt(~m, return_indices=True); return a[iy, ix]


fr = np.asarray(Image.open(f"{pdir}/{P['front']}").convert("RGB"), float)
bk = np.asarray(Image.open(f"{pdir}/{P['back']}").convert("RGB"), float)
fbox, fm = garment_box(fr); bbox, bm = garment_box(bk)


def to_back(p):
    """a front-photo point to the back photo: same place in the garment's bounding box, mirrored (seen from behind
    the garment's left is on the image's left)"""
    u = (np.asarray(p, float) - fbox[:2]) / (fbox[2:] - fbox[:2]); u[..., 0] = 1 - u[..., 0]
    return bbox[:2] + u * (bbox[2:] - bbox[:2])


cx = (P["hem_x"][0] + P["hem_x"][1]) / 2; half = (P["hem_x"][1] - P["hem_x"][0]) / 2
uv = np.zeros((len(UV), 2)); photo = np.zeros(len(UV), int)               # 0 front, 1 back
for k, n in enumerate(names):
    sel = pid == k; x, y = UV[sel, 0], UV[sel, 1]
    Vp = np.array(pat["panels"][n]["vertices"], float)
    back = n.endswith("btorso") or n.endswith("sleeve_b")
    if "torso" in n:
        top = Vp[:, 1].max(); hem_half = np.abs(Vp[Vp[:, 1] < Vp[:, 1].min() + 1, 0]).max()
        # one scale both ways (a flat photo), from the length; the sleeves lie over the body's sides, so the photo's
        # body looks narrower than the panel. Only the hem rib, gathered in, follows the photo's hem width.
        ppc = (P["hem_y"] - P["neck_y"]) / top; rib = (P["hem_y"] - P["rib_top_y"]) / ppc
        sx = ppc + (half / hem_half - ppc) * np.clip((rib + 2 - y) / 2, 0, 1)   # ramp over the 2 cm above the rib
        X = cx + x * sx                                                       # left panels x > 0: the image's right
        Y = P["hem_y"] - y * ppc
        # a panel wider than the photographed body (the chart's width against a narrower-looking photo, 2026-12-12:
        # the tee's sides sampled the studio grey past the outline, pale streaks on the 3D side) is fitted, row by row,
        # into the body's width in the photo (4 px in from its outline)
        yi = np.clip(np.round(Y).astype(int), 0, fm.shape[0] - 1); room = np.zeros(len(X))
        for yy in np.unique(yi):
            xs_ = np.nonzero(fm[yy])[0]
            if len(xs_):
                room[yi == yy] = (xs_.max() - cx) if x[yi == yy].mean() > 0 else (cx - xs_.min())
        rows_ = np.round(y).astype(int); halfp = np.zeros(len(x))
        for r_ in np.unique(rows_):
            halfp[rows_ == r_] = np.abs(x[np.abs(y - r_) < 1.0]).max()
        k_ = np.clip((room - 4) / np.maximum(halfp * sx, 1e-6), 0, 1)
        X = cx + x * sx * np.where(room > 0, k_, 1)
        q = np.c_[X, Y]
    else:
        L = np.abs(Vp[:, 0]).max(); s = 1 - np.abs(x) / L                    # 0 at the armhole, 1 at the cuff
        wid = np.interp(s, [0, 1], [-Vp[:, 1].min(), -Vp[np.abs(Vp[:, 0]) < 0.5, 1].min()])
        t = np.clip(-y / wid, 0, 1)                                         # 0 the over-arm fold, 1 the underarm seam
        side = P["sleeve_image_left"] if n.startswith("right") else P["sleeve_image_right"]   # front photo
        S, U, Co, Ci = (np.array(side[c], float) for c in ("S", "U", "Co", "Ci"))
        q = ((1 - s) * (1 - t))[:, None] * S + ((1 - s) * t)[:, None] * U + (s * (1 - t))[:, None] * Co + (s * t)[:, None] * Ci
        # a sleeve lying folded over the body shows its over-arm line but not its under-arm seam: the marked U-Ci is
        # then far shorter than the pattern's (m6238769: 144 px against 465 over the arm; the pattern has them near
        # equal) and the four-corner fit smears the weave (30 % of each sleeve stretched over 1.6x, 2026-12-12). The
        # panel is then laid on the photo at the over-arm line's own scale, turned to the inner side; what it reads
        # past the sleeve's hidden edge is the same cloth, on the body.
        und_pat = np.hypot(L, -Vp[:, 1].min() + Vp[np.abs(Vp[:, 0]) < 0.5, 1].min())
        if np.linalg.norm(Ci - U) / np.linalg.norm(Co - S) < 0.6 * und_pat / L:
            ax = (Co - S) / L; perp = np.array([-ax[1], ax[0]]); perp *= np.sign(perp @ (Ci - S))
            q = S + (s * L)[:, None] * ax + (-y)[:, None] * perp
            inside = lambda z: fm[np.clip(np.round(z[:, 1]).astype(int), 0, fm.shape[0] - 1), np.clip(np.round(z[:, 0]).astype(int), 0, fm.shape[1] - 1)] > 0
            for f_ in np.arange(0.95, 0.0, -0.05):        # past the garment's outline: drawn back toward the over-arm line
                out_ = ~inside(q)
                if not out_.any():
                    break
                q[out_] = (S + (s * L)[:, None] * ax + (-y * f_)[:, None] * perp)[out_]
            print(f"{n}: under-arm seam hidden in the photo (sleeve over the body): laid on at the over-arm line's scale")
    if back:
        q = to_back(q)
    uv[sel] = q; photo[sel] = int(back)
    print(f"{n:15s} {'back' if back else 'front'} photo x {q[:, 0].min():.0f}-{q[:, 0].max():.0f} y {q[:, 1].min():.0f}-{q[:, 1].max():.0f}")

def sleeve_edge_path(a, m, y0, y1, side, step=2):
    """the inner edge of a flat lay's sleeve lying on the body, rows y0..y1: the darkest thin line (2 px against 10 px
    blur) between 10 and 35 % of the garment's width in from its outline, followed as one path that moves at most
    `step` px a row (dynamic programming), so fold shadows and knit noise beside it are not taken. side 0: image left."""
    from scipy.ndimage import gaussian_filter
    L = a.mean(2); val = gaussian_filter(L, 10) - gaussian_filter(L, 2)
    rows = np.arange(int(y0), int(y1)); xs_, cost_ = [], []
    for y in rows:
        xs = np.nonzero(m[y])[0]; lo, hi = xs.min(), xs.max(); w = hi - lo
        r = np.arange(lo + int(0.10 * w), lo + int(0.35 * w)) if side == 0 else np.arange(hi - int(0.35 * w), hi - int(0.10 * w))
        xs_.append(r); cost_.append(-val[y, r])
    acc = [cost_[0]]; back_ = []
    for k in range(1, len(rows)):
        prev = acc[-1]; px_ = xs_[k - 1]; best = np.empty(len(xs_[k])); arg = np.empty(len(xs_[k]), int)
        for n_, x in enumerate(xs_[k]):
            ok = np.nonzero(np.abs(px_ - x) <= step)[0]
            if not len(ok):
                ok = np.array([np.argmin(np.abs(px_ - x))])
            j_ = ok[np.argmin(prev[ok])]; best[n_] = prev[j_] + cost_[k][n_]; arg[n_] = j_
        acc.append(best); back_.append(arg)
    n_ = int(np.argmin(acc[-1])); path = [xs_[-1][n_]]
    for k in range(len(rows) - 2, -1, -1):
        n_ = back_[k][n_]; path.append(xs_[k][n_])
    path = np.array(path[::-1], int); st = val[rows, path]
    # the line starts at the underarm: the first row from which it stays dark (median of the next 15 rows over 3)
    on = np.array([np.median(st[k:k + 15]) > 3 for k in range(len(rows))])
    k0 = int(np.argmax(on)) if on.any() else len(rows)
    rows, path, st = rows[k0:], path[k0:], st[k0:]
    if len(rows):
        from scipy.ndimage import median_filter
        rough = float(np.mean(np.abs(path - median_filter(path.astype(float), 31))))
        ok = np.median(st) >= 4.5 and rough <= 0.6          # a sleeve's edge: a clear, smooth line. The m7779210 back's
        # were 5.5 / 7.7 and 0.4 / 0.1 px; its front (sleeves beside the body, no line) gave knit noise 3.3 and ~1 px
        print(f"sleeve edge side {side}: rows {rows[0]}-{rows[-1]}, line {np.median(st):.1f}, off its smooth course "
              f"{rough:.1f} px: {'used' if ok else 'no sleeve over the body'}")
        if not ok:
            return rows[:0], path[:0].astype(float)
    return rows, path.astype(float)


def sleeve_mask(a, m, back_photo, grow=22):
    """where the flat lay's sleeves lie over the body: from each sleeve's underarm (found) down to the hem rib, the body
    beyond the sleeve's inner edge line (sleeve_edge_path), grown `grow` px for the line's own shadow"""
    out = np.zeros(m.shape, bool)
    for side, key in ((0, "sleeve_image_left"), (1, "sleeve_image_right")):
        hem = np.array([P["hem_x"][0], P["rib_top_y"]], float); top = np.array([0, P["neck_y"]], float)
        if back_photo:
            hem, top = to_back(hem), to_back(top)          # the back lay may put the sleeves elsewhere: searched
        rows, x = sleeve_edge_path(a, m, top[1] + 0.25 * (hem[1] - top[1]), hem[1], side if not back_photo else 1 - side)
        if not len(rows):
            continue
        sd = side if not back_photo else 1 - side
        cols = np.arange(m.shape[1])[None, :]
        band = cols < (x[:, None] + grow) if sd == 0 else cols > (x[:, None] - grow)
        out[rows] |= band
    return out & m


def torso_only(a, m, sl):
    """the body as if no sleeve lay on it (2026-12-12: the back photo's sleeve edges were painted down the 3D torso's
    sides as dark curved lines, user). Each row's covered stretch takes the body's own knit from just inside it,
    mirrored about the stretch's inner end, so the grain runs on; the light was already evened (flatten_light)."""
    out = a.copy(); H_, W_ = m.shape
    for y in range(H_):
        cov = np.nonzero(sl[y] & m[y])[0]; body = np.nonzero(m[y] & ~sl[y])[0]
        if not len(cov) or not len(body):
            continue
        for run in np.split(cov, np.nonzero(np.diff(cov) > 1)[0] + 1):
            inner = run[-1] + 1 if body.mean() > run.mean() else run[0] - 1     # the end facing the open body
            src = 2 * inner - run if body.mean() > run.mean() else 2 * inner - run
            src = np.clip(src, 0, W_ - 1); ok = m[y, src] & ~sl[y, src]
            out[y, run[ok]] = a[y, src[ok]]
            if (~ok).any() and ok.any():
                out[y, run[~ok]] = a[y, src[ok]].mean(0)
    return out


def fill_shadow_lines(a, m, rel=0.55, size=41, min_px=400):
    """thin dark lines on the body (a gap or shadow beside a sleeve, a fold's crease) at under `rel` of the local
    median brightness (size px) are filled from around them (cv2 inpaint): the 3D cloth casts its own shadows. Knit
    stitches stay (their shade is ~0.75-0.9 of the median); on a black garment it is relative too."""
    import cv2
    from scipy.ndimage import median_filter
    L = a.mean(2); med = median_filter(np.where(m, L, np.median(L[m])), size=size)
    dark = (m & (L < rel * med)).astype(np.uint8)
    # only long lines: a stitch's shade is a few px, a shadow line runs on (connected pieces over min_px, after
    # joining gaps of 3 px)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(dark, np.ones((3, 3), np.uint8)))
    big = np.nonzero(st[:, cv2.CC_STAT_AREA] >= min_px)[0]; big = big[big > 0]
    dark = (np.isin(lab, big) & (dark > 0)).astype(np.uint8)
    dark = cv2.dilate(dark, np.ones((5, 5), np.uint8))
    fill_shadow_lines.n = int(dark.sum())
    return cv2.inpaint(np.clip(a, 0, 255).astype(np.uint8), dark, 5, cv2.INPAINT_TELEA).astype(float)


# one texture: the front photo, the back photo, and both again with the sleeves taken off the body (for the torso
# panels), side by side at the front photo's height, background filled
H = fr.shape[0]; sb = H / bk.shape[0]
frl, bkl = flatten_light(fr, fm), flatten_light(bk, bm)
rs = lambda x: np.asarray(Image.fromarray(x.astype(np.uint8)).resize((round(bk.shape[1] * sb), H), Image.LANCZOS), float)
fr2 = fill_background(frl, fm); bk2 = rs(fill_background(bkl, bm))
fr3 = fill_background(fill_shadow_lines(torso_only(frl, fm, sleeve_mask(fr, fm, False)), fm), fm); nf = fill_shadow_lines.n
bk3 = rs(fill_background(fill_shadow_lines(torso_only(bkl, bm, sleeve_mask(bk, bm, True)), bm), bm))
print(f"torso: shadow-line pixels filled front {nf}, back {fill_shadow_lines.n}")
tex = np.concatenate([fr2, bk2, fr3, bk3], 1); W = tex.shape[1]
tor = np.isin(pid, [k for k, n in enumerate(names) if "torso" in n])
off = np.where(photo == 1, fr.shape[1], 0) + np.where(tor, fr.shape[1] + bk2.shape[1], 0)
px = off + np.where(photo == 1, uv[:, 0] * sb, uv[:, 0]); py = np.where(photo == 1, uv[:, 1] * sb, uv[:, 1])
Image.fromarray(tex.astype(np.uint8)).save(out + ".png")
np.savez(out + "_uv.npz", uv=np.c_[px / W, 1 - py / H].astype(np.float32))
print(f"wrote {out}.png ({W} x {H}), {out}_uv.npz")
