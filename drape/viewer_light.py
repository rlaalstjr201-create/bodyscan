"""The viewer's light on cloth and body, as the text of its shader and the same sums in Python (test_viewer_light.py).
Without them a white tee's armpit was a black patch and a third of its front was burnt out to plain white (four blind judges, 2026-12-21)."""

# x, y, z, power, breadth of each lamp, and the even light from all round
# (moved to the front for a day, 2026-12-22: a tee's folds were then half as strong as in its worn photo; with these they are as strong, exp/foldmap.py)
LAMPS = [[2.6, 3.0, 2.4, 3.4, 0.9], [-2.6, 3.0, -2.4, 3.4, 0.9], [-1.8, 1.8, 3.0, 1.0, 0.9], [1.8, 1.8, -3.0, 1.0, 0.9]]
SKY, GROUND, ROUND = 1.0, 0.6038, 0.8      # the light from above and from below (linear), and its power
KNEE = 0.6      # brighter than this is pressed together towards 1, so that no fold in the light is lost


def pressed(top):
    """the brightness shown for a point's brightest channel; the three keep their ratio"""
    from math import exp
    return top if top <= KNEE else KNEE + (1 - KNEE) * (1 - exp(-(top - KNEE) / (1 - KNEE)))


# SEEN: the share of the sky on the side drawn; vSent: the light the other surfaces send that side (bounce.py). The page defines both for each material
BOUNCE = "reflectedLight.indirectDiffuse *= clamp(SEEN, 0.0, 1.0); reflectedLight.indirectDiffuse += vSent * BRDF_Lambert(diffuseColor.rgb);"
PRESS = ("float top = max(outgoingLight.r, max(outgoingLight.g, outgoingLight.b)); "
         f"if (top > {KNEE}) outgoingLight *= ({KNEE} + {1 - KNEE:.4f} * (1.0 - exp(-(top - {KNEE}) / {1 - KNEE:.4f}))) / top;")


def page(text):
    """the viewer's page with these sums in it"""
    import json
    round_ = f"new THREE.HemisphereLight(new THREE.Color({SKY}, {SKY}, {SKY}), new THREE.Color({GROUND}, {GROUND}, {GROUND}), {ROUND})"
    for mark, value in (("HEMILIGHT", round_), ("LAMPSJSON", json.dumps(LAMPS)), ("BOUNCEGLSL", BOUNCE), ("PRESSGLSL", PRESS)):
        if text.count(mark) != 1:
            raise ValueError(f"the page holds {mark} {text.count(mark)} times, not once")
        text = text.replace(mark, value)
    return text


def mean_colour(col, uv=None, image=None):
    """linear, over the points: col (point, 3) up to 255, or what the image (row, column, 3) shows at uv, whose v goes upwards"""
    import numpy as np
    c = np.asarray(col, float)[:, :3]
    if image is not None:
        h, w = image.shape[:2]
        row, column = ((1 - uv[:, 1]) * (h - 1)).astype(int).clip(0, h - 1), (uv[:, 0] * (w - 1)).astype(int).clip(0, w - 1)
        c = np.asarray(image, float)[row, column]
    c = c / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).mean(0)


def packed(sent_):
    """(outer, inner, most): the light sent to each side as whole numbers up to 65535, of `most`"""
    import numpy as np
    most = max(float(sent_.max(initial=0)), 1e-6)
    whole = np.round(np.clip(sent_ / most, 0, 1) * 65535).astype(np.uint16)
    return whole[:, 0], whole[:, 1], most
