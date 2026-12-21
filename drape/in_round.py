"""A garment photographed in the round (on an unseen dummy, filled out), not flat: its sides turn away from the camera, so its body looks
narrower than the chart's chest though the photo's scale is right. Four of nine shop photos were such: the body 0.66 to 0.87 of the
chart's, the shoulders 0.97 to 0.99 (2026-12-21). The shoulders say which it is: a photo of another size, or a wrong scale, has them
off the chart as well. Then a print is as big as the length's scale makes it, on the front's middle."""
import numpy as np

AGREE_PCT = 5.0      # the shoulders to the chart's 어깨너비; the back's body to the front's


def shoulders(P, size, cm):
    """does the front photo show the chart's shoulder width at cm px a cm, its two sleeve seams' ends apart? P: flat_points.json"""
    ends = [P.get(f"sleeve_image_{s}", {}).get("S") for s in ("left", "right")]
    if not all(ends) or not size.get("어깨너비"):
        return False
    wide = np.hypot(*np.subtract(*ends)) / cm
    return bool(abs(wide / size["어깨너비"] - 1) * 100 <= AGREE_PCT)


def same_body(body_w, front_w):
    """the back's body as wide as the front's, that one known to be in the round"""
    return bool(front_w and body_w and abs(body_w / front_w - 1) * 100 <= AGREE_PCT)
