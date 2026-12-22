"""How the six pictures of a page are framed: by the figure's own height. The views were set on a figure of 1.6 m; at the same
heights a man of 1.82 m lost his neck and the garment's collar touched the picture's upper edge (2026-12-23). The height is read
from the figure in the page, so that pages made before are framed by the same rule and can be compared with new ones."""
import base64
import json
import re

import numpy as np

FIGURE = '{"name": ' + json.dumps("몸")      # as export_viewer.py writes viewer_body.py's mesh
SET_ON = 1.6      # m: the figure the views in gates.py were set on


def height(html):
    """how tall the page's figure is, the mesh called FIGURE (metres, y up); None if the page has none"""
    data = html.find(FIGURE)
    found = re.compile(r'"V": "([A-Za-z0-9+/=]+)"').search(html, data) if data >= 0 else None
    return float(np.ptp(np.frombuffer(base64.b64decode(found[1]), "<f4").reshape(-1, 3)[:, 1])) if found else None


def views(html, views_):
    """views_ (round the figure, up, the height looked at, how far off) for this page's figure"""
    tall = height(html)
    if tall is None:
        return tuple(views_)
    if not 0.5 < tall < 2.6:
        raise ValueError(f"a figure {tall} m tall")
    of = tall / SET_ON
    return tuple((round_, up, round(z * of, 4), round(far * of, 4)) for round_, up, z, far in views_)
