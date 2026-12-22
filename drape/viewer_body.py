"""The figure the viewer shows under the garment: its skin and, when the body file has them (show_V, show_F), plain dark
trousers, as a shop's model wears some. They are only to be seen: no cloth is worked out against them."""
import numpy as np

SKIN = (0.46, 0.30, 0.235)      # linear
TROUSERS = (0.045, 0.045, 0.05)


def body_mesh(B, to3, colour):
    """the viewer's first mesh. B: the body file; to3: metres to the viewer's axes; colour: linear rows to the page's.
    own: each point's linear colour, for the light it sends on. (One mean of skin and trousers for both: a third of the
    tee's points got under 0.7 of their red bounced light, code review 2026-12-22)"""
    V, F = B["V"], B["F"]
    own = np.tile(SKIN, (len(V), 1))
    if "show_V" in B:
        used, new = np.unique(B["show_F"], return_inverse=True)
        F = np.r_[F, new.reshape(-1, 3) + len(V)]
        V = np.r_[V, B["show_V"][used]]
        own = np.r_[own, np.tile(TROUSERS, (len(used), 1))]
    return dict(name="몸", V=to3(V), F=F.astype(np.uint32), col=colour(own), own=own, ease=None)
