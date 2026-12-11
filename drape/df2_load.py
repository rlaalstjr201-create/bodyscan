"""Load an OpenMMLab DeepFashion2 checkpoint with torch's weights-only unpickler (no code in the file can run).
The files keep a few numpy scalars in their metadata; only those numpy data types are allowed in addition."""
import numpy as np, torch


def load_ckpt(path):
    from numpy._core.multiarray import scalar
    allow = [(scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allow += [type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32", "bool")]
    with torch.serialization.safe_globals(allow):
        return torch.load(path, map_location="cpu", weights_only=True)
