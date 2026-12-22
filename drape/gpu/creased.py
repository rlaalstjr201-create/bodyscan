"""What a job tells the crumple step (ppf_crumple.py) about the garment, and whether a job packed earlier still says so.
products/<id>/worn.json: its "creases" (0..1) is how much of its folds the garment remembers, as its worn photo shows it
(exp/foldmap.py); without it ppf_crumple.py takes its own value. 0 is a freshly pressed garment, not a missing value.
A sweater's ribs end in one layer; a tee's edges are turned over and stitched."""
import json
import os

import numpy as np


def asked(worn_json, kind):
    """the keys for the job: memory and hem, each only where it is not ppf_crumple.py's own value"""
    out = {"hem": 0.0} if kind == "knit" else {}
    if os.path.exists(worn_json):
        with open(worn_json, encoding="utf-8") as h:
            share = json.load(h).get("creases")
        if share is not None:
            assert type(share) in (int, float) and 0 <= share <= 1, f"creases in {worn_json}: a number from 0 to 1, not {share!r}"
            out["memory"] = float(share)
    return out


def old(job_file, worn_json, kind):
    """why this job is out of date, "" if it is not: a share written after the job was packed never reached the cloth
    (code review, 2026-12-23: the green tee's job from before its 0.35 would have passed with 0.15)"""
    with np.load(job_file) as J:
        says = {k: float(J[k]) for k in ("memory", "hem") if k in J.files}
    want = asked(worn_json, kind)
    return "" if says == want else f"the job says {says or 'nothing'} about creases and hem, the product {want or 'nothing'}: stage 1 again"
