"""gate_stamp: (1) a change in any function of quality_gate.py that the GPU's programs use changes the stamp, a change in any
other, in a comment or in a docstring does not; (2) a job with another stamp is out of date, and then no result is taken for it and
none is imported; a job with this stamp, or from before there was one, is not.
Run: PYTHONPATH=".pylib;drape;drape/gpu" python drape/gpu/test_gate_stamp.py     FAULT=whole|blind|deaf|notes plants a fault"""
import ast
import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import fetch_result
import gate_stamp as gs

FAULT = os.environ.get("FAULT", "")
if FAULT == "whole":
    gs.stamp = lambda gate=None: hashlib.sha256((gate or gs.text("quality_gate.py")).encode()).hexdigest()[:16]
if FAULT == "blind":
    gs.stamp = lambda gate=None: "0" * 16
if FAULT == "notes":
    gs.plain = ast.unparse
if FAULT == "deaf":
    gs.old = lambda job: ""
bad = []
src = gs.text("quality_gate.py")
lines = src.split("\n")
used = {"rest_uv", "weld_pairs", "crossings"}
for x in ast.parse(src).body:
    if not isinstance(x, ast.FunctionDef):
        continue
    at = x.body[0].lineno - 1
    if at == x.lineno - 1:
        continue
    indent = " " * x.body[0].col_offset
    for new, matters in ((indent + "changed = 1", x.name in used), (indent + "# a word", False)):
        got = gs.stamp("\n".join(lines[:at] + [new] + lines[at:])) != gs.stamp(src)
        if got != matters:
            bad.append(f"(1) {x.name} with '{new.strip()}': the stamp {'changed' if got else 'stayed'}")
    note = ast.get_docstring(x, clean=False)
    if note and src.count(note) == 1 and gs.stamp(src.replace(note, note + " and a word")) != gs.stamp(src):
        bad.append(f"(1) {x.name}: a word in its docstring changed the stamp")
with tempfile.TemporaryDirectory() as d:
    for kind, extra, out_of_date in (("this", {"geometry": gs.stamp()}, False), ("none", {}, False), ("other", {"geometry": "mended"}, True)):
        job = os.path.join(d, f"{kind}.npz")
        np.savez(job, body=np.zeros((1, 3, 3)), **extra)
        if bool(gs.old(job)) != out_of_date:
            bad.append(f"(2) a job with {kind} stamp: {gs.old(job)!r}")
        code, said = fetch_result.fetch("g", 0.0005, d, job, d, pause=0.01)
        if code != 1 or ("stage 1 again" in said) != out_of_date:
            bad.append(f"(2) a job with {kind} stamp, waited for: {code}, {said}")
    shown = open(os.path.join(gs.HERE, "import_result.py"), encoding="utf-8").read()
    if "gate_stamp.old(sys.argv[6])" not in shown:
        bad.append("(2) import_result.py does not ask")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:6]))
sys.exit(1 if bad else 0)
