"""The stamp of what the GPU's programs take from quality_gate.py. That file goes to the GPU host too, but a result carries
only the stamps of the solver and of the steps: a mended rest_uv would have left every old result looking new (code
review, 2026-12-16). The whole file is not stamped, for a changed limit of the gate makes no cloth old."""
import ast
import hashlib
import os
import re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def text(name):
    """a program's source; on the GPU host the files lie in one folder"""
    places = (os.path.join(HERE, name), os.path.join(os.path.dirname(HERE), name))
    with open(next(p for p in places if os.path.exists(p)), encoding="utf-8") as f:
        return f.read()


def plain(f):
    """a function's code without its comments and docstring: a note written there makes no cloth old"""
    body = f.body[1:] if ast.get_docstring(f) is not None else f.body
    return "\n".join([f.name, ast.unparse(f.args), *map(ast.unparse, body)])


def stamp(gate=None):
    """the hash of the functions of quality_gate.py that garment_steps.py calls, and of those they call"""
    gate = text("quality_gate.py") if gate is None else gate
    there = {x.name: x for x in ast.parse(gate).body if isinstance(x, ast.FunctionDef)}
    todo, used = re.findall(r"\bq\.(\w+)", text("garment_steps.py")), set()
    while todo:
        n = todo.pop()
        if n in there and n not in used:
            used.add(n)
            todo += [x.id for x in ast.walk(there[n]) if isinstance(x, ast.Name)]
    return hashlib.sha256("\n".join(plain(there[n]) for n in sorted(used)).encode()).hexdigest()[:16]


def old(job_file):
    """why this job is out of date, "" if it is not; a job from before the stamp says nothing"""
    J = np.load(job_file)
    if "geometry" not in J.files or str(J["geometry"]) == stamp():
        return ""
    return "quality_gate.py's functions that the GPU uses have changed since this job was packed: stage 1 again"
