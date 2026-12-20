"""garment_steps.rest_on, on random runs of a cloth coming to rest (each rest takes a random share of the move away, or adds some):
  (1) it rests on exactly while the cloth moves at the limit or more, and never more than `more` times
  (2) what it gives back is the last rest's cloth and that rest's move; a cloth already at rest is not touched
Run: PYTHONPATH=".pylib;drape;drape/gpu" python drape/gpu/test_rest_on.py [seed]     FAULT=always|once|edge plants a fault"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garment_steps as gs

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")


def always(rest, W, moving, at_rest=5e-4, more=2):
    """planted: rests on whether it moves or not"""
    for _ in range(more):
        W, moving = rest(W)
    return W, moving


def once(rest, W, moving, at_rest=5e-4, more=2):
    """planted: one rest, however much it still moves"""
    return rest(W) if moving >= at_rest and more else (W, moving)


def edge(rest, W, moving, at_rest=5e-4, more=2):
    """planted: a cloth moving exactly the limit taken as at rest"""
    for _ in range(more):
        if moving <= at_rest:
            break
        W, moving = rest(W)
    return W, moving


rest_on = {"always": always, "once": once, "edge": edge}.get(FAULT, gs.rest_on)
bad = []
for case in range(300):
    r = np.random.default_rng([seed, case])
    more, limit = int(r.integers(0, 5)), float(r.uniform(1e-4, 1e-3))
    moves = list(limit * r.uniform(0.2, 3.0, 8))
    if case % 4 == 0:      # exactly at the limit still moves: import_result.py takes only less (outside review, 2026-12-20)
        moves[int(r.integers(0, 3))] = limit
    calls = []

    def rest(W):
        calls.append(W)
        return W + 1, moves[len(calls)]
    W, m = rest_on(rest, 0, moves[0], limit, more)
    want = 0
    while want < more and moves[want] >= limit:
        want += 1
    if len(calls) != want:
        bad.append(f"(1) case {case}: moves {np.round(np.array(moves) / limit, 2)} x the limit, {more} more allowed: rested {len(calls)} times, should {want}")
    elif W != want or m != moves[want]:
        bad.append(f"(2) case {case}: gave back cloth {W} moving {m:.2e}, should {want} moving {moves[want]:.2e}")
for b in bad[:5]:
    print("FAIL", b)
print("PASS" if not bad else f"{len(bad)} failed")
sys.exit(1 if bad else 0)
