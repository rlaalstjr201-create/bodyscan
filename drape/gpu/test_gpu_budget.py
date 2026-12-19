"""gpu_budget.py over random weeks of use:
  (1) property: whatever is used each day, as long as each day uses at most its share, the week's hours are used to the end
      when the last day uses its share: nothing is left over
  (2) property: an idle day never lowers the next day's share; the hours it did not use are spread over the days after it
  (4) property: the week starts at the last reset; runs are counted to the minute across a dawn or reset, an open one up to now
  (3) property: no day's share is more than what is left of the week, and a job is sent to Kaggle only when it fits
Run: PYTHONPATH=".pylib;drape/gpu" python drape/gpu/test_gpu_budget.py [seed]     FAULT=fixed (share = week / 7) | eat (used today shrinks the share)
"""
import os
import sys

import numpy as np

import gpu_budget as g

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
DAY = g.DAY
if FAULT == "fixed":
    def fixed(now, runs, week_hours, reset):
        start = g.week_start(now, reset)
        day0 = start + np.floor((now - start) / DAY) * DAY
        spent = g.used(runs, day0, now)
        return week_hours / 7, spent, max(0.0, week_hours / 7 - spent), week_hours - g.used(runs, start, now)
    g.share = fixed
if FAULT == "eat":
    real = g.share

    def eat(now, runs, week_hours, reset):
        t, s, left, week = real(now, runs, week_hours, reset)
        return t - s, s, max(0.0, t - 2 * s), week
    g.share = eat


def week(r):
    """one simulated week: (shares, hours used per day, runs)"""
    reset = [int(r.integers(7)), int(r.integers(24))]
    hours = float(r.uniform(20, 40))
    t0 = g.week_start(1.8e9 + r.uniform(0, 30) * DAY, reset)
    runs, shares, spent = [], [], []
    for d in range(7):
        dawn = t0 + d * DAY + 60
        today = g.share(dawn, runs, hours, reset)[0]
        shares.append(today)
        if d == 6 and today > 20:      # a share longer than a day can hold: such a week cannot end at zero
            return None
        u = today if d == 6 else (0.0 if r.random() < 0.35 else r.uniform(0, 1) * today)
        k, t = 0.0, dawn
        while k < u - 1e-9:      # a day's use in jobs of up to an hour, each checked against what is left
            job = min(u - k, r.uniform(0.1, 1.0))
            left = g.share(t, runs, hours, reset)[2]
            if left < job - 1e-6:
                raise AssertionError(f"(3) day {d}: a job of {job:.2f} h did not fit {left:.2f} h left of a share it is within")
            runs.append([t, t + job * 3600, "job"])
            k, t = k + job, t + job * 3600 + 60
        spent.append(u)
    return hours, reset, shares, spent, runs, t0


def counted(r):
    """(4) the week starts at the last reset, and runs are counted minute by minute, across a dawn or a reset, an open one
    up to now: both against a slow count that shares no code with gpu_budget"""
    import time
    for _ in range(200):
        reset = [int(r.integers(7)), int(r.integers(24))]
        now = 1.8e9 + r.uniform(0, 30) * DAY
        t = now - now % 3600
        while time.gmtime(t).tm_wday != reset[0] or time.gmtime(t).tm_hour != reset[1]:
            t -= 3600
        assert g.week_start(now, reset) == t, f"(4) week start {g.week_start(now, reset)} not the last reset {t}"
        runs = [[s, s + r.uniform(60, 30000)] for s in now - r.uniform(0, 9 * DAY, 4)] + [[now - r.uniform(60, 9000), None]]
        a, b = now - r.uniform(0, 6 * DAY), now
        minutes = sum(1 for s, e in runs for m in np.arange(s, min(e or b, b), 60.0) if a <= m < b) / 60
        assert abs(g.used(runs, a, b) - minutes) < len(runs) / 60 + 1e-9, f"(4) {g.used(runs, a, b):.3f} h counted, {minutes:.3f} h ran"


def main():
    r = np.random.default_rng(SEED)
    counted(r)
    skipped = 0
    for _ in range(300):
        w = week(r)
        if w is None:
            skipped += 1
            continue
        hours, reset, shares, spent, runs, t0 = w
        assert abs(sum(spent) - hours) < 1e-3, f"(1) the week left {hours - sum(spent):.2f} of {hours:.2f} h unused"
        for d in range(6):
            if spent[d] == 0:
                assert shares[d + 1] >= shares[d] - 1e-9, f"(2) after an idle day the share fell {shares[d]:.2f} -> {shares[d + 1]:.2f}"
        now = t0 + 3 * DAY + 3600
        t, s, left, wk = g.share(now, runs, hours, reset)
        assert t <= hours - g.used(runs, t0, t0 + 3 * DAY) + 1e-9 and left <= wk + 1e-9, "(3) a share above what is left"
        assert abs(wk - max(0.0, hours - g.used(runs, t0, now))) < 1e-6, f"(4) {wk:.2f} h said left of the week, {hours - g.used(runs, t0, now):.2f} h are"
        assert (g.where(now, runs, hours, reset, 0.25, 0.1) == "kaggle") == (left >= 0.35), "(3) the job sent where it does not fit"
    print(f"seed {SEED}: ok ({skipped} of 300 weeks had a last day longer than a day can hold)")


if __name__ == "__main__":
    main()
