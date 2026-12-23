"""viewer_frame.py: python drape/test_viewer_frame.py [seed]   300 figures of 1.4 to 2.1 m, and the camera that uses it:
(1) a place at the same share of the figure's height falls on the same place of the picture, whatever the height, and wherever
the figure stands; the garment has no say, before the figure or after it; (2) a page without a figure is framed as VIEWS has it;
(3) the browser is sent to the views of this page's figure, and to VIEWS themselves when asked for the fixed ones: gates.shots run
with a browser that only writes down where it is sent; (4) the page writes its meshes as this reads them.
Each of FAULTS planted in viewer_frame.py, and of OTHERS in gates.py, must be caught. (Looking for the name alone passed a
gates.py that no longer framed by it: code review, 2026-12-23)"""
import base64
import json
import pathlib
import re
import sys
import tempfile
import types

import numpy as np

HERE = pathlib.Path(__file__).parent
FAULTS = (("z * of", "z"), ("far * of", "far"), ("/ SET_ON", "/ SET_ON ** 2"), ("[:, 1])", "[:, 0])"), ("np.ptp(np", "np.max(np"),
          ("html.find(FIGURE)", "html.find('const DATA')"), ("not 0.5 < tall < 2.6", "False"))
OTHERS = (("enumerate(views) if", "enumerate(VIEWS) if"), (" if v[0] in only", ""), ("VIEWS if fixed else frame()", "frame()"))
VIEWS = ((0, 4, 1.12, 1.5), (90, 4, 1.12, 1.5), (35, 30, 1.25, 1.1))
HALF = np.tan(np.radians(5.1)) * 3      # the page's lens: half the picture's height for each metre of distance


def on_picture(view, height):
    """where a place `height` up the figure's middle line falls, -1 the lower edge to 1 the upper (the far lens: rays all but parallel)"""
    return (height - view[2]) * np.cos(np.radians(view[1])) / (view[3] * HALF)


def figure(tall, r):
    """points of a figure `tall` high that stands anywhere and is less wide and deep than high"""
    P = r.uniform(0, 1, (50, 3)) * [0.5, tall, 0.3]
    P[:2, 1] = 0, tall
    return P + r.uniform(-1, 1, 3)


def page(tall, r):
    """a page of a figure and of a garment of any height, as export_viewer.py writes it"""
    b64 = lambda P: base64.b64encode(P.astype("<f4").tobytes()).decode()
    meshes = [dict(name=n, sky=b64(r.uniform(0, 1, (50, 2))), V=b64(figure(h, r)), F="AAAA") for n, h in (("몸", tall), ("tee", r.uniform(0.4, 0.9)))]
    r.shuffle(meshes)
    return "<html>\nconst DATA = " + json.dumps(meshes) + ";\n</html>"


def wrong(vf, r):
    for _ in range(300):
        tall, share = r.uniform(1.4, 2.1), r.uniform(0.3, 1)
        for a, b in zip(vf.views(page(tall, r), VIEWS), VIEWS):
            if a[:2] != b[:2] or abs(on_picture(a, share * tall) - on_picture(b, share * 1.6)) > 0.01:
                return f"a figure {tall:.2f} m tall is not framed as one of 1.6 m"
    for tall in (0.4, 2.7):
        try:
            vf.views(page(tall, r), VIEWS)
            return f"a figure {tall} m tall is taken for a person"
        except ValueError:
            pass
    if vf.views("<html>nothing</html>", VIEWS) != VIEWS:
        return "a page without a figure is framed anew"
    return None


def caught(vf, seed):
    """a planted fault that refuses the page is caught too"""
    try:
        return wrong(vf, np.random.default_rng(seed))
    except ValueError as e:
        return str(e)


def sent(gates_text, vf, r):
    """(3)"""
    g = types.ModuleType("gates_read")
    g.__file__ = str(HERE.parent / "gates.py")
    exec(compile(gates_text, "gates.py", "exec"), g.__dict__)
    tall, to = r.uniform(1.7, 2.1), {}

    def browser(line, **_):
        shot = pathlib.Path(next(a for a in line if a.startswith("--screenshot=")).split("=", 1)[1])
        to[shot.name] = [float(re.search(p, line[-1])[1]) for p in (r"az=([\d.]+)", r"el=([\d.]+)", r"#t=0,([\d.]+)", r"&d=([\d.]+)")]
        shot.write_bytes(shot.name.encode())
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        (t / "viewer").mkdir()
        (t / "viewer/x.html").write_text(page(tall, r), encoding="utf-8")
        g.ROOT, g.frame, g.subprocess = t, lambda: vf, types.SimpleNamespace(run=browser)
        for fixed, of in ((False, tall / 1.6), (True, 1.0)):
            g.shots("x", t, fixed)
            want = [(a, e, z * of, d * of) for a, e, z, d in g.VIEWS]
            if np.abs(np.array([to[f"view_{k + 1}.png"] for k in range(6)]) - want).max() > 0.002:
                return f"the browser is not sent to the {'fixed views' if fixed else 'views of this figure'}"
        to.clear()
        g.shots("x", t, only=(0, 2))
        if sorted(to) != ["view_1.png", "view_3.png"]:
            return "other views are drawn than those asked for"
    return None


def written():
    """(4), by the page's own text: it cannot be made without a garment"""
    text = (HERE / "export_viewer.py").read_text(encoding="utf-8")
    ok = "const DATA = DATAJSON" in text and 'data = [dict(name=m["name"], sky=' in text and 'V=b64(m["V"])' in text and "meshes = [viewer_body.body_mesh(" in text and 'dict(name="몸"' in (HERE / "viewer_body.py").read_text(encoding="utf-8")
    return None if ok else "export_viewer.py writes the figure or its points otherwise: look at viewer_frame.height"


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    text = (HERE / "viewer_frame.py").read_text(encoding="utf-8")

    def made(source):
        m = types.ModuleType("viewer_frame")
        exec(compile(source, "viewer_frame.py", "exec"), m.__dict__)
        return m

    vf, r = made(text), np.random.default_rng(seed)
    gates_text = (HERE.parent / "gates.py").read_text(encoding="utf-8")
    bad = [w for w in (wrong(vf, r), sent(gates_text, vf, r), written()) if w]
    for old, new in OTHERS:
        assert gates_text.count(old) == 1, old
        if not sent(gates_text.replace(old, new), vf, r):
            bad.append(f"not caught in gates.py: {old} -> {new}")
    for old, new in FAULTS:
        assert text.count(old) == 1, old
        if not caught(made(text.replace(old, new)), seed):
            bad.append(f"not caught: {old} -> {new}")
    print("\n".join(bad) or f"ok: framing by the figure's height, {len(FAULTS) + len(OTHERS)} faults caught")
    sys.exit(bool(bad))
