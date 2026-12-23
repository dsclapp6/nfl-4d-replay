"""Known geometry around a goal-line pylon, for calibrating real broadcast frames.

Corner frame (meters): origin where the goal line's field-side edge (= the goal-line plane) meets
the sideline's inner edge. x runs downfield away from the end zone (end zone is x < 0), y runs from
the sideline into the field (out of bounds is y < 0), z up. The two sideline corners are mirror
images, so calibration also tries y -> -y and keeps whichever fits (calib.py).

Three kinds of mark:
  pt   exact 3D point (pylon corners)
  line any clicks along a straight painted edge; only "lies on this line" is used
  gpt  yard-mark end, and
  gline yard line: their spacing is certain, but where the whole set starts is not. Rulebooks say 8 in
       from the sideline and whole yards from the goal line; real fields are off by up to 20 cm. So both
       carry an unknown offset (along the sideline, away from it) that calib.py solves for

Sources: the league rulebook (goal line 8 in wide, other lines and yard marks 4 in x 2 ft, pylons at the
inside corners of goal line x sideline, 4 x 4 x 18 in; yard numbers 6 ft tall, bottoms 36 ft from the
sideline; white border 6 ft).
shortcut: pylon footprint assumed flush with the goal-line plane and the sideline edge (+/- a few cm).
"""
import numpy as np

IN = 0.0254
YD = 0.9144
GL_W = 8 * IN                 # goal line width (it lies in the end zone: x in [-GL_W, 0])
PYLON, PYLON_H = 4 * IN, 18 * IN
OFFSET0, MARK_LEN = (0.0, 8 * IN), 24 * IN   # starting guess for the yard marks' offset; mark length
BORDER = 6 * 12 * IN          # white border outside the sideline
NUMBERS = 36 * 12 * IN, 42 * 12 * IN         # bottoms and tops of the yard numbers


REACH = 26                    # yards from the goal line where yard lines and marks are looked for
_RULEBOOK = dict(GL_W=GL_W, PYLON=PYLON, PYLON_H=PYLON_H, OFFSET0=OFFSET0, MARK_LEN=MARK_LEN, BORDER=BORDER, REACH=REACH)


def use(field):
    """Measure this play's field by its own marks: any of the keys below, "gap" (sideline to mark), in meters, "reach" in yards. None is
    the rulebook above."""
    f, g = field or {}, globals()
    g.update(_RULEBOOK)
    for key, name in (("border", "BORDER"), ("goal", "GL_W"), ("pylon", "PYLON"), ("pylon_height", "PYLON_H"), ("mark", "MARK_LEN"), ("reach", "REACH")):
        if key in f:
            g[name] = f[key]
    if "gap" in f:
        g["OFFSET0"] = (0.0, f["gap"])


def line(x0, y0, x1, y1):
    return np.array([[x0, y0, 0.0], [x1, y1, 0.0]])


def landmarks(every=False):
    """Ordered (name, kind, data). Click order in click.py follows this list. every: also the marks far from the goal line."""
    L = [("sideline inner edge", "line", line(0, 0, 1, 0)),
         ("goal line FRONT (field-side) edge", "line", line(0, 0, 0, 1)),
         ("goal line BACK edge", "line", line(-GL_W, 0, -GL_W, 1)),
         ("border outer edge", "line", line(0, -BORDER, 1, -BORDER)),
         ("yard numbers: bottoms (sideline side)", "line", line(0, NUMBERS[0], 1, NUMBERS[0])),
         ("yard numbers: tops", "line", line(0, NUMBERS[1], 1, NUMBERS[1]))]
    for zn, z in (("top", PYLON_H), ("bottom", 0)):
        for xn, x in (("field side", 0), ("end-zone side", -PYLON)):
            for yn, y in (("inbounds", 0), ("outside", -PYLON)):
                L.append((f"pylon {zn}: {xn}, {yn} corner", "pt", np.array([x, y, z])))
    for k in [k for k in range(1, REACH) if k % 5] if every else (1, 2, 3, 4):
        L.append((f"{k}-yd mark: sideline end", "gpt", np.array([k * YD, 0, 0])))
        L.append((f"{k}-yd mark: field end", "gpt", np.array([k * YD, MARK_LEN, 0])))
    for k in range(5, REACH, 5) if every else (5, 10, 15, 20):
        L.append((f"{k}-yd line (center)", "gline", line(k * YD, 0, k * YD, 1)))
    L.append(("end line FRONT edge", "line", line(-10 * YD, 0, -10 * YD, 1)))
    return L


def segments(offset=OFFSET0):
    """3D line segments to draw as an overlay / map (pairs of points)."""
    end = 11 if REACH == _RULEBOOK["REACH"] else REACH
    S = [((-11 * YD, 0, 0), (end * YD, 0, 0)),              # sideline inner edge
         ((-11 * YD, -BORDER, 0), (end * YD, -BORDER, 0)),   # border outer edge (nominal)
         ((0, -BORDER, 0), (0, 8 * YD, 0)), ((-GL_W, -BORDER, 0), (-GL_W, 8 * YD, 0)),   # goal line
         ((-10 * YD, -BORDER, 0), (-10 * YD, 8 * YD, 0))]    # end line
    shift, gap = offset
    for k in range(1, end):
        far = 8 * YD if k % 5 == 0 else gap + MARK_LEN
        S.append(((k * YD + shift, gap, 0), (k * YD + shift, far, 0)))
    x0, x1, y0, y1 = -PYLON, 0, -PYLON, 0                   # pylon box edges
    for z in (0, PYLON_H):
        S += [((x0, y0, z), (x1, y0, z)), ((x1, y0, z), (x1, y1, z)), ((x1, y1, z), (x0, y1, z)), ((x0, y1, z), (x0, y0, z))]
    S += [((x, y, 0), (x, y, PYLON_H)) for x in (x0, x1) for y in (y0, y1)]
    return np.array(S, float)
