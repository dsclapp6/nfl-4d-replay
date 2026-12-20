"""Calibrate shots from clicked field marks and draw the known field back over the frame.

    python -m replay4d.calib footage/my-play/*.clicks.json

For each clicks file: solve focal length + camera pose, print per-mark residuals, save
<shot>.f<frame>.calib.json and <shot>.f<frame>.overlay.jpg. If the drawn lines sit on the paint,
the calibration is right; a line off by N px means N px of error there.

The solved world is the corner frame (corner.py), with y flipped when the shot shows the
mirror-image corner, so it is always right-handed with z up.

A camera is a vector x = [focal, rotation vector (3), translation (3), gap], where gap is the
unknown distance from the sideline to the yard marks.
"""
import json
import sys
import cv2
import numpy as np
from replay4d import corner, geom, video

FLIP = np.diag([1.0, -1.0, 1.0])
MAX_RMS = 8.0      # px: refuse a worse click fit rather than feed it to a ruling
MAX_DIST = 250     # m: broadcast cameras sit closer than this
CLICK_SIGMA = 3.0  # px: how far off a hand click typically is
TRUNC = 4.0        # px: paint edges farther than this from the model are ignored (players, clutter)
MASKS = [(0.83, 0.0, 1.0, 0.12), (0.0, 0.83, 1.0, 1.0)]   # shortcut: where one network puts its logo and
                                                          # score bar (fractions of W, H); edit for others


def world_flip(mirror):
    return FLIP if mirror else np.eye(3)


def camera(x, size):
    return geom.P_of(geom.K_of(x[0], size), geom.rotation(x[1:4]), x[4:7])


# ---- click fit -------------------------------------------------------------------------------

def read_marks(points):
    """Clicked marks by kind: {"pt" | "gpt" | "line": [(name, known geometry, clicks (n,2)), ...]}."""
    marks = {"pt": [], "gpt": [], "line": []}
    known = {n: (k, d) for n, k, d in corner.landmarks()}
    for name, uvs in points.items():
        kind, d = known[name]
        if kind != "line" or len(uvs) >= 2:
            marks[kind].append((name, d, np.array(uvs, float)))
    return marks


def residuals(x, size, marks, mirror):
    """Pixel errors: 2 per point, then 1 (distance to line) per line click, then the distance prior."""
    P, F, gap = camera(x, size), world_flip(mirror), [0, x[7], 0]
    r = [geom.project(P, (X @ F)[None])[0][0] - uv[0] for _, X, uv in marks["pt"]]
    r += [geom.project(P, ((X + gap) @ F)[None])[0][0] - uv[0] for _, X, uv in marks["gpt"]]
    for _, (A, B), uv in marks["line"]:
        l = np.cross(P @ np.append(A @ F, 1), P @ np.append(B @ F, 1))   # image line through both
        r.append(np.c_[uv, np.ones(len(uv))] @ l / np.hypot(l[0], l[1]))
    # Near-flat telephoto views barely fix distance (zoom and distance trade off), so without this
    # the fit can drift off to infinity.
    r.append([100 * max(0.0, np.log(np.linalg.norm(x[4:7]) / MAX_DIST))])
    return np.concatenate([np.ravel(v) for v in r])


def per_mark_error(r, marks):
    """Split residuals() back into (name, px): point distance, or the worst click of a line."""
    out, i = [], 0
    for name, *_ in marks["pt"] + marks["gpt"]:
        out.append((name, np.hypot(*r[i:i + 2]))); i += 2
    for name, _, uv in marks["line"]:
        out.append((name, np.abs(r[i:i + len(uv)]).max())); i += len(uv)
    return out


def line_crossings(lines):
    """Where clicked lines cross gives exact points for free (sideline x goal line = the corner)."""
    meet = lambda a, b: np.cross(np.cross(*np.c_[a, [1, 1]]), np.cross(*np.c_[b, [1, 1]]))
    out = []
    for i, (_, A, ua) in enumerate(lines):
        for _, B, ub in lines[i + 1:]:
            X, u = meet(A[:, :2], B[:, :2]), meet(ua[:2], ub[:2])
            if abs(X[2]) > 1e-9 and abs(u[2]) > 1e-9:      # not parallel
                out.append((np.r_[X[:2] / X[2], 0], u[:2] / u[2]))
    return out


def starting_cameras(marks, crossings, size, mirror):
    """Two families of rough guesses: from the ground plane, and upright cameras around the corner."""
    F = world_flip(mirror)
    exact = crossings + [(X, uv[0]) for _, X, uv in marks["pt"]]
    marks_at = lambda gap: [(X + [0, gap, 0], uv[0]) for _, X, uv in marks["gpt"]]
    planar, upright = [], []
    for gap in np.arange(0.05, 1.0, 0.05):
        X, uv = map(np.array, zip(*exact + marks_at(gap)))
        try:
            K, R, t, _ = geom.calibrate(X @ F, uv, size, max_rms=np.inf)
        except RuntimeError:
            continue
        planar.append(np.r_[K[0, 0], geom.rot_vector(R), t, gap])
    # The planar guesses are poor for a long telephoto view with few marks. Upright cameras are
    # zoomed to match how spread out the clicks are.
    aim = np.mean([X for X, _ in exact + marks_at(0)], 0) @ F
    spread = np.std(np.concatenate([uv for kind in marks.values() for _, _, uv in kind]))
    for dist in (8, 30, 120):
        for az in np.radians(np.arange(0, 360, 45)):
            for el in np.radians([8, 30]):
                C = aim + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
                K, R, t = geom.look_at(C, aim, dist * spread / 3, size)
                upright.append(np.r_[K[0, 0], geom.rot_vector(R), t, corner.GAP0])
    return planar, upright


def fit_clicks(marks, size):
    """Best camera for the clicks over both mirror-image corners: (rms, mirror, x), or None."""
    crossings = line_crossings(marks["line"])
    if len(marks["pt"]) + len(marks["gpt"]) + len(crossings) < 5:
        return None
    fits = []
    for mirror in (False, True):
        fun = lambda x: residuals(x, size, marks, mirror)
        # Best 3 of each family: the best few overall can all be copies of one wrong guess.
        starts = [x for family in starting_cameras(marks, crossings, size, mirror)
                  for x in sorted(family, key=lambda x: np.sum(fun(x) ** 2))[:3]]
        for x0 in starts:
            x, r = geom.lm(x0, fun)
            # Impostors fit just as well: a camera reflected through the ground, or one facing away.
            height = (-geom.rotation(x[1:4]).T @ x[4:7])[2]
            if height > 0 and x[6] > 0 and x[0] > 0:
                fits.append((np.sqrt(np.mean(r ** 2)), mirror, x))
    return min(fits, key=lambda f: f[0]) if fits else None


# ---- paint fit -------------------------------------------------------------------------------

def paint_points(gap, mirror):
    """Points every 5 cm along both edges of every painted stripe near the corner."""
    h = 2 * corner.IN   # half width of a 4 in line
    S = [((-10 * corner.YD, 0, 0), (11 * corner.YD, 0, 0)),                        # sideline inner edge
         ((0, 0, 0), (0, 15, 0)), ((-corner.GL_W, 0, 0), (-corner.GL_W, 15, 0))]   # goal line edges
    for k in range(1, 11):
        far = 15 if k % 5 == 0 else gap + corner.MARK_LEN
        S += [((k * corner.YD + d, gap, 0), (k * corner.YD + d, far, 0)) for d in (-h, h)]
    pts = [np.linspace(p, q, max(2, int(np.linalg.norm(np.subtract(q, p)) / 0.05))) for p, q in S]
    return np.concatenate(pts) @ world_flip(mirror)


def edge_distance(img):
    """Distance (px) from every pixel to the nearest image edge, with TV graphics blanked."""
    e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0), 40, 120)
    H, W = e.shape
    for x0, y0, x1, y1 in MASKS:
        e[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 0
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 5)


def sample(D, uv, trunc=TRUNC):
    """Bilinear lookup of D at float pixel positions, capped at trunc; outside the image counts as trunc."""
    H, W = D.shape
    u, v = uv[:, 0], uv[:, 1]
    ok = (u >= 0) & (v >= 0) & (u < W - 1) & (v < H - 1)
    u0, v0 = np.clip(u, 0, W - 2).astype(int), np.clip(v, 0, H - 2).astype(int)
    fu, fv = np.clip(u - u0, 0, 1), np.clip(v - v0, 0, 1)
    d = (D[v0, u0] * (1 - fu) * (1 - fv) + D[v0, u0 + 1] * fu * (1 - fv)
         + D[v0 + 1, u0] * (1 - fu) * fv + D[v0 + 1, u0 + 1] * fu * fv)
    return np.where(ok, np.minimum(d, trunc), trunc)


def snap_to_paint(x, size, marks, mirror, img):
    """Pull the painted edges of the model onto the real paint. Returns x, points used, median px off.

    Clicks stay in, down-weighted, so the fit can't slide to the wrong yard line. The gap stays at
    the click fit: the short ticks beside the sideline would snap onto the sideline's edge.
    """
    D, gap = edge_distance(img), x[7]
    X = paint_points(gap, mirror)

    def off(x):
        return sample(D, geom.project(camera(x, size), X)[0])

    def near(x):
        return (geom.project(camera(x, size), X)[1] > 0) & (off(x) < TRUNC)

    for _ in range(3):   # re-pick which model points are near paint as the fit improves
        keep = near(x)
        pose, _ = geom.lm(x[:7], lambda p: np.r_[residuals(np.r_[p, gap], size, marks, mirror) / CLICK_SIGMA,
                                                 off(p)[keep]])
        x = np.r_[pose, gap]
    d = off(x)[near(x)]
    return x, len(d), float(np.median(d)) if len(d) else np.nan


def solve(clicks, img=None):
    """Clicks (and the frame, if given) -> calibration dict and per-mark errors."""
    size, marks = tuple(clicks["size"]), read_marks(clicks["points"])
    where = f"{clicks['video']} f{clicks['frame']}"
    fit = fit_clicks(marks, size)
    if fit is None:
        raise SystemExit(f"{where}: no consistent camera. Needs 5+ points or line crossings; recheck the clicks")
    _, mirror, x = fit
    paint_pts, paint_px = 0, None
    if img is not None:
        x, paint_pts, paint_px = snap_to_paint(x, size, marks, mirror, img)
    r = residuals(x, size, marks, mirror)
    rms = np.sqrt(np.mean(r ** 2))
    if rms > MAX_RMS:
        raise SystemExit(f"{where}: best fit is {rms:.1f} px RMS; recheck the clicks")
    cal = dict(video=clicks["video"], frame=clicks["frame"], size=list(size), K=geom.K_of(x[0], size).tolist(),
               R=geom.rotation(x[1:4]).tolist(), t=x[4:7].tolist(), mirror=mirror, rms=rms, gap=x[7],
               paint_pts=paint_pts, paint_px=paint_px)
    return cal, per_mark_error(r, marks)


def pose_of(cal):
    """K, R, t of a saved calibration as arrays."""
    return tuple(np.array(cal[k]) for k in "KRt")


def centre_of(cal):
    """Camera position in corner coordinates."""
    _, R, t = pose_of(cal)
    return -R.T @ t @ world_flip(cal["mirror"])


def draw(img, P, mirror, gap, col=(0, 255, 255)):
    """Draw the corner on an image enlarged 2x. Project the corner's line segments (sampled, so lines behind the camera are skipped)."""
    for p, q in corner.segments(gap):
        X = np.linspace(p, q, 60) @ world_flip(mirror)
        uv, d = geom.project(P, X)
        for a, b, ok in zip(uv[:-1], uv[1:], (d[:-1] > 0) & (d[1:] > 0)):
            if ok and np.all(np.abs(np.r_[a, b]) < 1e4):
                cv2.line(img, tuple(np.round(a * 2).astype(int)), tuple(np.round(b * 2).astype(int)), col, 1, cv2.LINE_AA)


def main(paths):
    mirrors = []
    for path in paths:
        clicks = json.load(open(path))
        frame = video.read_frame(clicks["video"], clicks["frame"])
        cal, per = solve(clicks, frame)
        K, R, t = pose_of(cal)
        C = centre_of(cal)
        print(f"\n{path}\n  {len(per)} marks, reprojection {cal['rms']:.2f} px RMS, focal {K[0, 0]:.0f} px "
              f"({np.degrees(2 * np.arctan(cal['size'][0] / 2 / K[0, 0])):.1f} deg wide), "
              f"{'mirror' if cal['mirror'] else 'normal'} corner")
        print(f"  camera at {C[0]:+.1f} m downfield, {C[1]:+.1f} m from sideline, {C[2]:.1f} m high; "
              f"{np.linalg.norm(C):.1f} m from the pylon")
        print(f"  paint fit: {cal['paint_pts']} model edge points on real paint, median {cal['paint_px']:.2f} px off "
              f"(clicks now {cal['rms']:.2f} px RMS from the refined model)")
        print(f"  sideline -> yard-mark gap solved as {cal['gap'] / corner.IN:.1f} in (old rulebook: 8 in)")
        for name, px in sorted(per, key=lambda e: -e[1]):
            print(f"    {px:5.2f} px  {name}")
        img = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        draw(img, geom.P_of(K, R, t), cal["mirror"], cal["gap"])
        for uvs in clicks["points"].values():
            for u, v in np.array(uvs) * 2:
                cv2.drawMarker(img, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
        base = path.replace(".clicks.json", "")
        cv2.imwrite(base + ".overlay.jpg", img)
        json.dump(cal, open(base + ".calib.json", "w"), indent=1)
        print(f"  -> {base}.overlay.jpg, {base}.calib.json")
        mirrors.append(cal["mirror"])
    if len(set(mirrors)) > 1:
        print("\nWARNING: shots disagree on which corner this is; at least one calibration is wrong.")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
