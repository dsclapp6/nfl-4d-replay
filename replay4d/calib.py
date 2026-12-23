"""Calibrate shots from clicked field marks and draw the known field back over the frame.

    python -m replay4d.calib footage/my-play/*.clicks.json

For each clicks file: solve focal length + camera pose, print per-mark residuals, save
<shot>.f<frame>.calib.json and <shot>.f<frame>.overlay.jpg. If the drawn lines sit on the paint,
the calibration is right; a line off by N px means N px of error there.

The solved world is the corner frame (corner.py), with y flipped when the shot shows the
mirror-image corner, so it is always right-handed with z up.

A camera is a vector x = [focal, rotation vector (3), translation (3), shift, gap]. The last two are the
yard marks' unknown offset (corner.py). It belongs to the field, not the camera, so give all shots of a
play in one go: they are solved together with one shared offset.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from replay4d import corner, geom, video

FLIP = np.diag([1.0, -1.0, 1.0])
MAX_RMS = 8.0      # px: refuse a worse click fit rather than feed it to a ruling
MOUNTED = 15       # m: cameras farther than this stand on fixed mounts, so all their frames share one position
MAX_DIST = 150     # m: broadcast cameras sit closer than this
CLICK_SIGMA = 3.0  # px: how far off a hand click typically is
SHIFT_SIGMA = 0.15 # m: yard marks are rarely farther than this from where the rulebook puts them
TRUNC = 4.0        # px: paint edges farther than this from the model are ignored (players, clutter)
MASKS = [(0.83, 0.0, 1.0, 0.12), (0.0, 0.83, 1.0, 1.0)]   # where TV graphics cover the picture (fractions of W, H);
                                                          # play.json can give its own per shot
PLACE_SIGMA = 0.05 # m: how exactly a camera stays at the place its clicks file gives


def settings(clip):
    """The field and the graphics of the play a clip belongs to, from the play.json beside it."""
    path = Path(clip).with_name("play.json")
    play = video.read_json(path) if path.exists() else {}
    corner.use(play.get("field"))
    return play.get("shots", {}).get(Path(clip).stem, {}).get("masks", MASKS)


def world_flip(mirror):
    return FLIP if mirror else np.eye(3)


def camera(x, size):
    return geom.P_of(geom.K_of(x[0], size), geom.rotation(x[1:4]), x[4:7])


# ---- click fit -------------------------------------------------------------------------------

def read_marks(points, place=None):
    """Clicked marks by kind: {"pt" | "gpt" | "line" | "gline": [(name, known geometry, clicks (n,2)), ...]}, and the
    camera's place in corner coordinates if it is known."""
    marks = {"pt": [], "gpt": [], "line": [], "gline": [], "place": place}
    known = {n: (k, d) for n, k, d in corner.landmarks(every=True)}
    for name, uvs in points.items():
        if name not in known:
            raise SystemExit(f"there is no mark called '{name}'; corner.py lists the names")
        kind, d = known[name]
        if not kind.endswith("line") or len(uvs) >= 2:
            marks[kind].append((name, d, np.array(uvs, float)))
    return marks


def residuals(x, size, marks, mirror):
    """Pixel errors: 2 per point, then 1 (distance to line) per line click, then the priors."""
    P, F, offset = camera(x, size), world_flip(mirror), [x[7], x[8], 0]
    r = [geom.project(P, (X @ F)[None])[0][0] - uv[0] for _, X, uv in marks["pt"]]
    r += [geom.project(P, ((X + offset) @ F)[None])[0][0] - uv[0] for _, X, uv in marks["gpt"]]
    for _, (A, B), uv in marks["line"] + [(n, d + offset, uv) for n, d, uv in marks["gline"]]:
        l = np.cross(P @ np.append(A @ F, 1), P @ np.append(B @ F, 1))   # image line through both
        r.append(np.c_[uv, np.ones(len(uv))] @ l / np.hypot(l[0], l[1]))
    # Near-flat telephoto views barely fix distance (zoom and distance trade off), so without this
    # the fit can drift off to infinity.
    if marks.get("place"):
        r.append(CLICK_SIGMA * (-geom.rotation(x[1:4]).T @ x[4:7] - np.array(marks["place"]) @ F) / PLACE_SIGMA)
    r.append([100 * max(0.0, np.log(np.linalg.norm(x[4:7]) / MAX_DIST)), *CLICK_SIGMA * (x[7:] - corner.OFFSET0) / SHIFT_SIGMA])
    return np.concatenate([np.ravel(v) for v in r])


def per_mark_error(r, marks):
    """Split residuals() back into (name, px): point distance, or the worst click of a line."""
    out, i = [], 0
    for name, *_ in marks["pt"] + marks["gpt"]:
        out.append((name, np.hypot(*r[i:i + 2]))); i += 2
    for name, _, uv in marks["line"] + marks["gline"]:
        out.append((name, np.abs(r[i:i + len(uv)]).max())); i += len(uv)
    return out


def line_crossings(lines):
    """Where clicked lines cross gives exact points for free (sideline x goal line = the corner)."""
    meet = lambda a, b: np.cross(np.cross(*np.c_[a, [1, 1]]), np.cross(*np.c_[b, [1, 1]]))
    out = []
    for i, (_, A, ua) in enumerate(lines):
        for _, B, ub in lines[i + 1:]:
            X, u = meet(A[:, :2], B[:, :2]), meet(ua[[0, -1]], ub[[0, -1]])
            if abs(X[2]) > 1e-9 and abs(u[2]) > 1e-9:      # not parallel
                out.append((np.r_[X[:2] / X[2], 0], u[:2] / u[2]))
    return out


def starting_cameras(marks, crossings, size, mirror):
    """Families of rough guesses: from the ground plane, then upright cameras on each side of the corner."""
    F = world_flip(mirror)
    exact = crossings + [(X, uv[0]) for _, X, uv in marks["pt"]]
    marks_at = lambda gap: [(X + [0, gap, 0], uv[0]) for _, X, uv in marks["gpt"]]
    planar, families = [], []
    for gap in (0.1, 0.25, 0.5):
        X, uv = map(np.array, zip(*exact + marks_at(gap)))
        try:
            K, R, t, _ = geom.calibrate(X @ F, uv, size, max_rms=np.inf)
        except RuntimeError:
            continue
        planar.append(np.r_[K[0, 0], geom.rot_vector(R), t, 0, gap])
    # The planar guesses are poor for a long telephoto view with few marks. Upright cameras are zoomed to
    # show the known points at the size they were clicked.
    X, uv = map(np.array, zip(*(exact[len(crossings):] + marks_at(corner.OFFSET0[1]) or exact)))
    aim = X.mean(0) @ F
    zoom = np.ptp(uv, 0).max() / max(np.ptp(X, 0).max(), 0.1)
    for az in np.radians(np.arange(0, 360, 30)):
        families.append([])
        for dist in (8, 30, 120):
            for el in np.radians([1, 8, 30]):
                C = aim + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
                K, R, t = geom.look_at(C, aim, dist * zoom, size)
                families[-1].append(np.r_[K[0, 0], geom.rot_vector(R), t, corner.OFFSET0])
    return [planar] + families


def fit_clicks(marks, size):
    """Best camera for the clicks over both mirror-image corners: (rms, mirror, x), or None."""
    crossings = line_crossings(marks["line"] + marks["gline"])
    if len(marks["pt"]) + len(marks["gpt"]) + len(crossings) < 5:
        return None
    fits = []
    for mirror in (False, True):
        fun = lambda x: residuals(x, size, marks, mirror)
        # The best 2 of each family: the best few overall can all be copies of one wrong guess.
        starts = [x for family in starting_cameras(marks, crossings, size, mirror)
                  for x in sorted(family, key=lambda x: np.sum(fun(x) ** 2))[:2]]
        for x0 in starts:
            x, r = geom.lm(x0, fun, 20)
            # Impostors fit just as well: a camera reflected through the ground, or one facing away.
            height = (-geom.rotation(x[1:4]).T @ x[4:7])[2]
            if height > 0 and x[6] > 0 and x[0] > 0:
                fits.append((r @ r, mirror, x))
    done = []
    for _, mirror, x in sorted(fits, key=lambda f: f[0])[:4]:            # finish only the promising ones
        x, r = geom.lm(x, lambda x: residuals(x, size, marks, mirror))
        done.append((np.sqrt(np.mean(r ** 2)), mirror, x))
    return min(done, key=lambda f: f[0]) if done else None


# ---- paint fit -------------------------------------------------------------------------------

def paint_points(offset, mirror):
    """Points every 5 cm along both edges of every painted stripe near the corner."""
    h = 2 * corner.IN   # half width of a 4 in line
    S = [((-10 * corner.YD, 0, 0), (corner.REACH * corner.YD, 0, 0)),                        # sideline inner edge
         ((0, 0, 0), (0, 15, 0)), ((-corner.GL_W, 0, 0), (-corner.GL_W, 15, 0))]   # goal line edges
    shift, gap = offset
    for k in range(1, corner.REACH):
        far = 15 if k % 5 == 0 else gap + corner.MARK_LEN
        S += [((k * corner.YD + d, gap, 0), (k * corner.YD + d, far, 0)) for d in (shift - h, shift + h)]
        # the ends too: with the long sides alone, a model drawn too small still lies on paint and costs nothing
        S += [((k * corner.YD + shift - h, y, 0), (k * corner.YD + shift + h, y, 0)) for y in ((gap,) if k % 5 == 0 else (gap, far))]
    pts = [np.linspace(p, q, max(4, int(np.linalg.norm(np.subtract(q, p)) / 0.05))) for p, q in S]
    return np.concatenate(pts) @ world_flip(mirror)


def edge_distance(img, masks=MASKS):
    """Distance (px) from every pixel to the nearest image edge, with TV graphics blanked."""
    e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0), 40, 120)
    H, W = e.shape
    for x0, y0, x1, y1 in masks:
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


def readable(P, X, size, masks=MASKS):
    """Which points land where paint can be looked up. Near the frame's border or a blanked graphic there is no edge to
    find, and a penalty there would push the model back into view, shrinking it."""
    uv, ok = geom.project(P, X)[0] / size, geom.visible(P, X, size)
    m = 2 * TRUNC / np.array(size)
    for x0, y0, x1, y1 in masks:
        ok &= ((uv < [x0, y0] - m) | (uv > [x1, y1] + m)).any(1)
    return ok & (uv > m).all(1) & (uv < 1 - m).all(1)


def snap_to_paint(x, size, marks, mirror, img, masks=MASKS):
    """Pull the painted edges of the model onto the real paint. Returns x, points used, median px off.

    Clicks stay in, down-weighted, so the fit can't slide to the wrong yard line. The offset stays at
    the click fit: the short ticks beside the sideline would snap onto the sideline's edge.
    """
    D, offset = edge_distance(img, masks), x[7:]
    X = paint_points(offset, mirror)

    def off(x):
        return sample(D, geom.project(camera(x, size), X)[0])

    def near(x):
        return readable(camera(x, size), X, size, masks) & (off(x) < TRUNC)

    for _ in range(3):   # re-pick which model points are near paint as the fit improves
        keep = near(x)
        pose, _ = geom.lm(x[:7], lambda p: np.r_[residuals(np.r_[p, offset], size, marks, mirror) / CLICK_SIGMA,
                                                 off(p)[keep]])
        x = np.r_[pose, offset]
    d = off(x)[near(x)]
    return x, len(d), float(np.median(d)) if len(d) else np.nan


def share(fits, marks, sizes, videos):
    """Refit every camera at once with one yard-mark offset for the field and one place per mounted camera."""
    center = lambda x: -geom.rotation(x[1:4]).T @ x[4:7]
    groups = [[i for i, v in enumerate(videos) if v == name] for name in dict.fromkeys(videos)]
    groups = [g for g in groups if min(np.linalg.norm(center(fits[i][2])) for i in g) > MOUNTED]
    cam = lambda v, i: np.r_[v[7 * i:7 * i + 7], v[-2:]]

    def fun(v):
        r = [residuals(cam(v, i), sizes[i], m, fits[i][1]) for i, m in enumerate(marks)]
        for g in groups:
            C = np.array([center(cam(v, i)) for i in g])
            r.append(((C - C.mean(0)) * CLICK_SIGMA / 0.05).ravel())
        return np.concatenate(r)

    start = np.r_[np.concatenate([x[:7] for _, _, x in fits]), np.median([x[7:] for _, _, x in fits], 0)]
    r = least_squares(fun, start, x_scale="jac", loss="soft_l1", max_nfev=300)
    return [cam(r.x, i) for i in range(len(fits))]


def solve(many, imgs=None, masks=None):
    """Clicks of every calibrated frame (and the frames, if given) -> [(calibration dict, per-mark errors)]."""
    sizes, marks, fits = [tuple(c["size"]) for c in many], [read_marks(c["points"], c.get("place")) for c in many], []
    for clicks, size, m in zip(many, sizes, marks):
        fits.append(fit_clicks(m, size))
        if fits[-1] is None:
            raise SystemExit(f"{clicks['video']} f{clicks['frame']}: no consistent camera. "
                             "Needs 5+ points or line crossings; recheck the clicks")
    out = []
    for i, (clicks, size, m, x) in enumerate(zip(many, sizes, marks, share(fits, marks, sizes, [c["video"] for c in many]))):
        mirror, paint_pts, paint_px = fits[i][1], 0, None
        if imgs is not None:
            x, paint_pts, paint_px = snap_to_paint(x, size, m, mirror, imgs[i], masks[i] if masks else MASKS)
        r = residuals(x, size, m, mirror)
        rms = np.sqrt(np.mean(r[:-6 if m["place"] else -3] ** 2))      # the last ones are priors, not marks
        if rms > MAX_RMS:
            raise SystemExit(f"{clicks['video']} f{clicks['frame']}: best fit is {rms:.1f} px RMS; recheck the clicks")
        out.append((dict(video=clicks["video"], frame=clicks["frame"], size=list(size), points=clicks["points"], place=clicks.get("place"),
                         K=geom.K_of(x[0], size).tolist(), R=geom.rotation(x[1:4]).tolist(), t=x[4:7].tolist(),
                         mirror=mirror, rms=rms, offset=x[7:].tolist(), paint_pts=paint_pts, paint_px=paint_px),
                    per_mark_error(r, m)))
    return out


def pose_of(cal):
    """K, R, t of a saved calibration as arrays."""
    return tuple(np.array(cal[k]) for k in "KRt")


def center_of(cal):
    """Camera position in corner coordinates."""
    _, R, t = pose_of(cal)
    return -R.T @ t @ world_flip(cal["mirror"])


def draw(img, P, mirror, offset, col=(0, 255, 255)):
    """Draw the corner on an image enlarged 2x. Project the corner's line segments (sampled, so lines behind the camera are skipped)."""
    for p, q in corner.segments(offset):
        X = np.linspace(p, q, 60) @ world_flip(mirror)
        uv, d = geom.project(P, X)
        for a, b, ok in zip(uv[:-1], uv[1:], (d[:-1] > 0) & (d[1:] > 0)):
            if ok and np.all(np.abs(np.r_[a, b]) < 1e4):
                cv2.line(img, tuple(np.round(a * 2).astype(int)), tuple(np.round(b * 2).astype(int)), col, 1, cv2.LINE_AA)


def main(paths):
    mirrors = []
    many = [video.read_json(path) for path in paths]
    masks = [settings(c["video"]) for c in many]
    frames = [video.read_frame(c["video"], c["frame"]) for c in many]
    for path, clicks, frame, (cal, per) in zip(paths, many, frames, solve(many, frames, masks)):
        K, R, t = pose_of(cal)
        C = center_of(cal)
        print(f"\n{path}\n  {len(per)} marks, reprojection {cal['rms']:.2f} px RMS, focal {K[0, 0]:.0f} px "
              f"({np.degrees(2 * np.arctan(cal['size'][0] / 2 / K[0, 0])):.1f} deg wide), "
              f"{'mirror' if cal['mirror'] else 'normal'} corner")
        print(f"  camera at {C[0]:+.1f} m downfield, {C[1]:+.1f} m from sideline, {C[2]:.1f} m high; "
              f"{np.linalg.norm(C):.1f} m from the pylon")
        print(f"  paint fit: {cal['paint_pts']} model edge points on real paint, median {cal['paint_px']:.2f} px off "
              f"(clicks now {cal['rms']:.2f} px RMS from the refined model)")
        print(f"  yard marks start {100 * cal['offset'][0]:+.0f} cm from their rulebook place and {100 * cal['offset'][1]:.0f} cm off the sideline")
        for name, px in sorted(per, key=lambda e: -e[1]):
            print(f"    {px:5.2f} px  {name}")
        img = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        draw(img, geom.P_of(K, R, t), cal["mirror"], cal["offset"])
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
