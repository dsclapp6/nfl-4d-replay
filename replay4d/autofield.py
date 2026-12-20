"""Find the camera of a shot from a few handles a person drags onto the picture.

The website uses this instead of click.py's many exact marks. The handles are the top and bottom of the pylon, any
spot along the goal line, any spot along the sideline and, if one is in view, a yard mark with its number.
A pylon is 18 in tall and the lines meet at a right angle, so these fix where the camera looks from. How far away
it stands is the weak point: a distant camera zoomed in looks almost like a near one. So a few distances are
tried, each is pulled onto the real paint, and the one whose field matches the picture best wins.
"""
import cv2
import numpy as np
from replay4d import calib, corner, geom

DIST = (8, 35, 110)  # m: distances to start from
SIDE = 0.06          # m: a paint edge is checked this far to each side


def pylons(img, most=4):
    """Upright orange blobs: [(top, bottom)] in px, the most pylon-like first."""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] >= 3) & (h[..., 0] <= 17) & (h[..., 1] > 130) & (h[..., 2] > 130)).astype(np.uint8)
    H, W = m.shape
    for x0, y0, x1, y1 in calib.MASKS:
        m[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, t, area = stats[i]
        if area < 12 or t < 6 or not 1.6 < t / w < 8:
            continue
        full = area / (w * t)
        if full < 0.55 or x < 2 or y < 2 or x + w > W - 2 or y + t > H - 2:
            continue
        v, u = np.nonzero(lab == i)
        ends = [np.array([u[v <= y + 0.15 * t].mean(), y - 0.5]), np.array([u[v >= y + 0.85 * t - 1].mean(), y + t - 0.5])]
        out.append((full * np.sqrt(area) , *ends))
    return [(a, b) for _, a, b in sorted(out, key=lambda o: -o[0])[:most]]


def edge_pairs(offset=corner.OFFSET0):
    """Points just inside and just outside every painted edge near the corner, with their weight."""
    white, dark = [], []
    def edge(p, q, side):
        n = max(4, int(np.linalg.norm(np.subtract(q, p)) / 0.25))
        line = np.linspace(p, q, n)
        white.append(np.c_[line + np.multiply(side, SIDE), np.zeros(n)])
        dark.append(np.c_[line - np.multiply(side, SIDE), np.zeros(n)])
    h, YD, (shift, gap) = 2 * corner.IN, corner.YD, offset
    edge((-9 * YD, 0), (20 * YD, 0), (0, -1))
    edge((0, 0.1), (0, 14), (-1, 0)); edge((-corner.GL_W, 0.1), (-corner.GL_W, 14), (1, 0))
    for k in range(1, 21):
        far = 14 if k % 5 == 0 else gap + corner.MARK_LEN
        for d in (-1, 1):
            edge((k * YD + shift + d * h, gap), (k * YD + shift + d * h, far), (-d * 0.7, 0))
    return np.concatenate(white), np.concatenate(dark)


def level_cameras(top, bottom, size, az, el, dist, mirror):
    """Cameras (P, [focal, center], R) that show the pylon exactly there, held level."""
    away = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], 1)
    base = np.array([-corner.PYLON / 2, (1 if mirror else -1) * corner.PYLON / 2, 0])
    C = base + away * dist[:, None] + [0, 0, corner.PYLON_H / 2]
    f = np.linalg.norm(np.subtract(top, bottom)) * dist / (corner.PYLON_H * np.cos(el) + corner.PYLON * np.sin(el))
    mid = (np.add(top, bottom) / 2 - np.array(size) / 2)
    ray = np.stack([np.full(len(f), mid[0]) / f, np.full(len(f), mid[1]) / f, np.ones(len(f))], 1)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    rho, phi = np.hypot(ray[:, 1], ray[:, 2]), np.arctan2(ray[:, 1], ray[:, 2])
    pitch = np.arcsin(np.clip(away[:, 2] / rho, -1, 1)) - phi                      # how far the camera looks down
    s, c = np.sin(pitch), np.cos(pitch)
    flat = np.stack([ray[:, 0], c * ray[:, 2] - s * ray[:, 1]], 1)                 # right, forward on the ground
    head = np.arctan2(-away[:, 1], -away[:, 0]) + np.arctan2(flat[:, 0], flat[:, 1])
    fwd = np.stack([np.cos(head), np.sin(head)], 1)
    right = np.stack([fwd[:, 1], -fwd[:, 0], 0 * f], 1)
    z = np.c_[fwd * c[:, None], -s]
    y = np.c_[-fwd * s[:, None], -c]
    R = np.stack([right, y, z], 1)
    K = np.zeros((len(f), 3, 3))
    K[:, 0, 0] = K[:, 1, 1] = f; K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = size[0] / 2, size[1] / 2, 1
    P = K @ np.concatenate([R, -np.einsum("nij,nj->ni", R, C)[..., None]], 2)
    return P, np.c_[f, C], R


def paint_edges(img, most=500):
    """Pixels on the border between white paint and grass: (n,2)."""
    blur = cv2.GaussianBlur(img, (0, 0), 0.8)
    h = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    light = blur.min(2).astype(np.float32)
    edge = cv2.Canny(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY), 40, 110) > 0
    gx, gy = cv2.Sobel(light, cv2.CV_32F, 1, 0), cv2.Sobel(light, cv2.CV_32F, 0, 1)
    v, u = np.nonzero(edge)
    H, W = edge.shape
    g = np.stack([gx[v, u], gy[v, u]], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    at = lambda d: (np.clip(np.round(v + d * g[:, 1]), 0, H - 1).astype(int), np.clip(np.round(u + d * g[:, 0]), 0, W - 1).astype(int))
    bright, grass = at(2.5), at(-2.5)
    ok = (h[..., 1][bright] < 90) & (h[..., 2][bright] > 110) & (light[bright] - light[grass] > 25)
    ok &= (h[..., 0][grass] > 28) & (h[..., 0][grass] < 95) & (h[..., 1][grass] > 45)
    for x0, y0, x1, y1 in calib.MASKS:
        ok &= ~((u >= x0 * W) & (u <= x1 * W) & (v >= y0 * H) & (v <= y1 * H))
    uv = np.c_[u, v][ok].astype(float)
    return uv[np.random.default_rng(0).permutation(len(uv))[:most]]


def explained(uv, P, mirror, offset=corner.OFFSET0, near=3.0):
    """Share of the real paint edges that lie on an edge of the field, per camera."""
    side = -1.0 if mirror else 1.0
    H = P[:, :, [0, 1, 3]] * [1, side, 1]
    g = np.einsum("nij,mj->nmi", np.linalg.inv(H), np.c_[uv, np.ones(len(uv))])
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = g[..., 0] / g[..., 2], g[..., 1] / g[..., 2]
        x, y = np.nan_to_num(x, nan=1e3, posinf=1e3, neginf=-1e3), np.nan_to_num(y, nan=1e3, posinf=1e3, neginf=-1e3)
        YD, h, (shift, gap) = corner.YD, 2 * corner.IN, offset
        k = np.clip(np.round((x - shift) / YD), 1, 30)
        k5 = np.maximum(5, 5 * np.round((x - shift) / YD / 5))
        stripe = lambda k: k * YD + shift + np.where(x > k * YD + shift, h, -h)
        goal = np.where(x > -corner.GL_W / 2, 0, -corner.GL_W)
        tries = [(x, 0 * y, (x > -9 * YD)), (goal, y, y > -0.1), (stripe(k), np.clip(y, gap, gap + corner.MARK_LEN), x > 0.4),
                 (stripe(k5), y, (y > gap) & (x > 3)), (x, 0 * y - corner.BORDER, x > -12 * YD)]
        best = np.full(x.shape, 1e3)
        for a, b, ok in tries:
            q = np.einsum("nij,nmj->nmi", H, np.stack([a, b, np.ones_like(a)], -1))
            d = np.hypot(q[..., 0] / q[..., 2] - uv[:, 0], q[..., 1] / q[..., 2] - uv[:, 1])
            best = np.minimum(best, np.where(ok & (q[..., 2] > 0), np.nan_to_num(d, nan=1e3), 1e3))
    return (best < near).mean(1)


def contrast(light, P, white, dark):
    """How well the paint matches, per camera: mean brightness step across the edges in view (-1 to 1)."""
    H, W = light.shape
    def look(X):
        q = np.einsum("nij,mj->nmi", P, np.c_[X, np.ones(len(X))])
        z = np.where(q[..., 2] > 0.1, q[..., 2], np.nan)
        u, v = q[..., 0] / z, q[..., 1] / z
        ok = (u > 3) & (v > 3) & (u < W - 4) & (v < H - 4)
        for x0, y0, x1, y1 in calib.MASKS:
            ok &= ~((u >= x0 * W) & (u <= x1 * W) & (v >= y0 * H) & (v <= y1 * H))
        return light[np.where(ok, v, 0).astype(int), np.where(ok, u, 0).astype(int)], ok, u, v
    a, ok1, u1, v1 = look(white)
    b, ok2, u2, v2 = look(dark)
    far = np.hypot(np.nan_to_num(u1 - u2), np.nan_to_num(v1 - v2))
    w = (ok1 & ok2) * np.clip(far / 3, 0, 1)                                       # an edge too thin to see says little
    step = np.clip((a - b) / 45, -1, 1)
    return (w * step).sum(1) / (w.sum(1) + 12), w.sum(1)


def turf_top(img):
    """Up to three spots on the far end of the grass, (n, 2) px. The horizon cannot be below them."""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    green = ((h > 28) & (h < 95) & (s > 45) & (v > 35)).astype(np.uint8)
    for x0, y0, x1, y1 in calib.MASKS:
        H, W = green.shape
        green[int(y0 * H):int(np.ceil(y1 * H)), int(x0 * W):int(np.ceil(x1 * W))] = 0
    green = cv2.morphologyEx(cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((9, 9)))
    _, label, stats, _ = cv2.connectedComponentsWithStats(green)
    on, out = np.isin(label, 1 + np.flatnonzero(stats[1:, 4] > 0.01 * green.size)), []       # players cut the grass into pieces
    for part in np.array_split(np.arange(on.shape[1]), 3):
        cols = part[on[:, part].any(0)]
        if len(cols) > len(part) / 3:                                    # the 40th percentile: a green shirt may stick up in a few columns
            out.append((part.mean(), np.percentile(on[:, cols].argmax(0), 40)))
    return np.array(out).reshape(-1, 2)


def residuals(x, handles, size, mirror, prior):
    """px: the pylon's two ends, the goal line, sideline and yard mark handles, how far the ground pokes over the horizon, then loose pulls to a level camera at a given distance."""
    F, (f, rvec, t) = calib.world_flip(mirror), (x[0], x[1:4], x[4:7])
    R = geom.rotation(rvec)
    P = geom.P_of(geom.K_of(f, size), R, t)
    p = corner.PYLON / 2
    k = handles.get("yards", 1) * corner.YD
    q = geom.project(P, np.array([[-p, -p, corner.PYLON_H], [-p, -p, 0], [0, 0, 0], [0, 3, 0], [3, 0, 0], [k, 0, 0], [k, 1, 0]]) @ F)[0]
    def off(a, uv, b=q[2]):                                                        # px from the line through a and b
        (dx, dy), (ex, ey) = a - b, uv - b
        return (dx * ey - dy * ex) / max(np.hypot(dx, dy), 1e-6)
    r = [*(q[0] - handles["top"]), *(q[1] - handles["bottom"]), off(q[3], handles["goal"]), off(q[4], handles["side"]),
         off(q[6], handles["yard"], q[5]) if "yard" in handles else 0.0]
    level = np.cross(P[:, 0], P[:, 1])                                             # the horizon: a handle above it is no spot on the ground
    level *= np.sign(level @ [*q[2], 1]) / max(np.hypot(*level[:2]), 1e-9)
    ground = np.array([handles["goal"], handles["side"], *handles.get("turf", [])])
    r.append(max(0.0, np.max(3 - np.c_[ground, np.ones(len(ground))] @ level)))
    return np.array(r + [40 * R[0, 2], np.log(np.linalg.norm(t) / prior)])


def fit(handles, size, dist):
    """Cameras that show the four handles from about `dist` m away: [(misfit px, mirror, x)], best first."""
    h = {k: np.asarray(v, float) for k, v in handles.items()}
    turn = lambda a: np.angle(np.exp(1j * a))
    base, out = h["bottom"], []
    want = [np.arctan2(*(h[k] - base)[::-1]) for k in ("goal", "side")]
    az, el = (a.ravel() for a in np.meshgrid(np.radians(np.arange(0, 360, 6)), np.radians([1, 4, 8, 15, 25, 40, 60])))
    for mirror in (False, True):
        P, par, R = level_cameras(h["top"], base, size, az, el, np.full(len(az), float(dist)), mirror)
        q = np.einsum("nij,mj->nmi", P, np.c_[np.array([[0, 0, 0], [0, 0.5, 0], [0.5, 0, 0]]) @ calib.world_flip(mirror), np.ones(3)])
        q = q[..., :2] / q[..., 2:]
        miss = sum(turn(np.arctan2(*(q[:, i] - q[:, 0]).T[::-1]) - w) ** 2 for i, w in zip((1, 2), want))
        for k in np.argsort(miss)[:3]:
            x0 = np.r_[par[k, 0], geom.rot_vector(R[k]), -R[k] @ par[k, 1:]]
            x, r = geom.lm(x0, lambda x: residuals(x, h, size, mirror, dist), 25)
            if (-geom.rotation(x[1:4]).T @ x[4:7])[2] > 0 and x[0] > 0 and x[6] > 0:
                # the handles say which way the lines run, not only where they lie
                q = geom.project(geom.P_of(geom.K_of(x[0], size), geom.rotation(x[1:4]), x[4:7]),
                                 np.array([[0, 0, 0], [0, 0.5, 0], [0.5, 0, 0]]) @ calib.world_flip(mirror))[0]
                if all((q[i] - q[0]) @ (h[n] - base) > 0 for i, n in ((1, "goal"), (2, "side"))):
                    out.append((float(np.sqrt(np.mean(r[:8] ** 2))), mirror, x))
    return sorted(out, key=lambda o: o[0])


def snap(img, handles, mirror, x):
    """Pull the field onto the paint in the picture, with the handles as a leash. Returns x and the median px off."""
    size, D = img.shape[1::-1], calib.edge_distance(img)
    X, d0 = calib.paint_points(corner.OFFSET0, mirror), np.linalg.norm(x[4:7])
    for trunc in (14.0, 7.0, calib.TRUNC, calib.TRUNC):
        P = calib.camera(x, size)
        uv = geom.project(P, X)[0]
        keep = calib.readable(P, X, size)
        keep[keep] = calib.sample(D, uv[keep], trunc) < trunc
        if keep.sum() < 60:
            return x, None
        weigh = 1 / np.sqrt(max(keep.sum() / 60, 1))                     # neighbors on one line are not independent
        x, _ = geom.lm(x, lambda y: np.r_[residuals(y, handles, size, mirror, d0) / np.r_[np.full(8, calib.CLICK_SIGMA), 1, 1],
                                          weigh * calib.sample(D, geom.project(calib.camera(y, size), X[keep])[0], trunc)], 15)
    return x, float(np.median(calib.sample(D, geom.project(calib.camera(x, size), X[keep])[0])))


def place(img, handles, dists=DIST):
    """Try every distance and keep the camera whose field lies best on the paint: (score, misfit px, mirror, x)."""
    size, handles = img.shape[1::-1], handles | dict(turf=turf_top(img))
    light, uv = cv2.GaussianBlur(img, (0, 0), 1.0).min(2).astype(float), paint_edges(img)
    white, dark = edge_pairs()
    out = []
    for d in dists:
        for misfit, mirror, x in fit(handles, size, d)[:1]:
            x, _ = snap(img, handles, mirror, x)
            P, G = calib.camera(x, size)[None], calib.world_flip(mirror)
            match, _ = contrast(light, P, white @ G, dark @ G)
            share = explained(uv, P, mirror)[0] if len(uv) > 30 else 0.0
            out.append((float(share + match[0] - 0.05 * min(misfit, 10)), misfit, mirror, x))
    return sorted(out, key=lambda o: -o[0])


def rays(uv, base, size, most=2):
    """Directions (radians) in which the most paint edges run straight away from the pylon's foot."""
    d = uv - base
    far = np.hypot(*d.T)
    d, far = d[(far > 15) & (far < 0.6 * size[0])], far[(far > 15) & (far < 0.6 * size[0])]
    if len(d) < 20:
        return []
    tries = np.radians(np.arange(0, 360, 1.0))
    off = np.abs(np.outer(d[:, 0], np.sin(tries)) - np.outer(d[:, 1], np.cos(tries)))
    ahead = np.outer(d[:, 0], np.cos(tries)) + np.outer(d[:, 1], np.sin(tries)) > 0
    votes, out = ((off < 3) & ahead).sum(0).astype(float), []
    while len(out) < most and votes.max() >= 8:
        out.append(tries[votes.argmax()])
        votes[np.abs(np.angle(np.exp(1j * (tries - out[-1])))) < np.radians(12)] = 0
    return out


def propose(img):
    """Handles to start from, found without help: (score, handles), or None if nothing here looks like a pylon."""
    size, uv, best = img.shape[1::-1], paint_edges(img, 1500), None
    for top, bottom in pylons(img, 1):
        ways = rays(uv, bottom, size)
        for a in ways:
            for b in ways:
                if a == b:
                    continue
                at = lambda w: bottom + 0.25 * size[0] * np.array([np.cos(w), np.sin(w)])
                h = dict(top=top, bottom=bottom, goal=at(a), side=at(b))
                found = place(img, h, (35,))
                if found and (best is None or found[0][0] > best[0]):
                    best = found[0][0], h
        if best is None:
            best = -1.0, dict(top=top, bottom=bottom, goal=bottom + [0, -0.2 * size[0]], side=bottom + [0.2 * size[0], 0])
    return best
