"""Camera geometry for the replay: field landmarks, projection, calibration, triangulation.

World frame (meters): x along the field (goal line at 0, other goal line at 91.44),
y across it (near sideline's inner edge at 0, far at 48.768), z up. Ground is z = 0.
"""
import numpy as np
import cv2

YD = 0.9144
FIELD_W = 160 / 3 * YD             # 53 1/3 yd
HASH_Y = (70 * 12 + 9) * 0.0254    # NFL hashes are 70'9" in from each sideline


def field_landmarks():
    """Yard-line x sideline/hash intersections every 5 yd, end zone to end zone (all on z = 0)."""
    xs = np.arange(-10, 111, 5) * YD
    ys = [0.0, HASH_Y, FIELD_W - HASH_Y, FIELD_W]
    return np.array([[x, y, 0.0] for x in xs for y in ys])


def K_of(f, size):
    """Pinhole intrinsics: focal length f (px), principal point at the image center."""
    return np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])


def look_at(C, target, f, size=(1920, 1080)):
    """Pinhole camera at C aimed at target. Returns K, R, t with x_cam = R X + t (x right, y down, z forward)."""
    C, target = np.asarray(C, float), np.asarray(target, float)
    fwd = (target - C) / np.linalg.norm(target - C)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    return K_of(f, size), R, -R @ C


def P_of(K, R, t):
    return K @ np.hstack([R, t.reshape(3, 1)])


def project(P, X):
    """Nx3 world points -> Nx2 pixels, and depth (positive = in front of camera)."""
    Xh = np.hstack([X, np.ones((len(X), 1))]) @ P.T
    return Xh[:, :2] / Xh[:, 2:], Xh[:, 2]


def visible(P, X, size=(1920, 1080)):
    uv, d = project(P, X)
    return (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])


def rotation(rvec):
    """Rotation vector (axis * angle) -> 3x3 matrix."""
    return cv2.Rodrigues(np.asarray(rvec, float))[0]


def rot_vector(R):
    return cv2.Rodrigues(R)[0].ravel()


def lm(x, fun, iters=100):
    """Levenberg-Marquardt least squares with a numeric Jacobian. Returns x and its residuals.

    Every solver here uses the parameter order [focal, rotation vector (3), translation (3), yard-mark offset (2)],
    or the first few of those, which is what the finite-difference steps are sized for.
    """
    r, lam, n = fun(x), 1e-3, len(x)
    steps = np.r_[1e-3 * x[0], [1e-6] * 3, [1e-5] * 5][:n]
    for _ in range(iters):
        J = np.stack([(fun(x + e * h) - r) / h for e, h in zip(np.eye(n), steps)], 1)
        A, g = J.T @ J, J.T @ r
        while True:
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            r2 = fun(x + dx)
            if r2 @ r2 < r @ r:
                x, r, lam = x + dx, r2, lam / 3
                break
            lam *= 5
            if lam > 1e10:
                return x, r
        if np.abs(dx).max() < 1e-10:
            break
    return x, r


def homography(xy, uv):
    """Plane -> image homography by normalised DLT. None if the points don't pin one down (collinear)."""
    def normalise(p):
        m = p.mean(0)
        s = np.sqrt(2) / max(np.linalg.norm(p - m, axis=1).mean(), 1e-12)
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1.0]]), (p - m) * s
    Ta, a = normalise(xy)
    Tb, b = normalise(uv)
    a = np.c_[a, np.ones(len(a))]
    O = np.zeros_like(a)
    _, sv, Vt = np.linalg.svd(np.r_[np.c_[a, O, -b[:, :1] * a], np.c_[O, a, -b[:, 1:] * a]])
    if sv[7] < 1e-6 * sv[0]:      # more than one solution
        return None
    return np.linalg.inv(Tb) @ Vt[-1].reshape(3, 3) @ Ta


def pose_from_homography(H, f, seen):
    """Camera rotation + translation from a ground-plane homography (pixels from the image center).
    H has no sign of its own; `seen`, a ground point the camera sees, must come out in front of it."""
    M = H / [[f], [f], [1]]
    M *= np.sign(M[2] @ [*seen, 1]) * 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    U, _, Vt = np.linalg.svd(np.c_[M[:, :2], np.cross(M[:, 0], M[:, 1])])             # nearest rotation
    return U @ Vt, M[:, 2]


def calibrate(world, pix, size=(1920, 1080), max_rms=5):
    """Recover focal length + pose from known field points seen in one image. Returns K, R, t, rms (px).

    The field is a plane, so one view fixes the focal length as long as the camera isn't looking
    straight down at it. Start from the ground homography, then minimise reprojection error.
    shortcut: principal point fixed at the image center and no lens distortion; wide lenses need
    at least one radial term (k1).
    """
    c = np.array(size) / 2
    flat = world[:, 2] == 0
    H = homography(world[flat, :2], pix[flat] - c) if flat.sum() >= 4 else None
    if H is None:
        raise RuntimeError("calibration failed: needs 4+ ground points that are not all on one line")
    # The homography's first two columns are f-scaled rotation columns r1, r2. r1.r2 = 0 and
    # |r1| = |r2| each give one linear equation in 1/f^2.
    (h11, h12, _), (h21, h22, _), (h31, h32, _) = H
    a = np.array([h11 * h12 + h21 * h22, h11**2 + h21**2 - h12**2 - h22**2])
    b = np.array([h31 * h32, h31**2 - h32**2])
    f0s = list(np.geomspace(0.3, 30, 24) * size[0])   # the closed form is junk for near-flat telephoto views
    if a @ b < 0:
        f0s.append(np.sqrt(-(a @ a) / (a @ b)))

    def miss(x):
        return (project(P_of(K_of(x[0], size), rotation(x[1:4]), x[4:7]), world)[0] - pix).ravel()

    starts = []
    for f0 in f0s:
        R, t = pose_from_homography(H, f0, world[flat, :2].mean(0))
        starts.append(np.r_[f0, rot_vector(R), t])
    starts.sort(key=lambda x: np.sum(miss(x) ** 2))
    x, r = min((lm(x0, miss) for x0 in starts[:2]), key=lambda fit: fit[1] @ fit[1])
    rms = np.sqrt(2 * np.mean(r ** 2))      # per point, not per coordinate
    if rms > max_rms:                       # a bad calibration must never quietly feed an in/out call
        raise RuntimeError(f"calibration failed: {rms:.1f} px reprojection error")
    return K_of(x[0], size), rotation(x[1:4]), x[4:7], rms


def triangulate(Ps, uvs, iters=10):
    """3D point from >= 2 views. Linear DLT, then Gauss-Newton on reprojection error.

    DLT: each view says "X lies on the ray through (u, v)", i.e. u*P3.X - P1.X = 0 and
    v*P3.X - P2.X = 0. Stack those rows and take the null vector (smallest singular vector).
    DLT minimises an algebraic error, so we refine on the real one: pixel distance.
    Returns X and RMS reprojection error in pixels.
    """
    A = []
    for P, (u, v) in zip(Ps, uvs):
        for r in (u * P[2] - P[0], v * P[2] - P[1]):
            A.append(r / np.linalg.norm(r))
    X = np.linalg.svd(np.array(A))[2][-1]
    X = X[:3] / X[3]
    for _ in range(iters):
        J, res = [], []
        for P, uv in zip(Ps, uvs):
            x = P @ np.append(X, 1)
            res.append(x[:2] / x[2] - uv)
            J.append((P[:2, :3] * x[2] - np.outer(x[:2], P[2, :3])) / x[2] ** 2)
        J, res = np.vstack(J), np.concatenate(res)
        X = X - np.linalg.lstsq(J, res, rcond=None)[0]
    res = np.concatenate([project(P, X[None])[0][0] - uv for P, uv in zip(Ps, uvs)])
    return X, np.sqrt(np.mean(res ** 2))
