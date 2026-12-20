"""Rebuild the ball carrier from one camera: an approximation, never a ruling.

One picture fixes where a joint is across the view, not how far away it is. Three things fill that in:
  a second network (BlazePose, see CREDITS.md) guesses which joints are nearer and which farther,
  bones have fixed lengths, so a limb that looks short must point toward or away from the camera,
  a running or lying player touches the ground, and the camera is known, so that gives the place on the field.
The network can mistake the front of a body for its back. Seen flat, a body and its front-to-back mirror image with
left and right swapped look the same, so if its left is the other network's right, its depths are turned around.
"""
import cv2
import numpy as np
import scipy.sparse as sp
from replay4d import body, people, sync
from replay4d.body import N, STEP
from replay4d.people import GOOD, J, JOINTS

BLAZE = {"nose": 0, "ear_l": 7, "ear_r": 8, "shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14, "wrist_l": 15,
         "wrist_r": 16, "hip_l": 23, "hip_r": 24, "knee_l": 25, "knee_r": 26, "ankle_l": 27, "ankle_r": 28, "heel_l": 29,
         "heel_r": 30, "toe_l": 31, "toe_r": 32}                 # where that network keeps our joints
OURS, THEIRS = np.array([J[n] for n in BLAZE]), np.array(list(BLAZE.values()))
SWAP = [list(OURS).index(body.MIRROR[j]) for j in OURS]
DEPTH_OFF = 0.12       # m: how far off a guessed depth usually is
UPRIGHT = 50           # degrees: a trunk leaning less than this belongs to someone on their feet
LOWEST = [J[n] for n in JOINTS if n.split("_")[0] in ("toe", "heel", "knee", "wrist", "elbow", "hip", "shoulder")]
FEET = [J[n] for n in ("toe_l", "toe_r", "heel_l", "heel_r")]


def guess_depth(net, img, kp, score):
    """How much farther than the hips each joint of OURS is (m), and whether the network saw the body back to front."""
    a, hips = people.body_angle(kp), (kp[J["hip_l"]] + kp[J["hip_r"]]) / 2
    seen = kp[score > GOOD] if (score > GOOD).sum() > 5 else kp
    scale = 1.25 * np.linalg.norm(seen - hips, axis=1).max() / 128
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    M = np.c_[A, hips - A @ [128, 128]]
    crop = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[..., ::-1]
    marks, _, _, _, world = net.run(None, {"input_1": crop[None].astype(np.float32) / 255})
    uv = marks.reshape(-1, 5)[THEIRS, :2] @ A.T + M[:, 2]
    z = world.reshape(-1, 3)[THEIRS, 2]
    off = lambda q: np.linalg.norm(q - kp[OURS], axis=1)[score[OURS] > GOOD].sum()
    return z - z[[SWAP[list(BLAZE).index("hip_r")], list(BLAZE).index("hip_r")]].mean(), off(uv[SWAP]) < off(uv)


def turn_around(flips, reach=4):
    """One frame can be read wrong, but nobody turns around in a few frames: take the local majority."""
    f = np.asarray(flips, float)
    return np.array([f[max(0, i - reach):i + reach + 1].mean() > 0.5 for i in range(len(f))])


def rebuild(shot, kp, score, frames, depths, flips, rate):
    """t (live frames), X (t, N, 3) and who was seen. kp, score, depths: one row per frame of `frames`; rate: slow motion."""
    clock = sync.Clock.steady(0, rate)
    t = np.arange(np.floor(clock.live(frames[0])), np.ceil(clock.live(frames[-1])) + STEP, STEP)
    w = body.weights(kp, score, shot.size)
    views = body.Views([shot], {shot.name: (frames.astype(float), kp.copy(), w)})
    P, _ = shot.camera(frames)
    z = np.where(turn_around(flips)[:, None], -depths[:, SWAP], depths)
    axis = P[:, 2, :3] / np.linalg.norm(P[:, 2, :3], axis=1, keepdims=True)
    eye = -np.linalg.solve(P[:, :, :3], P[:, :, 3:])[..., 0]
    ray = np.linalg.solve(P[:, :, :3], np.concatenate([kp, np.ones((*kp.shape[:2], 1))], 2).transpose(0, 2, 1)).transpose(0, 2, 1)
    ray /= np.einsum("nij,nj->ni", ray, axis)[..., None]                                     # one meter of depth along it
    full = np.zeros((len(frames), N))
    full[:, OURS] = z
    # a joint at height h above the ground would be this deep; the lowest joint is the one that comes out nearest
    ground = (eye[:, None, 2] - 0.05) / np.maximum(-ray[..., 2], 1e-3) - full
    ground[w == 0] = np.inf
    trunk = kp[:, J["neck"]] - kp[:, J["pelvis"]]
    up = -np.einsum("nij,j->ni", P[:, :2, :3], [0, 0, 1.0])
    lean = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(*trunk.T) - np.arctan2(*-up.T))))))
    standing = lean < UPRIGHT
    part = np.full(len(frames), FEET[0])
    for i in range(len(frames)):
        part[i] = min(FEET if standing[i] else LOWEST, key=lambda j: ground[i, j])
    deep = ground[np.arange(len(frames)), part]
    touch = np.isfinite(deep) & (deep > 0) & (standing | (np.arange(len(frames)) > 0.9 * len(frames)))
    if touch.sum() < 4:
        touch = np.isfinite(deep) & (deep > 0)
    if touch.sum() < 2:
        raise SystemExit("the player's feet are never clear enough to tell where they stand")
    deep = np.interp(frames, frames[touch], deep[touch])
    X0 = eye[:, None] + ray * (deep[:, None] + full)[..., None]
    at = clock.live(frames)
    X = np.stack([[np.interp(t, at, X0[:, j, k]) for k in range(3)] for j in range(N)], 0).transpose(2, 0, 1)
    X[..., 2] = np.maximum(X[..., 2], 0.02)

    rows, cols, vals, rhs, q = [], [], [], [], 0
    def add(k, joints, coef, target, sigma):
        nonlocal q
        for j, c in zip(joints, coef):
            rows.extend([q] * 3); cols.extend(3 * (k * N + j) + np.arange(3)); vals.extend(np.asarray(c) / sigma)
        rhs.append(target / sigma); q += 1
    soft = np.sqrt(rate)                                                                     # slow motion repeats itself
    for i, k in enumerate(np.clip(np.round((at - t[0]) / STEP).astype(int), 0, len(t) - 1)):
        for j, d in zip(OURS, z[i]):
            if w[i, j] > 0 and j not in (J["hip_l"], J["hip_r"]):
                add(k, (j, J["hip_l"], J["hip_r"]), (axis[i], -axis[i] / 2, -axis[i] / 2), d, DEPTH_OFF * soft)
        if touch[i]:
            add(k, (part[i],), ((0, 0, 1),), 0.05, 0.05 * soft)
    E = sp.csr_matrix((vals, (rows, cols)), (q, len(t) * N * 3))
    X = body.solve(views, {shot.name: clock}, t, N, True, X=X, rounds=15, extra=(E, np.array(rhs)))
    return t, X, body.count_seen(views, {shot.name: clock}, t, X)


def ball_at_hand(shot, t, X, clock, frames, uv):
    """The ball on its sight line, as deep as the nearer hand. Returns B (t,3) and whether it was seen."""
    f = clock.frame(t)
    ok = (f >= frames[0] - 0.5) & (f <= frames[-1] + 0.5)
    at = np.stack([np.interp(f, frames, uv[:, k]) for k in (0, 1)], 1)
    P, _ = shot.camera(f)
    eye = -np.linalg.solve(P[:, :, :3], P[:, :, 3:])[..., 0]
    ray = np.linalg.solve(P[:, :, :3], np.c_[at, np.ones(len(at))][..., None])[..., 0]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    hands = X[:, [J["wrist_l"], J["wrist_r"]]]
    along = np.einsum("nhk,nk->nh", hands - eye[:, None], ray)
    spot = eye[:, None] + along[..., None] * ray[:, None]
    miss = np.linalg.norm(spot - hands, axis=2)
    hand = np.argmin(miss[ok].sum(0)) if ok.any() else 0
    B = spot[:, hand].copy()
    for k in range(3):
        B[:, k] = np.interp(t, t[ok], B[ok, k]) if ok.any() else X[:, J["wrist_l"], k]
    return B, ok
