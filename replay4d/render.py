"""Render the goal-line corner from viewpoints no real camera had, using calibrated shots.

    python -m replay4d.render footage/my-play/*.calib.json

The ground is a known plane (z = 0), so each ground pixel of a virtual camera maps to exactly one
pixel in each real frame (a homography). Each virtual pixel takes its colour from the real camera
that saw that bit of ground sharpest (most source pixels per virtual pixel). That part is measured.
Anything standing up (players, the pylon) is NOT on the plane and gets smeared along the real
camera's line of sight. That smear is what 3D player reconstruction has to replace. The true pylon
is drawn as a wireframe on top.

Saves render_<view>.jpg next to the first calib file.
shortcut: the frames are from different moments of the play (one keyframe per shot, not yet synced),
which only matters for things that move.
"""
import json
import os
import sys
import cv2
import numpy as np
from replay4d import calib, geom, video

OUT = (1280, 720)
# name: camera position and aim point in corner coords (x downfield, y into field from sideline, z up)
VIEWS = {
    "overhead": ((1.5, -1.5, 10.0), (1.5, 0.8, 0.0), 900),
    "goal-line-plane": ((0.0, -7.0, 1.2), (0.0, 2.0, 0.0), 1100),   # camera standing on the plane itself
}


def plane_H(P):
    return P[:, [0, 1, 3]]      # (x, y, 1) on z = 0 -> pixel


def main(paths):
    cals = [json.load(open(p)) for p in paths]
    mirror = cals[0]["mirror"]
    F = calib.world_flip(mirror)
    srcs = []
    for c in cals:
        img = video.read_frame(c["video"], c["frame"])
        ok = np.ones(img.shape[:2], np.uint8)
        h, w = ok.shape
        for x0, y0, x1, y1 in calib.MASKS:
            ok[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
        srcs.append((geom.P_of(*calib.pose_of(c)), img, ok))

    u, v = np.meshgrid(np.arange(OUT[0]) + 0.5, np.arange(OUT[1]) + 0.5)
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
    for name, (C, tgt, f) in VIEWS.items():
        Kv, Rv, tv = geom.look_at(np.array(C) @ F, np.array(tgt) @ F, f, OUT)
        Pv = geom.P_of(Kv, Rv, tv)
        g = pix @ np.linalg.inv(plane_H(Pv)).T          # virtual pixel -> ground point (homogeneous)
        ground = g[:, :2] / g[:, 2:]
        Xg = np.c_[ground, np.zeros(len(ground))]
        sees_ground = geom.project(Pv, Xg)[1] > 0      # ray actually hits the ground in front
        best, out = np.zeros(len(pix)), np.zeros((len(pix), 3))
        for P, img, ok in srcs:
            H = plane_H(P)
            s = np.c_[ground, np.ones(len(ground))] @ H.T
            uv, depth = s[:, :2] / s[:, 2:], s[:, 2]
            hh, ww = img.shape[:2]
            inside = sees_ground & (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < ww - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < hh - 1)
            ui, vi = uv[inside, 0].astype(int), uv[inside, 1].astype(int)
            inside[inside] = ok[vi, ui] > 0
            # sharpness = source pixels per virtual pixel = |det d(uv)/d(virtual pixel)|
            G = H @ np.linalg.inv(plane_H(Pv))
            w3 = (pix @ G[2]) ** 3
            sharp = np.abs(np.linalg.det(G) / np.where(w3 == 0, np.inf, w3))
            take = inside & (sharp > best)
            m = cv2.remap(img, uv[:, 0].astype(np.float32).reshape(OUT[1], OUT[0]),
                          uv[:, 1].astype(np.float32).reshape(OUT[1], OUT[0]), cv2.INTER_LINEAR).reshape(-1, 3)
            out[take], best[take] = m[take], sharp[take]
        img = out.reshape(OUT[1], OUT[0], 3).astype(np.uint8)
        img[(best == 0).reshape(OUT[1], OUT[0])] = (60, 40, 40)   # no camera saw this ground
        calib.draw(img, Pv * [[0.5], [0.5], [1]], mirror, cals[0]["gap"], (0, 165, 255))
        out_path = os.path.join(os.path.dirname(paths[0]), f"render_{name}.jpg")
        cv2.imwrite(out_path, img)
        print(f"{name:>16}: {100 * np.mean(best > 0):.0f}% of the view covered by real footage -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
