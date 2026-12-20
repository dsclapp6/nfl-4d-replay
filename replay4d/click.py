"""Click known field marks on one frame of a shot. Opens a window, so run it from a desktop terminal:

    python -m replay4d.click footage/my-play/shot_003.mp4 --frame 118

Left: the frame (2x). Right: top-down map of the goal-line corner with the mark to click next in
red, and an 8x magnifier under the mouse. Points (pylon corners, yard-mark ends): click exactly.
Lines: click 2 points anywhere along that painted edge, far apart.

Keys:  n = not visible/skip   b = back one mark   , . = previous/next frame   s = save   q = quit

Saves <shot>.f<frame>.clicks.json next to the video.
"""
import argparse
import json
import os
import cv2
import numpy as np
from replay4d import corner, video

S, MAG, MAG_R = 2, 8, 20          # display scale, magnifier zoom, magnifier radius (source px)
MAP_W, MAP_H = 420, 380
MX, MY = (-3.0, 5.5), (-2.0, 3.0)  # map extent (m)


def to_map(p):
    u = (p[0] - MX[0]) / (MX[1] - MX[0]) * (MAP_W - 20) + 10
    v = (MY[1] - p[1]) / (MY[1] - MY[0]) * (MAP_H - 60) + 50
    return int(np.clip(u, 5, MAP_W - 5)), int(np.clip(v, 5, MAP_H - 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    frames = video.read_all(a.video)
    H, W = frames[0].shape[:2]
    marks = corner.landmarks()
    st = dict(frame=min(a.frame, len(frames) - 1), i=0, pts={}, mouse=(W // 2, H // 2))

    def on_mouse(ev, x, y, *_):
        if x >= W * S:
            return
        st["mouse"] = (x / S, y / S)
        if ev == cv2.EVENT_LBUTTONDOWN and st["i"] < len(marks):
            name, kind, _ = marks[st["i"]]
            st["pts"].setdefault(name, []).append([x / S, y / S])
            if len(st["pts"][name]) == (2 if kind == "line" else 1):
                st["i"] += 1

    def on_frame(v):
        if v != st["frame"] and st["pts"]:
            print("frame changed: clicks cleared (all clicks must be on one frame)")
            st["pts"].clear(); st["i"] = 0
        st["frame"] = v

    cv2.namedWindow("click")
    cv2.setMouseCallback("click", on_mouse)
    cv2.createTrackbar("frame", "click", st["frame"], len(frames) - 1, on_frame)
    while True:
        f = frames[st["frame"]]
        img = cv2.resize(f, (W * S, H * S), interpolation=cv2.INTER_CUBIC)
        for k, (name, kind, _) in enumerate(marks):
            for u, v in (np.array(st["pts"].get(name, [])) * S).astype(int):
                cv2.drawMarker(img, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
                cv2.putText(img, str(k), (u + 5, v - 5), 0, 0.45, (0, 255, 0), 1)
            if kind == "line" and len(st["pts"].get(name, [])) == 2:
                p0, p1 = (np.array(st["pts"][name]) * S).astype(int)
                cv2.line(img, tuple(p0), tuple(p1), (0, 255, 0), 1)

        panel = np.full((H * S, MAP_W, 3), 30, np.uint8)
        for p, q in corner.segments():
            cv2.line(panel, to_map(p), to_map(q), (200, 200, 200), 1)
        cv2.putText(panel, "end zone <-  goal line  -> field", (10, 20), 0, 0.45, (200, 200, 200), 1)
        cv2.putText(panel, "sideline (out of bounds below)", (10, 38), 0, 0.45, (200, 200, 200), 1)
        def mark_on_map(kind, d, col, big):
            if kind == "line":   # extend the line across the map
                a, b = d[0], d[1]
                cv2.line(panel, to_map(a - 20 * (b - a)), to_map(a + 20 * (b - a)), col, 3 if big else 1)
            else:
                p = d + [0, corner.OFFSET0[1], 0] if kind == "gpt" else d
                cv2.circle(panel, to_map(p), 9 if big else 3, col, 2 if big else -1)

        for name, kind, d in marks:
            if name in st["pts"]:
                mark_on_map(kind, d, (0, 255, 0), False)
        if st["i"] < len(marks):
            name, kind, d = marks[st["i"]]
            mark_on_map(kind, d, (0, 0, 255), True)
            msg = f"{st['i']}: {name}" + (f" ({len(st['pts'].get(name, []))}/2 clicks)" if kind == "line" else "")
        else:
            msg = "all marks done - press s to save"
        cv2.putText(panel, msg[:48], (10, MAP_H + 5), 0, 0.45, (0, 0, 255), 1)
        cv2.putText(panel, msg[48:], (10, MAP_H + 22), 0, 0.45, (0, 0, 255), 1)
        cv2.putText(panel, f"frame {st['frame']}   clicked {len(st['pts'])}", (10, MAP_H + 45), 0, 0.45, (255, 255, 255), 1)

        mx, my = st["mouse"]
        M = np.float32([[MAG, 0, MAG_R * MAG - mx * MAG], [0, MAG, MAG_R * MAG - my * MAG]])
        mag = cv2.warpAffine(f, M, (2 * MAG_R * MAG, 2 * MAG_R * MAG), flags=cv2.INTER_CUBIC)
        c = MAG_R * MAG
        cv2.line(mag, (c - 12, c), (c + 12, c), (0, 0, 255), 1); cv2.line(mag, (c, c - 12), (c, c + 12), (0, 0, 255), 1)
        y0 = MAP_H + 60
        h = min(mag.shape[0], H * S - y0)
        panel[y0:y0 + h, :mag.shape[1]] = mag[:h, :MAP_W]
        cv2.imshow("click", np.hstack([img, panel]))

        k = cv2.waitKey(20) & 0xFF
        if k == ord("q") or k == 27:
            break
        cur = marks[st["i"]][0] if st["i"] < len(marks) else None
        if k == ord("n") and cur:
            st["pts"].pop(cur, None)   # drop a half-clicked line
            st["i"] += 1
        if k == ord("b"):
            if cur in st["pts"]:
                st["pts"].pop(cur)
            elif st["i"] > 0:
                st["i"] -= 1
                st["pts"].pop(marks[st["i"]][0], None)
        if k in (ord(","), ord(".")):
            cv2.setTrackbarPos("frame", "click", int(np.clip(st["frame"] + (1 if k == ord(".") else -1), 0, len(frames) - 1)))
        if k == ord("s"):
            out = f"{os.path.splitext(a.video)[0]}.f{st['frame']}.clicks.json"
            json.dump(dict(video=a.video, frame=st["frame"], size=[W, H], points=st["pts"]), open(out, "w"), indent=1)
            print(f"saved {len(st['pts'])} points -> {out}")


if __name__ == "__main__":
    main()
