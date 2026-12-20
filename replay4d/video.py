"""Reading frames. Video paths are relative to the folder you run from (the repo root)."""
import cv2


def read_all(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while (r := cap.read())[0]:
        frames.append(r[1])
    if not frames:
        raise SystemExit(f"cannot read any frames from {path}")
    return frames


def read_frame(path, i):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"cannot read frame {i} of {path}")
    return img


def fps(path):
    return cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0
