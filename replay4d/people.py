"""Find everyone in a shot and follow their joints from frame to frame.

    python -m replay4d.people footage/my-play/shot_*.mp4 [--sheet]

Two ready-made networks do the seeing (RTMPose for joints, YOLOX for boxes; see CREDITS.md). What is
added here is the following of one person through time, and turning each crop so the body points up:
pose networks learned from standing people and fall apart on a player flying through the air sideways.

Saves <shot>.people.npz: frame, person (track id), kp (n,26,2) pixels, score (n,26) 0-1.
Joint order is Halpe-26: see JOINTS. --sheet also draws <shot>.people.jpg to check by eye.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from replay4d import video

MODELS = Path(__file__).resolve().parent.parent / "models"
JOINTS = ("nose eye_l eye_r ear_l ear_r shoulder_l shoulder_r elbow_l elbow_r wrist_l wrist_r hip_l hip_r "
          "knee_l knee_r ankle_l ankle_r head_top neck pelvis toe_l toe_r small_toe_l small_toe_r heel_l heel_r").split()
J = {n: i for i, n in enumerate(JOINTS)}
BONES = [tuple(J[n] for n in pair.split()) for pair in (
    "head_top neck,neck pelvis,neck shoulder_l,neck shoulder_r,shoulder_l elbow_l,elbow_l wrist_l,"
    "shoulder_r elbow_r,elbow_r wrist_r,pelvis hip_l,pelvis hip_r,hip_l knee_l,knee_l ankle_l,hip_r knee_r,"
    "knee_r ankle_r,ankle_l toe_l,ankle_r toe_r,ankle_l heel_l,ankle_r heel_r").split(",")]
DETECT_EVERY = 3     # frames between fresh searches for people; in between, joints are followed
MIN_BOX = 0.35       # detector confidence to start following someone
KEEP = 0.35          # mean joint score below this for LOST frames in a row = person lost
LOST = 4
GOOD = 0.3           # joint score that counts as seen


def session(name, gpu):
    import onnxruntime as ort
    path = MODELS / f"{name}.onnx"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run  python -m replay4d.get_models")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.log_severity_level = 4, 3
    want = ["CoreMLExecutionProvider", "CUDAExecutionProvider"] if gpu else []
    return ort.InferenceSession(str(path), opt, providers=[p for p in want if p in ort.get_available_providers()]
                                + ["CPUExecutionProvider"])


class Finder:
    def __init__(self, pose="rtmpose-x"):
        self.det, self.pose_net = session("yolox_m", False), session(pose, True)      # yolox fails on CoreML
        self.side = self.det.get_inputs()[0].shape[2]
        self.h, self.w = self.pose_net.get_inputs()[0].shape[2:]

    def boxes(self, img):
        """[x0, y0, x1, y1, confidence] for every person."""
        k = self.side / max(img.shape[:2])
        small = cv2.resize(img, None, fx=k, fy=k)
        pad = np.full((self.side, self.side, 3), 114, np.uint8)
        pad[:small.shape[0], :small.shape[1]] = small
        dets, labels = self.det.run(None, {"input": pad.transpose(2, 0, 1)[None].astype(np.float32)})
        d = dets[0][labels[0] == 0]
        d[:, :4] /= k
        return d[d[:, 4] > MIN_BOX]

    def pose(self, img, center, half, angle):
        """Joints of the person around `center`, whose body points `angle` radians clockwise from up.
        half: (half width, half height) of the body in its own upright frame."""
        hw, hh = np.maximum(half, 4) * 1.25
        scale = max(hw / (self.w / 2), hh / (self.h / 2))                     # image px per crop px
        c, s = np.cos(angle) * scale, np.sin(angle) * scale
        A = np.array([[c, -s], [s, c]])                                       # crop offset -> image offset
        M = np.c_[A, np.asarray(center) - A @ [self.w / 2, self.h / 2]]
        crop = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        x = (crop[..., ::-1] - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        sx, sy = self.pose_net.run(None, {"input": x.transpose(2, 0, 1)[None].astype(np.float32)})
        at = np.stack([sx[0].argmax(1), sy[0].argmax(1)], 1) / 2.0            # the net answers in half pixels
        return at @ A.T + M[:, 2], np.minimum(sx[0].max(1), sy[0].max(1)).clip(0, 1)


def body_angle(kp):
    """Which way the body points: clockwise from up, pelvis to neck."""
    d = kp[J["neck"]] - kp[J["pelvis"]]
    return np.arctan2(d[0], -d[1])


def body_box(kp, score, angle):
    """Center (image) and half size (in the body's own upright frame) of the joints that were seen."""
    R = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    q = kp[score > GOOD] if (score > GOOD).sum() > 5 else kp
    q = q @ R.T
    lo, hi = q.min(0), q.max(0)
    return R.T @ ((lo + hi) / 2), (hi - lo) / 2


def overlap(a, b):
    wh = np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])
    inter = np.prod(wh.clip(0))
    return inter / (np.prod(a[2:4] - a[:2]) + np.prod(b[2:4] - b[:2]) - inter)


def extent(kp, score):
    q = kp[score > GOOD] if (score > GOOD).sum() > 5 else kp
    return np.r_[q.min(0), q.max(0)]


def look(finder, img, box):
    """First sight of a person: the body may point any way, so try eight and keep the surest."""
    center, half = (box[:2] + box[2:4]) / 2, np.full(2, max(box[2:4] - box[:2]) / 2)
    best = max((finder.pose(img, center, half * [0.75, 1], a) for a in np.arange(8) * np.pi / 4), key=lambda r: r[1].mean())
    return refine(finder, img, *best)


def refine(finder, img, kp, score):
    a = body_angle(kp)
    return max(((kp, score), finder.pose(img, *body_box(kp, score, a), a)), key=lambda r: r[1].mean())


def follow(finder, frames, first=0):
    """Every person in every frame: rows of (frame, person id, kp, score)."""
    live, rows, next_id = [], [], 0
    for i, img in enumerate(frames, first):
        for t in live:
            guess = t["kp"] + t["vel"]
            a = body_angle(guess)
            kp, score = finder.pose(img, *body_box(guess, t["score"], a), a)
            if abs(np.angle(np.exp(1j * (body_angle(kp) - a)))) > 0.35:
                kp, score = refine(finder, img, kp, score)
            step = np.median((kp - t["kp"])[score > GOOD], 0) if (score > GOOD).any() else np.zeros(2)
            t.update(kp=kp, score=score, vel=0.5 * t["vel"] + 0.5 * step, bad=t["bad"] + 1 if score.mean() < KEEP else 0)
        if (i - first) % DETECT_EVERY == 0:
            for box in finder.boxes(img):
                if all(overlap(box[:4], extent(t["kp"], t["score"])) < 0.3 for t in live):
                    kp, score = look(finder, img, box)
                    if score.mean() > KEEP:
                        live.append(dict(id=next_id, kp=kp, score=score, vel=np.zeros(2), bad=0))
                        next_id += 1
        keep = []                                    # two tracks on one body: the older one stays
        for t in live:
            size = np.ptp(t["kp"], 0).max()
            if t["bad"] < LOST and all(np.linalg.norm(t["kp"] - o["kp"], axis=1).mean() > 0.12 * size for o in keep):
                keep.append(t)
        live = keep
        rows += [(i, t["id"], t["kp"], t["score"]) for t in live if t["bad"] == 0]
    return rows


def draw(img, kp, score, color, name=""):
    for a, b in BONES:
        if min(score[a], score[b]) > GOOD:
            cv2.line(img, tuple(np.round(kp[a]).astype(int).tolist()), tuple(np.round(kp[b]).astype(int).tolist()), color, 1, cv2.LINE_AA)
    cv2.putText(img, name, tuple(np.round(kp[J["head_top"]]).astype(int).tolist()), 0, 0.4, color, 1, cv2.LINE_AA)


def sheet(frames, rows, path, cols=4, n=16):
    tiles = []
    for i in np.linspace(0, len(frames) - 1, n).round().astype(int):
        img = cv2.resize(frames[i], None, fx=1.5, fy=1.5)
        for f, pid, kp, score in rows:
            if f == i:
                hue = np.uint8([[[pid * 47 % 180, 255, 255]]])
                draw(img, kp * 1.5, score, tuple(map(int, cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])), str(pid))
        cv2.putText(img, f"f{i}", (6, 22), 0, 0.7, (0, 255, 255), 2)
        tiles.append(img)
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, n, cols)]))


def main(args):
    finder = Finder()
    for path in [a for a in args if a != "--sheet"]:
        frames = video.read_all(path)
        rows = follow(finder, frames)
        if not rows:
            raise SystemExit(f"{path}: no people found")
        out = path.rsplit(".", 1)[0] + ".people"
        f, pid, kp, score = map(np.array, zip(*rows))
        np.savez(out + ".npz", frame=f, person=pid, kp=kp, score=score)
        if "--sheet" in args:
            sheet(frames, rows, out + ".jpg")
        ids, count = np.unique(pid, return_counts=True)
        print(f"{path}: {len(ids)} people over {len(frames)} frames, longest followed "
              + ", ".join(f"#{i} ({c})" for c, i in sorted(zip(count, ids), reverse=True)[:6]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
