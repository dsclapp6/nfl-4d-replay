"""Reading frames, settings and saved results. Video paths are relative to the folder you run from (the repo root)."""
import json
import shutil
import subprocess
import zipfile
import cv2
import numpy as np
from replay4d import corner


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except OSError as e:
        raise SystemExit(f"cannot open {path}: {e.strerror}")
    except ValueError as e:
        raise SystemExit(f"{path} is damaged or is not a JSON file: {e}")


def read_play(path):
    play = read_json(path)
    shots = play.get("shots") if isinstance(play, dict) else None
    if not isinstance(shots, dict) or len(shots) < 2 or not all(isinstance(s, dict) for s in shots.values()) or not play.get("title"):
        raise SystemExit(f"{path} needs a title and at least two shots; the README shows an example")
    corner.use(play.get("field"))
    return play


def read_arrays(path):
    try:
        with np.load(path) as f:
            return dict(f)
    except OSError as e:
        raise SystemExit(f"cannot open {path}: {e.strerror or e}")
    except (ValueError, EOFError, zipfile.BadZipFile):
        raise SystemExit(f"{path} is damaged; delete it and run the step that makes it again")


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


def for_browsers(source, target):
    """Copy a clip, re-encoded if browsers could not play it, with whole frames often enough to scrub through."""
    if int(cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little") in (b"h264", b"avc1"):
        return shutil.copy(source, target)
    import imageio_ffmpeg                          # only needed for a play of your own
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source), "-an", "-c:v", "libx264", "-crf", "20",
                    "-g", "10", "-pix_fmt", "yuv420p", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart", str(target)], check=True)


def fps(path):
    return cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0
