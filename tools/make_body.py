"""Make web/assets/body.json, the player figure the replay page poses. Only needed to change the figure.

    python tools/make_body.py <folder for the downloads>

Takes MakeHuman's base mesh, skeleton and skin weights (CC0, see CREDITS.md), shapes a muscular adult,
merges its 163 bones into the 17 that the replay measures, thickens shoulders and torso for pads and splits the
faces into jersey, pants, socks, shoes, gloves and skin.
"""
import json
import sys
import urllib.request
from pathlib import Path
import numpy as np

SOURCE = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
FILES = {"base.obj": "3dobjs/base.obj", "default.mhskel": "rigs/default.mhskel", "default_weights.mhw": "rigs/default_weights.mhw"}
TARGETS = {"universal-male-young-maxmuscle-averageweight": 0.8, "caucasian-male-young": 0.5, "african-male-young": 0.5}
OUT = Path(__file__).resolve().parent.parent / "web" / "assets" / "body.json"

# Which of our bones each MakeHuman bone belongs to (first match on the name's start).
GROUPS = [("root", "pelvis"), ("pelvis", "pelvis"), ("spine05", "pelvis"), ("spine04", "belly"), ("spine03", "belly"),
          ("spine", "chest"), ("breast", "chest"), ("clavicle", "chest"), ("shoulder", "chest"), ("neck", "neck"),
          ("upperarm", "upperarm"), ("lowerarm", "forearm"), ("wrist", "hand"), ("finger", "hand"), ("metacarpal", "hand"),
          ("upperleg", "thigh"), ("lowerleg", "shin"), ("foot", "foot"), ("toe", "foot")]       # everything else: head
BONES = ["pelvis", "belly", "chest", "neck", "head"] + [f"{b}_{s}" for b in ("upperarm", "forearm", "hand", "thigh", "shin", "foot") for s in "lr"]
PARTS = ["skin", "jersey", "pants", "sock", "shoe", "glove"]


def our_bone(name):
    part = next((ours for start, ours in GROUPS if name.startswith(start)), "head")
    return part if part in BONES else f"{part}_{name[-1].lower()}"


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in (FILES | {f"{t}.target": f"targets/macrodetails/{t}.target" for t in TARGETS}).items():
        if not (folder / name).exists():
            urllib.request.urlretrieve(SOURCE + path, folder / name)

    verts, faces, group = [], [], ""
    for line in open(folder / "base.obj"):
        kind, *rest = line.split() or [""]
        if kind == "v":
            verts.append([float(x) for x in rest])
        elif kind == "g":
            group = rest[0]
        elif kind == "f" and group == "body":
            q = [int(p.split("/")[0]) - 1 for p in rest]
            faces += [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)]
    V = np.array(verts)
    for name, share in TARGETS.items():
        for line in open(folder / f"{name}.target"):
            if line[0] not in "#\n":
                i, *d = line.split()
                V[int(i)] += share * np.array(d, float)
    V *= 0.1                                                     # decimeters -> meters; y up, z forward

    rig = json.load(open(folder / "default.mhskel"))
    at = lambda bone, end="head": V[rig["joints"][rig["bones"][bone][end]]].mean(0)
    joints = {}
    for side, s in (("L", "l"), ("R", "r")):
        for ours, bone in dict(shoulder="upperarm01", elbow="lowerarm01", wrist="wrist", hip="upperleg01", knee="lowerleg01",
                               ankle="foot").items():
            joints[f"{ours}_{s}"] = at(f"{bone}.{side}")
        joints[f"toe_{s}"] = at(f"toe1-2.{side}", "tail")
        joints[f"finger_{s}"] = at(f"finger3-1.{side}")

    head = at("head")
    used = np.unique(faces)
    W = np.zeros((len(V), len(BONES)))
    for bone, pairs in json.load(open(folder / "default_weights.mhw"))["weights"].items():
        for i, w in pairs:
            W[i, BONES.index(our_bone(bone))] += w
    V, W = V[used], W[used]
    F = np.searchsorted(used, np.array(faces))
    joints["neck"] = (joints["shoulder_l"] + joints["shoulder_r"]) / 2
    joints["pelvis"] = (joints["hip_l"] + joints["hip_r"]) / 2
    joints["head_top"] = V[V[:, 1].argmax()] * [0, 1, 0] + head * [0, 0, 1]

    main_bone = W.argmax(1)
    part = np.zeros(len(V), int)
    along = lambda a, b: (V - joints[a]) @ (joints[b] - joints[a]) / np.sum((joints[b] - joints[a]) ** 2)
    for i, b in enumerate(main_bone):
        name, s = BONES[b].split("_")[0], BONES[b][-1]
        if name in ("chest", "belly"):
            part[i] = PARTS.index("jersey")
        elif name in ("pelvis", "thigh"):
            part[i] = PARTS.index("pants")
        elif name in ("hand", "foot"):
            part[i] = PARTS.index({"hand": "glove", "foot": "shoe"}[name])
    for s in "lr":
        arm, shin = along(f"shoulder_{s}", f"elbow_{s}"), along(f"knee_{s}", f"ankle_{s}")
        part[(main_bone == BONES.index(f"upperarm_{s}")) & (arm < 0.6)] = PARTS.index("jersey")
        part[main_bone == BONES.index(f"shin_{s}")] = PARTS.index("sock")
        part[(main_bone == BONES.index(f"shin_{s}")) & (shin < 0.12)] = PARTS.index("pants")

    edges = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, ::2]], 1), axis=0)
    def neighbors(x):                                            # average over each vertex's neighbors
        total, count = np.zeros_like(x), np.zeros(len(V))
        for p, q in (edges.T, edges.T[::-1]):
            np.add.at(total, p, x[q]); np.add.at(count, p, 1)
        return total / count.reshape(-1, *[1] * (x.ndim - 1))
    spokes = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    for side in "lr":                                            # wrap each bare foot in the outline of its slices: a shoe
        foot = np.flatnonzero((main_bone == BONES.index(f"foot_{side}")) & (V[:, 1] < joints[f"ankle_{side}"][1] - 0.01))
        shape = V[foot].copy()
        middle = np.r_[(shape[:, 0].min() + shape[:, 0].max()) / 2, (shape[:, 1].min() + joints[f"toe_{side}"][1]) / 2]
        for i, p in zip(foot, shape):
            near = shape[np.abs(shape[:, 2] - p[2]) < 0.02][:, :2] - middle
            d = p[:2] - middle
            at = np.arctan2(d[1], d[0])
            front = np.abs(np.angle(np.exp(1j * (spokes - at)))) < 1.2
            outline = (near @ np.stack([np.cos(spokes), np.sin(spokes)])).max(0)
            V[i, :2] = middle + d / np.linalg.norm(d) * (outline[front] / np.cos(spokes[front] - at)).min()
        for _ in range(12):
            V[foot] = neighbors(V)[foot]

    n = np.zeros_like(V)                                         # normals, to push pads and cloth outward
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], c)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    thick = np.array([0, 0.016, 0.010, 0.004, 0.014, 0.003])[part]
    high = np.clip((V[:, 1] - joints["shoulder_l"][1] + 0.12) / 0.12, 0, 1) * (part == 1)      # shoulder pads
    thick = thick + 0.030 * high
    for _ in range(4):                                           # soften the steps between the parts
        thick = (thick + 4 * neighbors(thick)) / 5
    V = V + n * thick[:, None]

    top = np.argsort(-W, 1)[:, :3]                               # three strongest bones per vertex
    w = np.take_along_axis(W, top, 1)
    w = np.round(255 * w / w.sum(1, keepdims=True)).astype(int)
    w[:, 0] += 255 - w.sum(1)
    face_part = part[F].min(1)
    order = np.argsort(face_part, kind="stable")
    out = dict(bones=BONES, parts=PARTS, joints={k: v.round(4).tolist() for k, v in joints.items()},
               groups=np.bincount(face_part, minlength=len(PARTS)).tolist(), faces=F[order].ravel().tolist(),
               positions=np.round(V * 1e4).astype(int).ravel().tolist(), skin=top.ravel().tolist(), weights=w.ravel().tolist())
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{OUT}: {len(V)} vertices, {len(F)} faces, {np.ptp(V[:, 1]):.2f} m tall, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))
