"""Simulate a goal-line pile: jointed bodies that collide, fall and lie on each other, and one ball.

    python tools/pile.py 3 out.npz          the play of seed 3

The physics is MuJoCo's. Each player is 14 rigid parts joined like a body, with muscles that pull toward a pose, and a push
at the hips that stands for the balance and drive a real player has. The push fades once a player goes down, and from then on
only gravity, contact and stiff limbs decide where everybody ends up. Nothing here is seen by the tracker; it is the truth.

Frame: x downfield from the goal line (the offense runs toward -x), y across, z up, meters. The offense scores at x = 0.
"""
import sys
from pathlib import Path
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from replay4d.people import JOINTS  # noqa: E402

DT, FPS = 0.002, 60
SNAP = 0.4                                         # s: everybody holds the stance until then
BALL = 0.140, 0.085                                # half length and half width of a football
HINGES = ("spine_x spine_y spine_z neck_y neck_z "
          + " ".join(f"{j}_{s}" for s in "lr" for j in ("sh_y", "sh_x", "sh_z", "elbow", "hip_y", "hip_x", "hip_z", "knee", "ankle"))).split()
H = {n: i for i, n in enumerate(HINGES)}
STRENGTH = dict(spine=600, neck=90, sh=170, elbow=120, hip=700, knee=600, ankle=220)      # N m per radian
PARTS = ("pelvis chest head".split() + [f"{p}_{s}" for s in "lr" for p in ("arm", "fore", "thigh", "shin", "foot")])


def player_xml(i, bulk):
    """One player, standing in the zero pose with the pelvis at the origin. bulk: 1 for a runner, up to 1.35 for a lineman."""
    b = bulk
    joint = lambda n, axis, lo, hi: (f'<joint name="p{i}_{n}" type="hinge" axis="{axis}" range="{lo} {hi}" damping="4" armature=".03" '
                                     f'solreflimit=".02 1"/>')
    cap = lambda a, z, r, mass, name="": f'<geom type="capsule" fromto="{a} {z}" size="{r:.3f}" mass="{mass}"/>'
    site = lambda n, p: f'<site name="p{i}_{n}" pos="{p}"/>'
    xml = f'<body name="p{i}_pelvis" pos="0 0 1"><freejoint name="p{i}_root"/>'
    xml += cap("0 -.07 0", "0 .07 0", .125 * b, 14 * b) + site("pelvis", "0 0 0")
    xml += f'<body name="p{i}_chest" pos="0 0 .12">' + joint("spine_x", "1 0 0", -30, 30) + joint("spine_y", "0 1 0", -25, 75) + joint("spine_z", "0 0 1", -40, 40)
    xml += cap("0 -.05 .10", "0 .05 .10", .125 * b, 12 * b) + cap("0 -.11 .27", "0 .11 .27", .13 * b, 18 * b)
    xml += site("neck", "0 0 .42")
    xml += f'<body name="p{i}_head" pos="0 0 .42">' + joint("neck_y", "0 1 0", -60, 45) + joint("neck_z", "0 0 1", -60, 60)
    xml += '<geom type="capsule" fromto="0 0 .02 0 0 .06" size=".055" mass="1.5"/><geom type="sphere" pos=".02 0 .17" size=".135" mass="5.5"/>'
    for n, p in dict(nose=".14 0 .13", eye_l=".115 .035 .17", eye_r=".115 -.035 .17", ear_l=".01 .08 .15", ear_r=".01 -.08 .15", head_top=".01 0 .29").items():
        xml += site(n, p)
    xml += '</body>'
    for s, y in ("l", 1), ("r", -1):
        xml += f'<body name="p{i}_arm_{s}" pos="0 {.20 * y} .36">' + joint(f"sh_y_{s}", "0 -1 0", -60, 185) + joint(f"sh_x_{s}", f"{y} 0 0", -30, 130) + joint(f"sh_z_{s}", f"0 0 {-y}", -60, 90)
        xml += site(f"shoulder_{s}", "0 0 0") + '<geom type="sphere" size="%.3f" pos="0 0 .01" mass="2"/>' % (.095 * b) + cap("0 0 -.03", "0 0 -.29", .052 * b, 2.6)
        xml += f'<body name="p{i}_fore_{s}" pos="0 0 -.31">' + joint(f"elbow_{s}", "0 -1 0", 0, 150) + site(f"elbow_{s}", "0 0 0")
        xml += cap("0 0 -.02", "0 0 -.25", .043 * b, 1.6) + site(f"wrist_{s}", "0 0 -.27") + cap("0 0 -.30", "0 0 -.40", .042, .7) + '</body></body>'
    xml += '</body>'
    for s, y in ("l", 1), ("r", -1):
        xml += f'<body name="p{i}_thigh_{s}" pos="0 {.105 * y} -.02">' + joint(f"hip_y_{s}", "0 -1 0", -25, 125) + joint(f"hip_x_{s}", f"{y} 0 0", -15, 55) + joint(f"hip_z_{s}", f"0 0 {y}", -35, 45)
        xml += site(f"hip_{s}", "0 0 0") + cap("0 0 -.06", "0 0 -.40", .082 * b, 10 * b)
        xml += f'<body name="p{i}_shin_{s}" pos="0 0 -.45">' + joint(f"knee_{s}", "0 1 0", 0, 145) + site(f"knee_{s}", "0 0 0") + cap("0 0 -.02", "0 0 -.40", .056 * b, 4)
        xml += f'<body name="p{i}_foot_{s}" pos="0 0 -.44">' + joint(f"ankle_{s}", "0 -1 0", -50, 30) + site(f"ankle_{s}", "0 0 0")
        xml += cap("-.05 0 -.045", ".17 0 -.05", .04, 1.2)
        for n, p in dict(toe=f".20 {-.02 * y} -.07", small_toe=f".15 {.05 * y} -.07", heel="-.07 0 -.07").items():
            xml += site(f"{n}_{s}", p)
        xml += '</body></body></body>'
    return xml + '</body>'


def model(bulks, holders):
    """holders: [(player, side)] who may hold the ball; each gets a grip that can be switched on and off."""
    n = len(bulks)
    act = "".join(f'<position joint="p{i}_{h}" kp="{STRENGTH[h.split("_")[0]] * bulks[i]:.0f}" kv="{STRENGTH[h.split("_")[0]] * .06:.1f}"/>' for i in range(n) for h in HINGES)
    grips = "".join(f'<weld name="grip{k}" active="false" body1="p{i}_fore_{s}" body2="ball" solref=".025 1" solimp=".9 .97 .02"/>' for k, (i, s) in enumerate(holders))
    skip = "".join(f'<exclude body1="p{i}_{a}" body2="p{i}_{b}"/>' for i in range(n)
                   for a, b in [("pelvis", "chest"), ("chest", "head")] + [q for s in "lr" for q in (("chest", f"arm_{s}"), ("pelvis", f"thigh_{s}"), ("chest", f"fore_{s}"))])
    skip += "".join(f'<exclude body1="p{i}_fore_{s}" body2="ball"/>' for i, s in holders)
    xml = f"""<mujoco><option timestep="{DT}" integrator="implicitfast" cone="pyramidal" iterations="30"/><size memory="600M"/>
<default><geom friction=".8 .02 .002" solref=".012 1" solimp=".9 .97 .01"/><site size=".01"/></default>
<worldbody><geom name="ground" type="plane" size="60 60 1" friction="1.1 .02 .002"/>
{"".join(player_xml(i, b) for i, b in enumerate(bulks))}
<body name="ball" pos="0 0 3"><freejoint name="ball"/><geom name="ball" type="ellipsoid" size="{BALL[0]} {BALL[1]} {BALL[1]}" mass=".41" friction=".6 .02 .004"/></body>
</worldbody><contact>{skip}</contact><equality>{grips}</equality><actuator>{act}</actuator></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def pose(**deg):
    """Joint targets in radians. A name without a side means both sides."""
    q = np.zeros(len(HINGES))
    for n, v in deg.items():
        for h in ([n] if n in H else [f"{n}_l", f"{n}_r"]):
            q[H[h]] = np.radians(v)
    return q


STANCE = pose(hip_y=105, knee=95, ankle=-25, spine_y=5, neck_y=-45, sh_y=70, sh_y_l=30, elbow_l=80, hip_x=14)
DRIVE = pose(hip_y=75, knee=60, ankle=-15, neck_y=-35, sh_y=95, sh_x=12, elbow=50, hip_x=10)
WRAP = pose(hip_y=55, knee=50, ankle=-10, neck_y=-30, sh_y=85, sh_x=35, sh_z=45, elbow=70)
READY = pose(hip_y=50, knee=55, ankle=-20, spine_y=10, neck_y=-25, sh_y=35, elbow=60, hip_x=14)
RUN = pose(hip_y=35, knee=45, neck_y=-20, sh_y=10, elbow=90)
TUCK = pose(hip_y=50, knee=60, spine_y=25, neck_y=5, sh_y=35, sh_z=55, elbow=105)
LIMP = pose(hip_y=30, knee=45, sh_y=50, sh_x=25, elbow=60)
CRADLE = {"l": pose(sh_y_l=12, sh_x_l=8, sh_z_l=50, elbow_l=108), "r": pose(sh_y_r=12, sh_x_r=8, sh_z_r=50, elbow_r=108)}
REACH = {"l": pose(sh_y_l=165, sh_z_l=0, elbow_l=12), "r": pose(sh_y_r=165, sh_z_r=0, elbow_r=12)}
GRIP = np.array([.075, 0, -.27])                    # the ball's middle in the holder's forearm frame: on the forearm, tip in the palm


def smooth(t, a, b):
    s = np.clip((t - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


class Player:
    def __init__(self, role, xy, heading, bulk, rng, **more):
        self.role, self.xy, self.heading, self.bulk = role, np.array(xy, float), heading, bulk
        self.phase, self.pace = rng.uniform(0, 2 * np.pi), rng.uniform(.9, 1.1)
        self.down = 9.0                              # s: when this player stops being held up
        self.up = 99.0                               # s: when they get up and off the pile
        self.away = None
        self.__dict__.update(more)

    def plan(self, t, me, runner):
        """What this player tries to do now: pose, stiffness 0-1, and the pull at the hips: velocity, height, lean, strength 0-1."""
        fwd = np.array([np.cos(self.heading), np.sin(self.heading)])
        if t > self.up:
            s = smooth(t, self.up, self.up + 1.2)
            q = (1 - s) * LIMP + s * READY + self.gait(t, 25 * s, 1.6)
            return q, .8, self.away * 1.3 * s, .45 + .4 * s, np.radians(60 - 35 * s), .8 * s
        if t < SNAP + self.late:
            line = self.role in ("block", "rush")
            return (STANCE if line else READY if self.role != "run" else RUN), 1, np.zeros(2), (.62 if line else .86), np.radians(62 if line else 28), 1
        since = t - SNAP - self.late
        held = 1 - smooth(t, self.down, self.down + .25)
        if self.role in ("block", "rush"):
            q = DRIVE + self.gait(t, 32, 2.6)
            v, z, lean = fwd * 3.2 * self.pace, self.low, np.radians(self.lean)
        elif self.role == "run":
            gap = self.dive - t
            q = RUN + self.gait(t, 45, 2.9)
            v, z, lean = fwd * min(6.0, 7 * since) * self.pace, .92, np.radians(22)
            if gap < .25:
                s = smooth(-gap, -.25, .1)
                q, z, lean = (1 - s) * q + s * TUCK, .92 - .2 * s + self.leap * s, np.radians(22 + 38 * s)
        else:                                        # "fill": run to the ball carrier and wrap them up
            d = runner - me
            v = d / max(np.linalg.norm(d), .3) * min(self.speed, 8 * since)
            s = smooth(-np.linalg.norm(d), -2.2, -.8)
            q = (1 - s) * (RUN + self.gait(t, 45, 2.7)) + s * WRAP
            z, lean = .88 - (.88 - self.low) * s, np.radians(20 + (self.lean - 20) * s)
        q = held * q + (1 - held) * (LIMP if self.role != "run" else TUCK)
        return q, .25 + .75 * held, v, z, lean, held

    def gait(self, t, deg, hz):
        a, q = np.radians(deg), np.zeros(len(HINGES))
        p = 2 * np.pi * hz * t + self.phase
        for s, o in ("l", 0), ("r", np.pi):
            q[H[f"hip_y_{s}"]] = a * np.sin(p + o)
            q[H[f"knee_{s}"]] = a * np.cos(p + o)
            q[H[f"sh_y_{s}"]] = -.6 * a * np.sin(p + o)
        return q


def cast(seed):
    """Who plays, where they start, and what happens to the ball. Returns players, events."""
    rng = np.random.default_rng(seed)
    kind = ("held", "loose", "handed", "reach")[seed % 4]
    line, y0 = rng.uniform(.5, 1.4), 24.4                # line of scrimmage in m from the goal line; the middle of the field
    P, W, E = [], np.pi, 0.0
    gap = rng.uniform(-.6, .6)
    wide = np.linspace(-2.3, 2.3, 5) * rng.uniform(.82, .98)
    down = lambda a, b: SNAP + rng.uniform(a, b)
    for y in wide:
        P.append(Player("block", (line + .55, y0 + y), W + rng.normal(0, .06), rng.uniform(1.18, 1.32), rng, late=rng.uniform(0, .05), low=rng.uniform(.62, .78), lean=rng.uniform(45, 62), down=down(.8, 1.9)))
    for y in np.linspace(-2.0, 2.0, 4) * rng.uniform(.85, 1.05):
        P.append(Player("rush", (line - .55, y0 + y + rng.normal(0, .08)), E + rng.normal(0, .08), rng.uniform(1.18, 1.35), rng, late=rng.uniform(.03, .12), low=rng.uniform(.5, .7), lean=rng.uniform(52, 72), down=down(.5, 1.6)))
    runner = len(P)
    start = np.array([line + rng.uniform(4.0, 4.8), y0 + gap + rng.uniform(-1.2, 1.2)])
    aim = np.array([line - .3, y0 + gap]) - start
    P.append(Player("run", start, np.arctan2(aim[1], aim[0]), 1.05, rng, late=0, dive=SNAP + rng.uniform(.72, .9), leap=rng.choice([0, .12, .3]), down=down(1.15, 1.5)))
    for k in range(3):
        P.append(Player("fill", (line - rng.uniform(2.4, 4.0), y0 + rng.uniform(-2.2, 2.2)), E, rng.uniform(1.05, 1.18), rng, late=rng.uniform(.1, .3), speed=rng.uniform(4.5, 6), low=rng.uniform(.6, .85), lean=rng.uniform(40, 60), down=down(1.2, 2.0)))
    P.append(Player("fill", (line + rng.uniform(2.0, 2.6), y0 + gap + rng.uniform(-.8, .8)), W, 1.12, rng, late=rng.uniform(.0, .1), speed=3.5, low=.8, lean=40, down=down(1.4, 2.0)))
    for k in range(2):                               # late ones, on top
        P.append(Player("fill", (line + rng.choice([-1, 1]) * rng.uniform(4.5, 6), y0 + rng.uniform(-3, 3)), E if k else W, 1.08, rng, late=rng.uniform(.5, .9), speed=5.0, low=.75, lean=62, down=down(2.0, 2.6)))
        P[-1].heading = np.arctan2(y0 - P[-1].xy[1], line - P[-1].xy[0])
    end = SNAP + rng.uniform(3.6, 4.4)
    for k, i in enumerate(rng.permutation([i for i in range(len(P)) if i != runner])):
        P[i].up = end + .16 * k + rng.uniform(0, .2)
    side = rng.choice(["l", "r"])
    other = {"l": "r", "r": "l"}[side]
    taker = runner + 1 + int(rng.integers(3))
    events = dict(kind=kind, runner=runner, side=side, holders=[(runner, side), (runner, other), (taker, side)],
                  at=SNAP + rng.uniform(1.5, 2.4), length=end - 0 + 2.6)
    return P, events, rng


def simulate(seed, quiet=False):
    P, ev, rng = cast(seed)
    m = model([p.bulk for p in P], ev["holders"])
    d = mujoco.MjData(m)
    n, k = len(P), len(HINGES)
    root = [m.joint(f"p{i}_root") for i in range(n)]
    qa, va = np.array([r.qposadr[0] for r in root]), np.array([r.dofadr[0] for r in root])
    body = lambda name: m.body(name).id
    pel, chest = np.array([body(f"p{i}_pelvis") for i in range(n)]), np.array([body(f"p{i}_chest") for i in range(n)])
    weight = np.array([m.body_subtreemass[b] for b in pel]) * 9.81
    sites = np.array([[m.site(f"p{i}_{j}").id for j in JOINTS] for i in range(n)])
    fore = [body(f"p{i}_fore_{s}") for i, s in ev["holders"]]
    ball, bq = body("ball"), m.joint("ball").qposadr[0]
    # how the ball sits in the arm: along the forearm, against it
    along = np.zeros(4); mujoco.mju_axisAngle2Quat(along, np.array([0, 1.0, 0]), np.pi / 2)
    grip_off = np.r_[GRIP, along]
    for e in range(len(fore)):
        m.eq_data[e, :3], m.eq_data[e, 3:6], m.eq_data[e, 6:10] = 0, grip_off[:3], along
        m.eq_data[e, 10] = 1
    for i, p in enumerate(P):
        q0, _, _, z, lean, _ = p.plan(0, p.xy, p.xy)
        yaw, tip, both = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(yaw, np.array([0, 0, 1.0]), p.heading); mujoco.mju_axisAngle2Quat(tip, np.array([0, 1.0, 0]), lean); mujoco.mju_mulQuat(both, yaw, tip)
        d.qpos[qa[i]:qa[i] + 7] = np.r_[p.xy, z, both]
        d.qpos[qa[i] + 7:qa[i] + 7 + k] = q0
    cradle = CRADLE[ev["side"]]; arm = cradle != 0
    r = ev["runner"]
    d.qpos[qa[r] + 7:qa[r] + 7 + k][arm] = cradle[arm]
    mujoco.mj_forward(m, d)
    R = d.xmat[fore[0]].reshape(3, 3)
    q = np.zeros(4); mujoco.mju_mulQuat(q, d.xquat[fore[0]], along)
    d.qpos[bq:bq + 7] = np.r_[d.xpos[fore[0]] + R @ GRIP, q]
    d.eq_active[0] = 1
    holder, every, out = 0, round(1 / FPS / DT), dict(X=[], ball=[], quat=[], holder=[], part=[], pquat=[], qpos=[])
    steps = int(ev["length"] / DT)
    parts = np.array([[body(f"p{i}_{b}") for b in PARTS] for i in range(n)])
    for step in range(steps):
        t = step * DT
        if step % 5 == 0:
            d.xfrc_applied[:] = 0
            here = d.xpos[pel]
            for i, p in enumerate(P):
                if p.away is None and t > p.up:
                    out_ = here[i, :2] - d.xpos[ball][:2]
                    p.away = out_ / max(np.linalg.norm(out_), .1)
                q, stiff, v, z, lean, hold = p.plan(t, here[i, :2], here[r, :2])
                if holder is not None and ev["holders"][holder][0] == i:
                    c = CRADLE[ev["holders"][holder][1]]
                    if ev["kind"] == "reach" and t > ev["at"]:
                        s = smooth(t, ev["at"], ev["at"] + .5)
                        c = (1 - s) * c + s * REACH[ev["holders"][holder][1]]
                    q = np.where(CRADLE[ev["holders"][holder][1]] != 0, c, q)
                span = slice(i * k, (i + 1) * k)
                d.ctrl[span] = q
                kp = np.array([STRENGTH[h.split("_")[0]] for h in HINGES]) * p.bulk
                grip_arm = CRADLE["l"] + CRADLE["r"] != 0
                soft = np.where(grip_arm & (holder is not None and ev["holders"][holder][0] == i), max(stiff, .8), stiff)
                m.actuator_gainprm[span, 0], m.actuator_biasprm[span, 1] = kp * soft, -kp * soft
                if hold > 0:
                    vel = d.qvel[va[i]:va[i] + 3]
                    F = np.r_[6 * weight[i] / 9.81 * (v - vel[:2]), weight[i] * .85 + 9000 * (z - here[i, 2]) - 900 * vel[2]]
                    F[:2] *= min(1, 1.1 * weight[i] / max(np.linalg.norm(F[:2]), 1e-6))
                    F[2] = np.clip(F[2], -.3 * weight[i], 1.5 * weight[i])
                    d.xfrc_applied[pel[i], :3] = hold * F
                    face = p.heading if t < p.up or p.away is None else np.arctan2(p.away[1], p.away[0])
                    if p.role == "fill" and p.up > t > SNAP + p.late and np.linalg.norm(v) > .5:
                        face = np.arctan2(v[1], v[0])
                    want = np.array([[np.cos(face) * np.cos(lean), -np.sin(face), np.cos(face) * np.sin(lean)],
                                     [np.sin(face) * np.cos(lean), np.cos(face), np.sin(face) * np.sin(lean)],
                                     [-np.sin(lean), 0, np.cos(lean)]])
                    now = d.xmat[pel[i]].reshape(3, 3)
                    turn = .5 * np.cross(now.T, want.T).sum(0)
                    w = now @ d.qvel[va[i] + 3:va[i] + 6]
                    T = 900 * turn - 90 * w
                    d.xfrc_applied[pel[i], 3:] = hold * T * min(1, 500 / max(np.linalg.norm(T), 1e-6))
            if t > ev["at"] and ev["kind"] in ("loose", "handed") and holder == 0:
                d.eq_active[0] = 0
                if ev["kind"] == "handed":           # taken over by whichever other arm is nearer
                    holder = 1 + int(np.argmin([np.linalg.norm(d.xpos[ball] - d.xpos[f]) for f in fore[1:]]))
                    d.eq_active[holder] = 1
                else:
                    holder = None
                    d.qvel[m.joint("ball").dofadr[0]:][:3] += rng.normal(0, .8, 3)
        mujoco.mj_step(m, d)
        if step % every == 0:
            out["X"].append(d.site_xpos[sites].copy()); out["ball"].append(d.xpos[ball].copy()); out["quat"].append(d.xquat[ball].copy())
            out["holder"].append(-1 if holder is None else ev["holders"][holder][0])
            out["part"].append(d.xpos[parts].copy()); out["pquat"].append(d.xquat[parts].copy()); out["qpos"].append(d.qpos.copy())
    if d.warning.number.any():
        print("  physics warnings:", d.warning.number)
    out = {a: np.array(b) for a, b in out.items()}
    out |= dict(kind=ev["kind"], at=ev["at"], runner=r, team=np.array([p.role in ("block", "run") or (i in (r + 4,)) for i, p in enumerate(P)]),
                bulk=np.array([p.bulk for p in P]), fps=FPS)
    if not quiet:
        print(f"seed {seed}: {ev['kind']}, {n} players, {len(out['ball'])} frames")
    return out, m


if __name__ == "__main__":
    np.savez_compressed(sys.argv[2], **simulate(int(sys.argv[1]))[0])
