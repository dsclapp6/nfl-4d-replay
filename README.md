# Football 4D Replay

Rebuilds a goal-line play in 3D from the camera angles that filmed it, measures it, and says whether it was a touchdown.

<a href="https://nfl4d.darioushclapp.com"><img src="docs/side-by-side.webp" width="100%" alt="The footage of a dive for the pylon on the left. On the right, the same moments rebuilt in 3D and seen from beside the runner."></a>

**[Open the demo](https://nfl4d.darioushclapp.com).** The footage and the 3D replay play side by side, in step. You can turn the replay, scrub both together, and jump to the moment that decides the call. There the replay draws the goal-line plane and the measured gap.

The first play is **a real broadcast dive**, rebuilt from its four camera angles. Broadcast footage isn't mine to share, so the page shows line drawings of what the program took from each camera, and links to the club's own upload. The answer for that play is "undetermined".

The other three are **computer-drawn**, with the runner's measured motion from the real dive. Their true distances are known, so the program's answers can be checked. In one the ball passes close to the pylon, in one well inside it, and in one a foot lands out of bounds first, at the opposite corner of the field. The program was given only the finished clips and a few marks on the field and the ball.

## How it works

| | |
|---|---|
| <img src="web/pictures/cameras.webp" width="320" alt="A frame of the footage with the solved field lines drawn over the painted ones."> | **Find the cameras.** Painted lines and pylons have known sizes. Marking them on one frame of each clip is enough to work out where that camera stood and how far it was zoomed in. The program then follows the camera through the rest of the clip. |
| <img src="web/pictures/joints.webp" width="320" alt="The runner with a dot on each joint found, and a box around the ball."> | **Find the runner and the ball.** Two ready-made neural networks find the people and 26 joints on each. The ball is followed by this project's own tracker. |
| <img src="web/pictures/clocks.webp" width="320" alt="The same instant found in all three clips."> | **Line up the clocks.** Replays run in slow motion at an unknown speed, and the speed can change partway through. At the right timing, the sight lines from different cameras meet at the ball and at the joints. At the wrong timing they miss. |
| <img src="web/pictures/rebuild.webp" width="320" alt="The solved play in 3D with the measured path of the ball."> | **Rebuild the play.** One solver finds the 3D path of the ball and of every joint that fits all cameras, keeps bones the same length and keeps feet out of the ground. |
| <img src="web/pictures/call.webp" width="320" alt="The nearest step seen from beyond the sideline, with one dot for the shoe's edge in each repeated rebuild."> | **Check the call.** The whole rebuild is repeated at least 63 times, with each camera removed in turn and then with every input disturbed. At least 95% must agree, or the answer is "undetermined". |

## Try it

Needs Python 3.12 or newer. The finished plays are included, so this opens the website on your own computer with nothing to install:

```bash
git clone https://github.com/dsclapp6/nfl-4d-replay.git
cd nfl-4d-replay
python3 -m replay4d.build
```

For everything else, install the libraries first: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

| Command | What it does |
|---|---|
| `python selfcheck.py` | Tests the code against made-up plays with known answers: geometry, cameras, clocks, bodies, the call, shot cutting and following the ball and a player. It does not run the neural networks |
| `python -m replay4d.drawn` | Draws a play as three cameras would film it and measures it from the pictures |
| `python -m replay4d.dives` | Rebuilds 17 pretend dives whose answer is known and makes the call |
| `python -m replay4d.synthetic` | Simulates a pass near the sideline, with air drag, and makes the call |
| `python -m replay4d.synthetic --sync-ms 5` | The same with cameras 5 ms out of step |
| `python tools/plant_faults.py` | Breaks the code in 51 ways, one at a time, and counts how many the self-check notices |
| `python -m replay4d.get_models` | Downloads the two networks needed for your own clips (280 MB) |

<details>
<summary><b>Rebuild your own clips (experimental)</b></summary>

<br>

It has worked on one real play, and it needs patience: the marks and the settings matter. Expect most clips to stop with a reason.

You need the live shot and at least one replay from another angle, each with a clear frame of the goal-line corner. Put a video you have the right to use in `footage/`, which git ignores.

1. `python -m replay4d.split footage/my-play.mp4` cuts it into single-camera shots.
2. `python -m replay4d.click footage/my-play/shot_000.mp4 --frame 166` opens a window for marking the field. Do this once per shot.
3. Write `footage/my-play/play.json`, which lists the shots (live one first) and where the ball is in a frame or two of each: `{"title": "My play", "shots": {"shot_000": {"ball": [[166, 350, 147]]}}}`. The numbers are the frame, then the ball's position in pixels. [ball.py](replay4d/ball.py) explains the options.
4. `python -m replay4d.build footage/my-play/play.json` does everything else and opens the play on the website, running on your own computer.

Step 4 also saves the solved play as `bodies.npz` and the call as `call.json`, both next to `play.json`. To make the call again without solving the play again, run `python -m replay4d.call footage/my-play/play.json`.

**You can't recompute the real dive's 58 of 64 from this repo.** That needs its `bodies.npz` and the tracking files beside it, which come from the footage and aren't included. The steps above make the same files for your own play. To check the call without any footage, run `python -m replay4d.dives`.

Check the `.overlay.jpg` pictures it saves next to the clips. If the drawn lines don't sit on the paint, don't trust the result.

</details>

<details>
<summary><b>Remake the website's plays and pictures</b></summary>

<br>

The page in `web/` is plain files with no build step. It works in Chrome, Firefox and Safari's engine, at phone and desktop sizes, but has not been tried on a physical phone. These need `pip install -r requirements-demo.txt` and `playwright install chromium webkit firefox`.

| Command | What it does |
|---|---|
| `python tools/stage.py` | Films the plays, solves them from the clips, and writes the results with the truth beside them. `--film` or `--solve` does one half |
| `python tools/broadcast.py` | Puts the real dive on the page: its replay, and line drawings of what each camera gave. Needs the solved play, which isn't in this repo |
| `python tools/pictures.py` | Makes the pictures on the page and above from those results |
| `python tools/check_page.py` | Opens the page in three browsers at five sizes, plays every clip to the end, and checks the buttons, the keyboard and a missing file |
| `python tools/slim_vendor.py` | Strips comments from the three.js files, after updating them |

**How the clips were chosen.** The plays were set up to differ in what decides them: a ball close to the pylon, a ball well inside it, and a foot over the sideline. The last uses the opposite corner because an earlier version got that corner wrong. I set where each run goes before solving it, and the page shows whatever the solver answered.

</details>

## Accuracy and limits

**The plays on the page.** All four went through every step, from video to call. The staged ones are clean drawings with one runner, so they are easier than a broadcast.

| Play | The call | Shoe to sideline, measured | Shoe to sideline, true | Ball, measured | Ball, true | Typical ball error | Typical joint error |
|---|---|---|---|---|---|---|---|
| Real broadcast play | Undetermined | 8 ± 18 cm inside | Not known | 2.10 ± 0.39 m to the goal line | Not known | Not known | Not known |
| Reach close to the pylon | Touchdown | 26 ± 9 cm inside | 24 cm inside | 9 ± 9 cm to the pylon | 10 cm | 1.7 cm | 5.9 cm |
| Reach well inside the pylon | Touchdown | 70 ± 8 cm inside | 69 cm inside | 19 ± 12 cm to the pylon | 20 cm | 2.0 cm | 5.5 cm |
| Foot down near the sideline | No touchdown | 26 ± 9 cm over | 27 cm over | 2.18 ± 0.34 m to the goal line | 2.34 m | 1.9 cm | 5.6 cm |

Each ± reaches across all the repeated rebuilds, 64 for the real play and 63 for the others. All three staged calls match the true answer. The errors count what two or more cameras saw. Nobody measured the real play, so its true distances are not known.

**Simulated dives.** The true answer is known because the dives are computer-made, so these are best cases.

| Test | Truth | Result |
|---|---|---|
| 12 pretend dives, 4 cameras each, joints as noisy as a network's | 4 touchdowns, 8 not | **8 right, 0 wrong, 4 undetermined** |
| 5 more with a step before the last one, 3 of them stepping out there | 2 touchdowns, 3 not | **4 right, 0 wrong, 1 undetermined** |
| 90 where a foot taps out of bounds while hidden from every camera, for 1 to 5 frames | No touchdown | **0 called a touchdown** |
| 40 clean touchdowns, last step 20 to 32 cm inside, the one before 8 to 35 cm | Touchdown | **31 called**, 9 undetermined |

**The real dive.** Its call is "undetermined": the ball reached the pylon in time in every rebuild, but the nearest step was too close to the sideline to be sure. Its measured positions are in [data/real-dive.json](data/real-dive.json). Nobody knows the true answer, so these only show how well the cameras agree.

| Question | Result |
|---|---|
| Do the cameras agree on the ball? | Sight lines miss each other by 1 to 2.5 cm |
| Do they agree on the ball carrier's joints? | Typically within 3 to 5 cm; 8 cm for the low camera at the far end |
| How much of the ball carrier did two or more cameras see? | 49% of joint positions. The rest are shown in faded gray |
| Did the ball reach the pylon before anything landed out? | Yes in 64 of 64 rebuilds, by 76 to 113 ms |
| Was the step nearest the sideline inside it? | In 58 of 64 rebuilds, from 9 cm out to 26 cm in |
| Could a foot have touched out while no camera saw it? | Can't be ruled out in 25 of 64 rebuilds. The left foot is unseen for about 2.6 frames, two strides before the dive. It is about a meter inside, so this is probably needless caution |
| A real play with a surveyed answer | **Not tested** |

- **The call covers only the part of the run the cameras saw**: the ball, every step in view and the first touch out of bounds. If a runner near the sideline has a foot that no camera sees for 1.5 frames (50 ms) or more, or that stops too briefly to judge, that counts as doubt, never as "in".
- **A shorter tap can still be missed.** In 24 more dives, with gaps under 1.5 frames, one 17 ms tap out of bounds was called a touchdown.
- The call does not judge whether the ball was held firmly, or any foul.
- Agreement between cameras is not proof. A mistake shared by all of them would not show up.
- In the distant shots, ball and glove are one blob. Its middle trails the front of the ball by up to about 10 cm. The disturbed rebuilds include that doubt.
- I changed how steps are measured and which ones count, and the number of rebuilds, after seeing results. The share that must agree stayed at 95%. The [build log](BUILD_LOG.md) has the results before and after.
- The way the ball points is drawn, not measured. So are the pylon's fall, fingers and faces.
- Only plays at a goal-line corner work, because finding the cameras relies on the pylon and the lines around it.
- Marking the field and the ball is still done by hand. Some settings fit this play only, such as the colors used to find the ball and the area where the TV graphics sit.

[More results](docs/results.md): simulated passes, and why some dives stayed undetermined.

## The story

Four camera angles of one dive wouldn't line up, by as much as 40 cm, and the reason turned out to be a replay that changed speed halfway through: [the build log](BUILD_LOG.md) has the whole story.

## Credits

**Built here:** finding the cameras, following them, lining up the clocks, the 3D solver, the call and the replay page.

**Built on:** [RTMPose and YOLOX](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) to find people and joints, [three.js](https://threejs.org) to draw, [MakeHuman](https://github.com/makehumancommunity/makehuman) for the player figure, a CC BY helmet from Poly Pizza, and NumPy, SciPy, OpenCV, ONNX Runtime and Matplotlib. [CREDITS.md](CREDITS.md) lists every author and license.

This is a personal project, not affiliated with or endorsed by the NFL, its teams or any broadcaster.

[MIT](LICENSE) © 2026 Darioush Clapp
