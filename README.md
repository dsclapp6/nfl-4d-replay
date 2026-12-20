# NFL 4D Replay

Rebuilds a football play in 3D, over time, from the replay angles a TV broadcast already shows, then checks whether it was a touchdown.

[![A rebuilt player dives at the pylon, seen from a viewpoint no camera had](demo/demo.webp)](demo/demo.mp4)

You are looking at a **real dive at the pylon**, rebuilt from four broadcast angles and shown from a camera that never existed. Click it for the full 26-second video. Every position and pose is measured from the footage. The player models, stadium and colors are stand-ins. Amber stripes mark any body part that fewer than two cameras saw, so its position is partly a guess.

It has been tried on **one real play**, and there is no surveyed answer to compare it with. The footage isn't mine to share, so only the measured positions are included here. On this play the program says **undetermined**: the ball reached the pylon before the player touched out of bounds in all 64 rebuilds, but the last step landed too close to the sideline to be sure.

This is a personal project, not affiliated with or endorsed by the NFL, its teams or any broadcaster.

## How it works

1. **Find the cameras.** Painted lines and pylons have known sizes. Marking them on one frame of each shot is enough to work out where that camera stood and how far it was zoomed in. The program then follows the camera through the rest of the shot.
2. **Find the ball and the joints.** The ball is tracked in each shot, and a ready-made neural network marks 26 joints on every player.
3. **Line up the clocks.** Replays run in slow motion at an unknown speed, and the speed can change partway through. At the right timing, the sight lines from different cameras meet at the ball and at the player's joints. At the wrong timing they miss.
4. **Rebuild the play.** One solver finds the 3D path of the ball and of every joint that fits all cameras, keeps bones the same length and keeps feet out of the ground.
5. **Check the call.** The whole rebuild is repeated 64 times, with each camera removed in turn and then with every input disturbed. At least 61 must agree, or the answer is "undetermined".

## Try it

Needs Python 3.12 or newer. The finished replay is included, so this opens it in your browser with nothing to install:

```bash
git clone https://github.com/dsclapp6/nfl-4d-replay.git
cd nfl-4d-replay
python3 -m replay4d.build
```

Drag to orbit, scroll to zoom, and scrub the timeline. You can fade each player, show the goal-line and sideline planes, and see where the real cameras stood. Space plays, the arrow keys step, and 1 to 6 switch views.

For everything else, install the libraries first: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

| Command | What it does |
|---|---|
| `python selfcheck.py` | Tests the code against made-up plays with known answers: geometry, cameras, clocks, bodies, the call, shot cutting, and following the ball and a player. It does not run the two neural networks |
| `python -m replay4d.drawn` | Draws a play as three cameras would film it and measures it from the pictures |
| `python -m replay4d.dives` | Rebuilds 12 pretend dives whose answer is known and makes the call |
| `python -m replay4d.synthetic` | Simulates a pass near the sideline, with air drag, and makes the call |
| `python -m replay4d.synthetic --sync-ms 5` | The same with cameras 5 ms out of step |
| `python tools/plant_faults.py` | Breaks the code in 40 ways, one at a time, and counts how many the self-check notices |
| `python -m replay4d.get_models` | Downloads the two networks needed for your own clips (280 MB) |

### Your own clips

You need the live shot and at least one replay from another angle, each with a clear frame of the goal-line corner. Put a video you have the right to use in `footage/`, which git ignores.

1. `python -m replay4d.split footage/my-play.mp4` cuts it into single-camera shots.
2. `python -m replay4d.click footage/my-play/shot_000.mp4 --frame 166` opens a window for marking the field. Do this once per shot.
3. Write `footage/my-play/play.json`, which lists the shots (live one first) and where the ball is in a frame or two of each: `{"title": "My play", "shots": {"shot_000": {"ball": [[166, 350, 147]]}}}`. The numbers are the frame, then the ball's position in pixels. [ball.py](replay4d/ball.py) explains the options.
4. `python -m replay4d.build footage/my-play/play.json` does everything else and opens the replay.

Check the `.overlay.jpg` pictures it saves next to the clips. If the drawn lines don't sit on the paint, don't trust the result.

## Accuracy and limits

**Known answers.** These are computer-made, so they are best cases.

| Test | Truth | Result |
|---|---|---|
| Simulated pass | 5 cm inside the line | 5.0 ± 1.4 cm, called in |
| Simulated pass | 2 cm inside, and 2 cm out | 2.0 ± 1.4 cm each, too close to call |
| Simulated pass, cameras 5 ms out of step | 5 cm inside | 5.0 ± 7.1 cm, too close to call |
| Drawn play: 3 cameras filmed it, 8 plays, from video to ball path | Ball at the goal line | Off by 1.2 cm downfield, 0.5 cm sideways and 0.6 cm in height typically; 2.5 cm at worst |

**The real dive.** Nobody knows the true answer, so these only show how well the cameras agree.

| Question | Result |
|---|---|
| Do the cameras agree on the ball? | Sight lines miss each other by 1 to 2.5 cm |
| Do they agree on the ball carrier's joints? | Typically within 3 to 5 cm; 8 cm for the low camera at the far end |
| How much of the ball carrier did two or more cameras see? | 49% of joint positions. The rest are striped in the viewer |
| Did the ball reach the pylon before anything landed out? | Yes in 64 of 64 rebuilds, by 76 to 113 ms |
| Was the last step inside the sideline? | In 58 of 64 rebuilds, from 9 cm out to 26 cm in |
| Other real plays, or a play with a surveyed answer | **Not tested** |

- The simulated pass shares only the camera geometry with the real dive. Its ±1.4 cm says nothing about the dive, whose own uncertainty is the spread in the second table.
- The simulated ball loses 10 to 20% of its speed to the air, as real passes do. A fit that ignored this could turn a ball landing in into a confident "out", so the fit measures the drag too.
- In the distant shots, ball and glove are one blob. Its middle trails the front of the ball by up to about 10 cm. The disturbed rebuilds include that doubt.
- Agreement between cameras is not proof. A mistake shared by all of them would not show up.
- I changed how the last step is measured, and the number of rebuilds, after seeing results. The share that must agree stayed at 95%. The [build log](BUILD_LOG.md) has the results before and after.
- The call covers the ball, the feet and the first touch out of bounds. It does not judge whether the ball was held firmly, or any foul.
- The way the ball points is drawn, not measured. So are the pylon's fall, fingers and faces.
- Only plays at a goal-line corner work, because finding the cameras relies on the pylon and the lines around it.
- Marking the field and the ball is still done by hand. Some settings fit this play only, such as the colors used to find the ball and the area where the TV graphics sit.

## The story

Four camera angles of one dive wouldn't line up, by as much as 40 cm, and the reason turned out to be a replay that changed speed halfway through: [the build log](BUILD_LOG.md) has the whole story.

## Credits

**Built here:** finding the cameras, following them, lining up the clocks, the 3D solver, the call and the viewer.

**Built on:** [RTMPose and YOLOX](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) to find people and joints, [three.js](https://threejs.org) to draw, [MakeHuman](https://github.com/makehumancommunity/makehuman) for the player figure, three CC BY models from Poly Pizza, and NumPy, SciPy, OpenCV, ONNX Runtime and Matplotlib. [CREDITS.md](CREDITS.md) lists every author and license.

[MIT](LICENSE) © 2026 Darioush Clapp
