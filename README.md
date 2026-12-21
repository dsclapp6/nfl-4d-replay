# NFL 4D Replay

Rebuilds a football play in 3D, over time, from the replay angles a TV broadcast already shows, then checks whether it was a touchdown.

[![A rebuilt player dives at the pylon, seen from a viewpoint no camera had](demo/demo.webp)](demo/demo.mp4)

You are looking at a **real dive at the pylon**, rebuilt from four broadcast angles and shown from a camera that never existed. Click it for the full 20-second video. Every position and pose is measured from the footage. The player models, stadium and colors are stand-ins. Body parts in faded grey were seen by fewer than two cameras, so their position is partly a guess.

The full method has rebuilt **one real play**, and there is no surveyed answer to compare it with. The footage isn't mine to share, so only the measured positions are included here. On this play the program says **undetermined**: the ball reached the pylon before the player touched out of bounds in all 64 rebuilds, but the step nearest the sideline landed too close to it to be sure.

**[Try it in your browser](https://nfl4d.darioushclapp.com)** with the sample play or your own clip. Your video never leaves your device.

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

The replay plays once at real speed, freezes as the ball meets the pylon and swings round it. Then drag to orbit, ctrl-scroll or press + and - to zoom, and scrub time with the bar at the bottom. Space plays and the arrow keys turn the view.

For everything else, install the libraries first: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

| Command | What it does |
|---|---|
| `python selfcheck.py` | Tests the code against made-up plays with known answers: geometry, cameras, clocks, bodies, the call, shot cutting, following the ball and a player, and the website's version. It does not run the neural networks |
| `python -m replay4d.drawn` | Draws a play as three cameras would film it and measures it from the pictures |
| `python -m replay4d.dives` | Rebuilds 17 pretend dives whose answer is known and makes the call |
| `python -m replay4d.synthetic` | Simulates a pass near the sideline, with air drag, and makes the call |
| `python -m replay4d.synthetic --sync-ms 5` | The same with cameras 5 ms out of step |
| `python tools/plant_faults.py` | Breaks the code in 47 ways, one at a time, and counts how many the self-check notices |
| `python -m replay4d.get_models` | Downloads the two networks needed for your own clips (280 MB) |

### The website

It works in Chrome, Firefox and Safari's engine, at phone and desktop sizes, but has not been tried on a physical phone. The page in `web/` runs this same Python code inside the browser, with smaller networks. You mark the pylon, a few lines and the ball, and it does the rest. With one angle it gives an approximate replay and never a call, because one camera can't see depth.

| Command | What it does |
|---|---|
| `python tools/pack_web.py` | Packs the Python code for the page. Run it after changing anything in `replay4d/` |
| `python tools/slim_vendor.py` | Strips comments from the three.js files, after updating them |
| `python tools/record_sample.py` | Films the sample clips again |
| `python tools/check_page.py` | Opens the page at phone, tablet and desktop sizes and checks that nothing runs off the side and the clip is big enough to mark. Needs `pip install -r requirements-demo.txt` and `playwright install chromium webkit` |

The page needs a server that sends the headers in `web/_headers`. Without them, browsers won't run it.

### Your own clips

You need the live shot and at least one replay from another angle, each with a clear frame of the goal-line corner. Put a video you have the right to use in `footage/`, which git ignores.

1. `python -m replay4d.split footage/my-play.mp4` cuts it into single-camera shots.
2. `python -m replay4d.click footage/my-play/shot_000.mp4 --frame 166` opens a window for marking the field. Do this once per shot.
3. Write `footage/my-play/play.json`, which lists the shots (live one first) and where the ball is in a frame or two of each: `{"title": "My play", "shots": {"shot_000": {"ball": [[166, 350, 147]]}}}`. The numbers are the frame, then the ball's position in pixels. [ball.py](replay4d/ball.py) explains the options.
4. `python -m replay4d.build footage/my-play/play.json` does everything else and opens the replay.

Step 4 also saves the solved play as `bodies.npz` and the call as `call.json`, both next to `play.json`. To make the call again without solving the play again, run `python -m replay4d.call footage/my-play/play.json`.

**You can't recompute the real dive's 58 of 64 from this repo.** That needs its `bodies.npz` and the tracking files beside it, which come from the footage and aren't included. The steps above make the same files for your own play. To check the call without any footage, run `python -m replay4d.dives`.

Check the `.overlay.jpg` pictures it saves next to the clips. If the drawn lines don't sit on the paint, don't trust the result.

## Accuracy and limits

**Known answers.** These are computer-made, so they are best cases.

| Test | Truth | Result |
|---|---|---|
| Simulated pass | 5 cm inside the line | 5.0 ± 1.4 cm, called in |
| Simulated pass | 2 cm inside, and 2 cm out | 2.0 ± 1.4 cm each, too close to call |
| Simulated pass, cameras 5 ms out of step | 5 cm inside | 5.0 ± 7.1 cm, too close to call |
| 12 pretend dives, 4 cameras each, joints as noisy as a network's | 4 touchdowns, 8 not | **8 right, 0 wrong, 4 undetermined** |
| 5 more with a step before the last one, 3 of them stepping out there | 2 touchdowns, 3 not | **4 right, 0 wrong, 1 undetermined** |
| 90 where a foot taps out of bounds while hidden from every camera, for 1 to 5 frames | No touchdown | **0 called a touchdown** |
| 40 clean touchdowns, last step 20 to 32 cm inside, the one before 8 to 35 cm | Touchdown | **31 called**, 9 undetermined |
| Drawn play: 3 cameras filmed it, 8 plays, from video to ball path | Ball at the goal line | Off by 1.2 cm downfield, 0.5 cm sideways and 0.6 cm in height typically; 2.5 cm at worst |

In three of the undetermined dives, a hand lands out of bounds a moment before the ball arrives. Between 39 and 59 of 64 rebuilds got that right, and a call needs 61. The other two are true touchdowns. In one the foot lands only 12 cm inside: 57 of 64 said touchdown. In the other the trailing toe drags close to the line: 41 of 64 said touchdown, and in 18 the program could not rule out a touch out of bounds. These dives test the clocks, the bodies and the call, but not the networks or the marking of the field. The script for the 90 hidden taps and 40 clean touchdowns is not in this repo; the self-check covers the rule itself.

**The website.** The sample play is computer-made and filmed by two pretend cameras, so the truth is known.

| Test | Result |
|---|---|
| Sample play, two angles | Ball typically 4.0 cm off, joints 5.6 cm. The call is undetermined |
| Sample play, one angle | Joints typically 14 to 15 cm off, ball 14 to 44 cm |
| Page against the same code on a desktop, same frames | Joints differ by 0.3 cm typically, ball by 1.1 cm |
| 6 single broadcast angles it was not tuned on | 2 rebuilt (also confirmed on the page itself), 4 stopped with a reason |
| 2 pairs of broadcast angles it was not tuned on | Both stopped, because the angles did not agree well enough |

**The real dive.** Nobody knows the true answer, so these only show how well the cameras agree.

| Question | Result |
|---|---|
| Do the cameras agree on the ball? | Sight lines miss each other by 1 to 2.5 cm |
| Do they agree on the ball carrier's joints? | Typically within 3 to 5 cm; 8 cm for the low camera at the far end |
| How much of the ball carrier did two or more cameras see? | 49% of joint positions. The rest are shown in faded grey |
| Did the ball reach the pylon before anything landed out? | Yes in 64 of 64 rebuilds, by 76 to 113 ms |
| Was the step nearest the sideline inside it? | In 58 of 64 rebuilds, from 9 cm out to 26 cm in |
| Could a foot have touched out while no camera saw it? | Can't be ruled out in 25 of 64 rebuilds. The left foot is unseen for about 2.6 frames, two strides before the dive. It is about a meter inside, so this is probably needless caution |
| A real play with a surveyed answer | **Not tested** |

- The simulated pass shares only the camera geometry with the real dive. Its ±1.4 cm says nothing about the dive, whose own uncertainty is the spread in the second table.
- The simulated ball loses 10 to 20% of its speed to the air, as real passes do. A fit that ignored this could turn a ball landing in into a confident "out", so the fit measures the drag too.
- In the distant shots, ball and glove are one blob. Its middle trails the front of the ball by up to about 10 cm. The disturbed rebuilds include that doubt.
- Agreement between cameras is not proof. A mistake shared by all of them would not show up.
- I changed how steps are measured and which ones count, and the number of rebuilds, after seeing results. The share that must agree stayed at 95%. The [build log](BUILD_LOG.md) has the results before and after.
- **The call covers only the part of the run the cameras saw**: the ball, every step in view and the first touch out of bounds. If a runner near the sideline has a foot that no camera sees for 1.5 frames (50 ms) or more, or that stops too briefly to judge, that counts as doubt, never as "in". **A shorter tap can still be missed:** in 24 more dives, with gaps under 1.5 frames, one 17 ms tap out of bounds was called a touchdown. The call does not judge whether the ball was held firmly, or any foul.
- The way the ball points is drawn, not measured. So are the pylon's fall, fingers and faces.
- Only plays at a goal-line corner work, because finding the cameras relies on the pylon and the lines around it.
- Marking the field and the ball is still done by hand. Some settings fit this play only, such as the colors used to find the ball and the area where the TV graphics sit.

## The story

Four camera angles of one dive wouldn't line up, by as much as 40 cm, and the reason turned out to be a replay that changed speed halfway through: [the build log](BUILD_LOG.md) has the whole story.

## Credits

**Built here:** finding the cameras, following them, lining up the clocks, the 3D solver, the call and the replay page.

**Built on:** [RTMPose and YOLOX](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) to find people and joints, [three.js](https://threejs.org) to draw, [MakeHuman](https://github.com/makehumancommunity/makehuman) for the player figure, three CC BY models from Poly Pizza, and NumPy, SciPy, OpenCV, ONNX Runtime and Matplotlib. [CREDITS.md](CREDITS.md) lists every author and license.

[MIT](LICENSE) © 2026 Darioush Clapp
