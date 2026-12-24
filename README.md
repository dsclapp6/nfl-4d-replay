# Football 4D Replay

Rebuilds a dive for the pylon in 3D from the film of it, and works out whether it was a touchdown.

<a href="https://nfl4d.darioushclapp.com"><img src="docs/wipe.webp" width="100%" alt="The film of a dive for the pylon. A line wipes across it and turns it into the 3D replay, seen from the same camera."></a>

**[Open the demo](https://nfl4d.darioushclapp.com).** Make the call yourself, then watch the real clip turn into the 3D replay and see the ball from the goal line, from above or from any side you drag to. The ball's outline is sent straight down onto the grass, with its distance to the goal line and the sideline.

The answer depends on the rules. In the NFL, touching the pylon doesn't put a runner out, so he has until his hand comes down: the ball was over the line by then in 96 of 100 rebuilds, a touchdown. In college he is out as soon as he touches the pylon. The ball was over in 43 of 100 rebuilds one picture before that and in 69 in the next, which is too close to call.

## How it works

| | |
|---|---|
| <img src="web/pictures/camera.webp" width="320" alt="A frame of the clip with the solved field lines and pylon drawn over the real ones."> | **Find the camera.** Painted lines and pylons have known sizes. A person marks a few of them on one frame. The program works out where the camera stood and how far it was zoomed in, then follows it through the clip. |
| <img src="web/pictures/joints.webp" width="320" alt="The runner with the joints that were found drawn on."> | **Find the players.** Two ready-made neural networks find the people and 26 joints on each. This project's solver turns those into bodies whose bones keep their length and whose planted feet stay still. |
| <img src="web/pictures/ball.webp" width="320" alt="The ball enlarged, with the fitted outline around it."> | **Fit the ball.** A football's size and shape are known, so its painted stripe and its edge give its direction and its tilt. A person marks them on some frames, and one smooth path has to explain them all. |
| <img src="web/pictures/range.webp" width="320" alt="The play from above, with the ball's outline on the grass and the larger area it could be in."> | **Work out how far away it was.** With cameras on different sides, their sight lines cross at the ball. With one side only, the distance comes from contact: the shoe on the turf, and the arm that hits the pylon. What stays open is drawn on the grass as an area. |

Replays often run in slow motion at an unknown speed. The program finds the timing at which the views agree. With enough cameras it also makes the call: it repeats the whole rebuild at least 63 times with every input disturbed, and at least 95% must agree, or the answer is "undetermined".

## Try it

Needs Python 3.12 or newer. The finished play is included, so this opens the website on your own computer with nothing to install:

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

**You can't recompute the two real plays from this repo.** That needs the tracking files and the marks made by hand, which aren't included. The steps above make the same files for your own play. To check the call without any footage, run `python -m replay4d.dives`.

Check the `.overlay.jpg` pictures it saves next to the clips. If the drawn lines don't sit on the paint, don't trust the result.

</details>

<details>
<summary><b>Work on the website</b></summary>

<br>

The page in `web/` is plain files with no build step. It works in Chrome, Firefox and Safari's engine, at phone and desktop sizes, but has not been tried on a physical phone. These need `pip install -r requirements-demo.txt` and `playwright install chromium webkit firefox`.

| Command | What it does |
|---|---|
| `python tools/check_page.py` | Opens the page in three browsers and five sizes, makes the call, plays both shots to the end, and checks the answer, the wipe, the camera, the keyboard and a missing file |
| `python tools/lineup.py footage/my-play/play.json` | Films the real clip beside the replay from the same camera, to check by eye that they line up |
| `python tools/pictures.py footage/my-play/play.json` | Makes the pictures on the page and above |
| `python tools/stage.py` | Films three computer-drawn plays, solves them from the clips, and writes the results with the truth beside them to `data/` |
| `python tools/slim_vendor.py` | Strips comments from the three.js files, after updating them |

</details>

## Accuracy and limits

**The play on the page.** Nobody measured the real play, so its true answer is not known. The first three checks are about the picture. They say nothing about distance from the camera, which is where the doubt is.

| Check | Result |
|---|---|
| Solved field lines against the painted ones, close shot | Within 0.8 pixels, about 0.4 cm |
| Runner's joints drawn back onto the close shot | 2.6 cm off, typically |
| Ball marks hidden from the program, then predicted | Half within 0.5 cm, 9 in 10 within 3.8 cm |
| Front of the ball when the arm hits the pylon | 11 cm short to 21 cm past the goal line, 9 times out of 10 by the program's own estimate |
| Ball over the goal line, inside or over the pylon, before his hand came down (NFL) | 96 of 100 rebuilds |
| The same before his arm touched the pylon (college) | 43 to 69 of 100 rebuilds |
| How much the pylon matters | Solved without that contact, the ball moves about 30 cm |

The rebuilds vary the ball's place by the error the program states for itself. The moments when his arm hit and his hand came down were read off the film by eye. The rules are Rule 3 and Rule 11 of the 2026 NFL rulebook, and Rule 4-2-1 of the NCAA's.

Both shots were taken from the same press box. Seen from the pylon they are about 1 degree apart, so the second adds almost nothing. A camera along the goal line would shrink the range the most.

**Plays with more cameras.** A real broadcast dive was rebuilt from four camera angles. That footage isn't mine to share, so it isn't shown. The other three plays are computer-drawn with that runner's measured motion, and filmed by three pretend cameras. Their true distances are known. They are clean drawings with one runner, so they are easier than a broadcast. The program was given only the finished clips and a few marks on the field and the ball.

| Play | The call | Shoe to sideline, measured | Shoe to sideline, true | Ball, measured | Ball, true | Typical ball error | Typical joint error |
|---|---|---|---|---|---|---|---|
| Real dive, four cameras | Undetermined | 11 ± 15 cm inside | Not known | 2.12 ± 0.58 m to the goal line | Not known | Not known | Not known |
| Reach close to the pylon | Touchdown | 26 ± 9 cm inside | 24 cm inside | 9 ± 9 cm to the pylon | 10 cm | 1.7 cm | 5.9 cm |
| Reach well inside the pylon | Touchdown | 70 ± 8 cm inside | 69 cm inside | 19 ± 12 cm to the pylon | 20 cm | 2.0 cm | 5.5 cm |
| Foot down near the sideline | No touchdown | 26 ± 9 cm over | 27 cm over | 2.18 ± 0.34 m to the goal line | 2.34 m | 1.9 cm | 5.6 cm |

Each ± reaches across all the repeated rebuilds, 64 for the real play and 63 for the others. All three staged calls match the true answer. The errors count what two or more cameras saw.

In the real dive, the ball reached the goal line before anything touched down out of bounds in all 64 rebuilds. The nearest step was inside the sideline in 61 of 64 rebuilds, from 4 cm out to 26 cm in. The call is still "undetermined", because in 36 of 64 rebuilds a foot near the sideline was out of sight long enough to have touched the ground.

**Simulated dives.** The true answer is known because the dives are computer-made, so these are best cases.

| Test | Truth | Result |
|---|---|---|
| 12 pretend dives, 4 cameras each, joints as noisy as a network's | 4 touchdowns, 8 not | **8 right, 0 wrong, 4 undetermined** |
| 5 more with a step before the last one, 3 of them stepping out there | 2 touchdowns, 3 not | **4 right, 0 wrong, 1 undetermined** |
| 90 where a foot taps out of bounds while hidden from every camera, for 1 to 5 frames | No touchdown | **0 called a touchdown** |
| 40 clean touchdowns, last step 20 to 32 cm inside, the one before 8 to 35 cm | Touchdown | **31 called**, 9 undetermined |

Still open:

- **No real play with a surveyed answer has been tested.**
- The page shows the runner, the nearest defender and the closest official. The others on the field are not rebuilt.
- The call covers only the part of the run the cameras saw. If a runner near the sideline has a foot that no camera sees for 1.5 frames (50 ms) or more, that counts as doubt, never as "in". A shorter tap can still be missed: in 24 more simulated dives, one 17 ms tap out of bounds was called a touchdown.
- The call does not judge whether the ball was held firmly, or any foul.
- Agreement between cameras is not proof. A mistake shared by all of them would not show up.
- While the ball is under the runner, its place is worked out from before and after.
- Fingers and faces are made up. The way the pylon falls was read off the film by eye.
- Only plays at a goal-line corner have been tried, plus one catch at a sideline. Marking the field and the ball is still done by hand.

[More results](docs/results.md): simulated passes, and why some dives stayed undetermined.

## The story

Four camera angles of one dive wouldn't line up, by as much as 40 cm, and the reason turned out to be a replay that changed speed halfway through: [the build log](BUILD_LOG.md) has the whole story.

## Credits

**Built here:** finding the cameras, following them, lining up the clocks, the 3D solver, the ball's outline, the call and the replay page.

**Built on:** [RTMPose and YOLOX](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) to find people and joints, [three.js](https://threejs.org) to draw, [MakeHuman](https://github.com/makehumancommunity/makehuman) for the player figure, a CC BY helmet from Poly Pizza, and NumPy, SciPy, OpenCV, ONNX Runtime and Matplotlib. The footage is from [a game film](https://www.youtube.com/watch?v=xRqY7gsTHyo) by Stevenson University Athletics, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), cut, cropped and drawn on. [CREDITS.md](CREDITS.md) lists every author and license.

This is a personal project, not affiliated with or endorsed by the schools shown, the NFL, its teams or any broadcaster.

[MIT](LICENSE) © 2026 Darioush Clapp, except the footage and what is made from it.
