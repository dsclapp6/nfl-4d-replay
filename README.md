# NFL 4D Replay

Rebuild a football play in 3D, over time, from the replay angles a TV broadcast already shows, and measure what a referee wants to know: did the ball reach the goal line, when, and where?

[![The rebuilt ball path reaching the goal-line plane beside the pylon](demo/still.png)](demo/demo.mp4)

Click the picture for the [24-second demo video](demo/demo.mp4). It shows reconstructions only, no footage:

1. **Measured.** A real dive at the pylon, rebuilt from three broadcast angles.
2. **Synthetic.** A simulated pass near the sideline, where the true answer is known, so the error can be measured.

This is a personal project, not affiliated with or endorsed by the NFL, its teams or any broadcaster.

## Quick start

Needs Python 3.12 or newer. No footage required.

```bash
git clone https://github.com/dsclapp6/nfl-4d-replay.git
cd nfl-4d-replay
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m replay4d.synthetic     # simulate a play, rebuild it, make the call
python selfcheck.py              # check the maths against known answers
```

`replay4d.synthetic` films a simulated pass with four virtual cameras, then works only from noisy pixels: it calibrates each camera, rebuilds the ball, finds the landing spot and calls it in or out, 300 times over. Try a closer call or badly synced cameras:

```bash
python -m replay4d.synthetic --land-y -0.02   # 2 cm onto the line
python -m replay4d.synthetic --sync-ms 5      # cameras 5 ms out of step
```

To render the demo again: `pip install -r requirements-demo.txt`, then `python -m replay4d.demo`.

## How it works

| Step | Module | What it does |
|---|---|---|
| Split | `split.py` | Cuts a compilation into single-camera shots at hard cuts, wipes and dissolves |
| Mark | `click.py` | A window for clicking known field marks (pylon corners, painted lines) on one frame |
| Calibrate | `calib.py` | Solves the camera's position, direction and zoom from the marks, then snaps the model onto the real paint |
| Follow the camera | `track.py` | Carries that through every frame as the camera pans and zooms, by keeping the paint lined up |
| Follow the ball | `ball.py` | Tracks the ball, or the hand holding it, in each shot |
| Sync and rebuild | `sync.py` | Finds each replay's slow-motion speed and start, rebuilds the ball in 3D, and finds where it meets the goal-line plane |
| Stress-test | `stress.py` | Repeats the rebuild with worse inputs to see how far the answer moves |
| Re-view | `render.py` | Redraws the ground from viewpoints no camera had |

`geom.py` holds the shared camera maths and `corner.py` the field dimensions.

The [build log](BUILD_LOG.md) tells the story in plain language, including what went wrong.

Two ideas do most of the work:

- **The field is the measuring tape.** Painted lines and pylons have known sizes, so one frame showing the goal-line corner is enough to work out where the camera stood.
- **The ball is the clock.** Replays come at unknown speeds with no timestamps. At the right timing, the sight lines from different cameras to the ball meet at one point in space; at the wrong timing they miss.

## Results

### Synthetic pass (truth known)

Four simulated 60 fps cameras, 1 px marking noise, 1.5 px ball noise, 15% of views hidden:

| Test | Estimated distance inside the line | Call |
|---|---|---|
| Lands 5 cm in, cameras in sync | 5.0 ± 1.4 cm | In, all 300 runs agree |
| Lands 2 cm out, cameras in sync | −2.0 ± 1.4 cm | Too close to call (93% say out) |
| Lands 5 cm in, cameras 5 ms out of sync | 4.4 ± 7.8 cm | Too close to call (71% say in) |

Good sync matters more than anything else here: 5 ms of error is worth more than all the pixel noise.

### Real pylon dive (no ground truth)

One dive, three broadcast angles at 640×360. Each camera was solved separately, and all three agree on which corner they show and on where the yard marks start.

| Shot | Camera found | Marks fit to | Paint fit to |
|---|---|---|---|
| Live, long telephoto | about 180 m away, 31 m up | 2.1 px | 0.8 px |
| Replay from above the end zone | 27 m away, 7 m up | 1.4 px | 0.5 px |
| Low replay beside the pylon | 4.6 m away, 1.9 m up | 3.9 px | 1.4 px |

The ball was rebuilt at 53 moments. Around a smooth path the points scatter by 3 cm along the field, 6 cm across it and 2 cm in height.

| Part of the ball | Reaches the goal-line plane at live frame | Ball centre, outside the sideline | Height |
|---|---|---|---|
| Front tip, if it points forward | 172.1 | 13 cm | 49 cm |
| Front side, if it is sideways | 172.5 | 19 cm | 44 cm |
| Centre | 173.2 | 28 cm | 36 cm |

One live frame is 33 ms. The pylon is 10 cm wide, just outside the sideline, and 46 cm tall.

**How much to trust it.** `stress.py` redoes the timing and the path 18 times with parts of each ball track removed or noise added to all of them. Every run found a crossing, and across all of them:

| | Range over 18 runs | Verdict |
|---|---|---|
| When the ball's leading edge reaches the plane | live frames 172.0 to 173.1 (about 37 ms) | Stable |
| Height of the ball centre | 40 to 61 cm | Roughly pylon height |
| Distance from the sideline | 25 cm outside to 25 cm inside | **Not settled** |

So the rebuild says *when* the ball reached the goal line to about one live frame, but not *which side of the pylon* it crossed on.

### What this does not settle

- **Whether it was a touchdown.** The player's hands, feet and body are not tracked. In the low replay the free hand looks off the ground until just after the ball arrives, but that is a visual impression, not a measurement. If it touched out of bounds first, the play was already over.
- **Whether the ball was over the pylon.** The sideways range above is several times wider than the pylon. The footage shows the ball hitting the pylon; the 3D alone can't prove it.
- **Which way the ball pointed.** It is treated as a ball of the right size, which is why the table gives a range.
- **Absolute accuracy on real footage.** Scatter and fit error show that the cameras agree with each other. They don't show that the answer is right, and nothing here was checked against a surveyed play.

## Use your own clips

Footage is not included, because it isn't mine to share. Put clips you have the right to use in `footage/`, which git ignores. A play needs the live shot and at least one replay from a different angle, each with a clear frame showing the goal-line corner. Run everything from the repo root.

```bash
python -m replay4d.split footage/my-play.mp4                          # if the angles are in one video
python -m replay4d.click footage/my-play/shot_000.mp4 --frame 166     # once per shot; opens a window
python -m replay4d.calib footage/my-play/*.clicks.json                # check the .overlay.jpg files
python -m replay4d.track footage/my-play/*.calib.json
python -m replay4d.ball  footage/my-play/shot_000.f166.calib.json 350 147 \
                         footage/my-play/shot_001.f130.calib.json 412 163   # ball's pixel in each marked frame
python -m replay4d.sync  footage/my-play/shot_000.f166.calib.json \
                         footage/my-play/shot_001.f130.calib.json           # live shot first
python -m replay4d.stress footage/my-play/shot_000.f166.calib.json \
                          footage/my-play/shot_001.f130.calib.json          # how far to trust the answer
python -m replay4d.render footage/my-play/*.calib.json                # optional
```

Check two pictures before trusting a number: in `*.overlay.jpg` the drawn lines must sit on the paint, and in `*.sync.jpg` every camera must show the same moment in each column.

Known limits:

- Only plays at a goal-line corner, because calibration uses the pylon and the lines around it.
- The ball tracker looks for a red glove or a brown ball. Change `red_mask` in `ball.py` for other colours.
- The TV graphics ignored during calibration are set for one network's layout (`MASKS` in `calib.py`).
- Cameras are assumed to pan and zoom from a fixed spot with no lens distortion. A moving cable camera adds some error.

## Built with

The geometry, calibration, tracking, sync and 3D drawing are written from scratch on [NumPy](https://numpy.org) (BSD). The calibration solver replaced OpenCV's after matching its accuracy on 160 simulated views. Libraries do the rest: [OpenCV](https://opencv.org) (Apache 2.0) for video, edge detection, blob finding, template matching and drawing; [Matplotlib](https://matplotlib.org) (its own BSD-style licence) and [Pillow](https://python-pillow.org) (MIT-CMU) for plots and text. Only the demo uses [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) (BSD), which downloads an FFmpeg binary under the GPL. It runs as a separate program and is not part of this repo.

## Licence

[MIT](LICENSE) © 2026 Darioush Clapp
