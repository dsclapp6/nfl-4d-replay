# More results

The main results and the limits are in the [README](../README.md#accuracy-and-limits).

## Simulated passes and drawn plays

The true answer is known because these are computer-made, so they are best cases.

| Test | Truth | Result |
|---|---|---|
| Simulated pass | 5 cm inside the line | 5.0 ± 1.4 cm, called in |
| Simulated pass | 2 cm inside, and 2 cm out | 2.0 ± 1.4 cm each, too close to call |
| Simulated pass, cameras 5 ms out of step | 5 cm inside | 5.0 ± 7.1 cm, too close to call |
| Drawn play: 3 cameras filmed it, 8 plays, from video to ball path | Ball at the goal line | Off by 1.2 cm downfield, 0.5 cm sideways and 0.6 cm in height typically; 2.5 cm at worst |

- The simulated pass shares only the camera geometry with the real dive. Its ±1.4 cm says nothing about the dive, whose own uncertainty is the spread in the [README's table](../README.md#accuracy-and-limits).
- The simulated ball loses 10 to 20% of its speed to the air, as real passes do. A fit that ignored this could turn a ball landing in into a confident "out", so the fit measures the drag too.

## Why some simulated dives stayed undetermined

This covers the 17 dives that `python -m replay4d.dives` rebuilds. In three of the undetermined dives, a hand lands out of bounds a moment before the ball arrives. Between 39 and 59 of 64 rebuilds got that right, and a call needs 61. The other two are true touchdowns. In one the foot lands only 12 cm inside: 57 of 64 said touchdown. In the other the trailing toe drags close to the line: 41 of 64 said touchdown, and in 18 the program could not rule out a touch out of bounds. These dives test the clocks, the bodies and the call, but not the networks or the marking of the field. The script for the 90 hidden taps and 40 clean touchdowns is not in this repo; the self-check covers the rule itself.

## The website

The sample play is computer-made and filmed by three pretend cameras, so the truth is known. It is the real dive moved 1 m infield, with each planted foot held still on the ground: a clean touchdown, with the nearest shoe edge 102 cm inside the sideline.

| Test | Result |
|---|---|
| Sample play, three angles, in Chromium, Firefox and WebKit | Called a touchdown in all three, by 62 of 63 rebuilds. Foot measured 89 to 123 cm inside. Joints typically 6 cm off, ball 4 to 5 cm |
| Sample play, one angle at a time | Joints typically 13 to 35 cm off, ball 16 to 50 cm. No call is made from one angle |
| Page against the same code on a desktop, same frames (measured on the earlier sample) | Joints differ by 0.3 cm typically, ball by 1.1 cm |

### Visitors' own clips

The website took visitors' clips until December 2026. They failed too often, so that option is gone. The code is still here, as an experiment.

| Test | Result |
|---|---|
| 6 single broadcast angles it was not tuned on | 2 rebuilt, 4 stopped with a reason |
| 2 pairs of broadcast angles it was not tuned on | Both stopped, because the angles did not agree well enough |
| Final count: a list of 12 broadcast angles, fixed before starting. To stay, 10 had to give a believable replay and none a wrong one | Missed, so stopped after 4 were tried. None gave a believable replay: 1 came out reversed, 1 lost the reach to the pylon, 2 stopped with a reason. Some of these angles were also in the test of 6 |
