# Build log: NFL 4D Replay

How this was built and what went wrong along the way. For what it does and how to run it, see the [README](README.md).

![The rebuilt dive, frozen just before the ball reaches the pylon](demo/still.jpg)

## The idea

When a player dives at the pylon, TV shows it from several angles. Each one is flat, and each hides something. Together they hold enough to rebuild the moment in 3D and look at it from anywhere, including places no camera stood.

The question is whether that rebuild can be good enough to check a call, and honest enough to say when it can't.

## How it works, in everyday terms

**The field is the ruler.** A goal line is 8 inches wide, a pylon is 18 inches tall, and the short marks beside the sideline are a yard apart. If you know where those appear in a picture, only one camera position and zoom explains it.

**Two sight lines make a point.** Each camera tells you the direction to the ball, but not how far away it is. Where the directions from two cameras cross, that's the ball. The same works for a knee or a hand.

**The play is its own clock.** Nothing on screen says how much a replay is slowed down. But the sight lines only cross if both pictures show the same instant, so the program searches for the timing that makes them cross.

**Doubt is measured.** The whole thing is rebuilt 20 times, leaving out one camera at a time and then nudging every input by about as much as it could be wrong. If the answer flips, there is no answer.

## What went wrong

### Starting with real footage would have hidden the errors

Real football has no answer key. So the first version was a simulation: a pass landing 5 cm inside the sideline, filmed by four pretend cameras. It came out right to about 1.4 cm. Then the cameras were put 5 thousandths of a second out of step, and the error grew to 7.8 cm. That was the first sign that timing would matter more than anything else.

### The corner looks the same in a mirror

A goal-line corner and its mirror image look nearly identical, so early solutions put cameras on the wrong side of the field, or underground. The program now tries both and throws out the impossible one.

### Following the paint lost the close-up

TV cameras swing and zoom all the time. At first the program followed the painted lines from frame to frame, which failed whenever a close-up showed only a few of them.

The fix was the grass. Thousands of small points on the ground are followed instead. They are very exact from one frame to the next but slowly drift, while the paint is rougher but never drifts. Using both together works.

### The yard marks weren't where the rulebook puts them

The cameras kept disagreeing by a little. The short yard marks beside the line were 14 cm further along than the rulebook spacing predicts. The program now measures that offset for each field, with all cameras agreeing on one value. Some marks had also been labeled wrongly, which the painted yard numbers helped sort out.

### Players landed in two places at once

Two of the cameras are high up and more than 100 meters away. From there, the goal-line corner is a tiny target, and a small error in zoom looks almost the same as standing further back. The same defender came out in two different places depending on the camera.

Adding the big painted yard numbers as marks gave the far cameras something wide to hold on to. Defenders seen by both now land in the same spot, and the sight lines miss each other by a few centimeters.

### A fourth angle had been sitting unused

The first version used three angles and got the ball's sideways position wrong by up to 25 cm either way. A fourth shot from the same video had been set aside. It looks up the field from low behind the far end zone, so it sees sideways movement directly, which is what the others were bad at. With it, all four cameras agree on the ball to about 2 cm.

### The replay changed speed halfway through

With the ball solved, the player was still off by about 10 cm, and by as much as 40 cm in one shot. It looked like a camera error, but the drawn lines sat right on the paint.

The replay itself was the problem. One runs about 5 times slower than life, then drops to about 8 times slower just as the ball arrives, presumably to linger on the big moment. The program had assumed one steady speed.

Each replay now has a clock that can bend, fitted against the body as the *other* cameras see it. In the worst shot, the typical miss fell from around 35 cm to under 10.

### The foot that moved 17 centimeters

The last step decides a lot: if that foot touched the sideline, nothing after it counts. The first full run put the foot 6 cm *out*, with only 4 of 20 rebuilds saying it was in.

The pictures didn't agree. In the close-up, there is clearly green grass between the shoe and the white paint. The main cause was the low camera at the far end, which cuts the foot off at the bottom of the frame. The joint network doesn't know that. It guesses where the toes would be, and the solver believed it.

Two changes followed. Joints at the edge of the picture are now ignored, and a planted foot is measured as one still point using every frame that shows it. The foot moved to 11 cm *in*, with 17 of 20 rebuilds agreeing. Each camera that sees the foot properly puts it 13 to 26 cm in when used alone.

That is a change made after seeing a result, so it deserves suspicion. The reason for it is visible in the picture, and the rule of 19 out of 20 stayed where it was. That rule still isn't met.

### Was it a touchdown? (still open)

Half of the question has an answer. The ball reached the pylon before anything touched down out of bounds in all 20 rebuilds, by about a tenth of a second. The free hand was still in the air.

The other half doesn't. In 3 of the 20 rebuilds the last step touches the sideline, so the program says "undetermined". One sharp camera looking straight along the sideline would probably settle it.

## What it taught

- **Time is harder than space.** The largest remaining errors came from treating two pictures of different moments as the same one.
- **A confident tool can be guessing.** The joint network gave an answer for a foot that wasn't in the picture. Checking what it could actually see mattered more than its score.
- **Look at the picture.** Nearly every mistake here was found by drawing the answer back onto the frame.
- **"Undetermined" is a result.** A replay that looks this convincing makes it easy to claim too much.

## What's next

- More plays, from different stadiums. One play can't show how often this works.
- A play with a surveyed answer, to measure real accuracy rather than agreement between cameras.
- Finding the field lines and the ball without any marking by hand.
