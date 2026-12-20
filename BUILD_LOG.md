# Build log

How this was built, in the order it happened, including the parts that went wrong.

## 1. Start where the truth is known

Real football footage comes with no answer key, so the first version was a simulation: a pass landing 5 cm inside the sideline, filmed by four virtual cameras. The program only gets noisy pixel positions and has to work backwards to where the ball landed.

It does that in three moves:

1. **Where is each camera?** Field markings have known positions. If you know where enough of them appear in a picture, only one camera position and zoom explains it.
2. **Where is the ball?** Each camera gives a line of sight to the ball. Two or more lines cross at the ball.
3. **When did it land?** Cameras take separate pictures, and the landing usually falls between two of them. Fitting a smooth falling curve through the ball's positions fills the gap.

Repeating this 300 times with different noise gave an error of about 1.4 cm. Putting the cameras just 5 ms out of step made it 7.8 cm. A fast ball covers a lot of ground in 5 ms, so timing became the thing to worry about.

## 2. Real footage, and one corner of the field

The real test is a player diving at the pylon, shown live and then in slow-motion replays from other angles. None of the cameras show enough of the field to use the simulation's method directly, but they all show the goal-line corner: the pylon, two thick lines and some short yard marks.

You click those marks once per shot. Clicks are only good to a few pixels, so the program then slides its model of the corner until the drawn lines sit on the painted ones.

**What went wrong:** the corner looks almost the same in a mirror, so some solutions put the camera on the wrong side or underground. The program tries both versions and rejects the impossible ones. Very long zoom shots look nearly flat, which broke the usual first guess, so it also tries cameras standing all around the corner.

## 3. Cameras that move

Broadcast cameras pan and zoom constantly. Solving one frame isn't enough, so the program follows the paint from frame to frame and updates the camera's direction and zoom each time. It assumes the camera stays in one place.

**What went wrong:** it gave up at the first blurry frame, which cut the live shot off just before the ball arrived. Now it gives up only after five bad frames in a row.

## 4. Finding the clock

A replay might be slowed down 2 times or 9 times, and nothing on screen says which. The ball answers the question. At the right speed and starting point, the sight lines from two cameras meet at the ball in every frame. At the wrong ones they miss each other. The program searches for the timing where they miss least.

**What went wrong:** matching each replay to the live shot separately sometimes settled on a speed that was plainly wrong. A picture strip with every camera lined up at the same moment showed it at once: one camera had the ball nowhere near the pylon. The program now compares the replays with each other too, and tries several starting points. The picture strip is still saved on every run, because it is the quickest way to catch a bad answer.

## 5. How far to trust it

The first answer looked precise: the ball crossed over the pylon, 11 to 16 cm outside the sideline. Then the stress test repeated the work 18 times with less data and more noise:

- **When** it reached the goal line barely moved. Every run agreed to within about one live frame.
- **Where across the field** moved from 25 cm outside the sideline to 25 cm inside.

So the first answer was more confident than it deserved. The timing holds. The sideways position doesn't, and the results now say so.

A likely reason is the geometry. The live camera is about 180 m away, so a tiny pixel error becomes centimetres on the field, and the other cameras only partly make up for it.

## 6. Writing the solver instead of borrowing it

The camera solver first came from OpenCV. The one here was written from scratch and tested against it on 160 simulated views, where the two matched in accuracy. Video reading, edge finding and drawing shapes still use libraries, because rewriting those would not make the result better.

## What would make it better

- A second sharp, close camera that sees the ball across the field. That is what the sideways position needs.
- Tracking hands and feet, since a ruling also depends on whether the player was already out of bounds.
- A play with a surveyed answer to check against.
