# Build log: Football 4D Replay

How this was built and what went wrong along the way. For what it does and how to run it, see the [README](README.md).

![A staged dive rebuilt in 3D, with the measured path of the ball](web/pictures/rebuild.webp)

## The idea

When a player dives at the pylon, TV shows it from several angles. Each one is flat, and each hides something. Together they hold enough to rebuild the moment in 3D and look at it from anywhere, including places no camera stood.

The question is whether that rebuild can be good enough to check a call, and honest enough to say when it can't.

## How it works, in everyday terms

**The field is the ruler.** A goal line is 8 inches wide, a pylon is 18 inches tall, and the short marks beside the sideline are a yard apart. If you know where those appear in a picture, only one camera position and zoom explains it.

**Two sight lines make a point.** Each camera tells you the direction to the ball, but not how far away it is. Where the directions from two cameras cross, that's the ball. The same works for a knee or a hand.

**The play is its own clock.** Nothing on screen says how much a replay is slowed down. But the sight lines only cross if both pictures show the same instant, so the program searches for the timing that makes them cross.

**Doubt is measured.** The whole thing is rebuilt 64 times, leaving out one camera at a time and then nudging every input by about as much as it could be wrong. If the answer flips, there is no answer.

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

### The simulation had no air

The first simulated pass flew as if in a vacuum. A real pass loses 10 to 20% of its speed on the way. A tester added an 11% loss, and a ball landing 5 cm *in* was called *out* in 99% of runs: a confident wrong answer.

The simulation now slows the ball down, and the fit works out how strong the drag is along with the path. The same 5 cm comes back as 5.0 cm at 10, 15 and 20% loss. The program also says "too close to call" whenever the doubt reaches across the line, which is what it does for a ball 2 cm in or out.

### Drawing the footage found a bug in the cameras

The self-check tested the math but never looked at a picture. So there is now a small program that *draws* a play as three cameras would film it: grass, paint, pylon, slow motion and all. Since it drew the play, it knows every answer.

The first result was bad. Even with perfect marks, some cameras drifted by 3 to 4 pixels. The program pulls its drawing of the field onto the real paint, and paint that left the edge of the picture counted as a miss. The cheapest way to avoid that was to shrink the field until everything fitted. Paint near the edge is now left out. The worst sideways error went from 5 cm to 2.5, and the real dive was rebuilt with the corrected cameras.

### The self-check that missed almost everything

To test the tests, faults were planted in the code one at a time. The old self-check noticed 1 of 18, a later version 5 of 25, and the next 28 of 40. Each fault that slipped through then got a check of its own, and all 40 are now noticed. The seven faults added with the two step fixes below are noticed too. That says the checks cover these 40 mistakes, not every mistake. The self-check now also runs the drawn play, follows a pretend player and checks that the repeated rebuilds really are disturbed. Writing those checks turned up a crash: a rebuild where no camera saw the ball stopped the program instead of counting against the call.

### A step that wasn't one

On pretend dives with a known answer, even clear touchdowns came out "undetermined". The doubt wasn't too large. In some rebuilds, the trailing foot seemed to pause for a sixtieth of a second while already in the air, and the program took that for the last step.

A sprinter's foot stays down for 80 thousandths of a second or more, so anything under 50 no longer counts. No limit was loosened, and the clear touchdowns are now called. Over 12 pretend dives the score is 9 right, none wrong and 3 undetermined. Those three are the hardest kind, where a hand lands out of bounds just before the ball arrives.

### The step before the last one

The program used to judge only the last step before the dive. A tester made up three dives where the runner stepped 12 to 20 cm out of bounds one step *earlier* and then came back in. A runner who does that is already down. The program called all three a touchdown, in 63 or 64 of 64 rebuilds.

Now every step with the ball in hand is judged, and the one nearest the sideline decides. The same three dives come back as "no touchdown" in 64 of 64.

Two kinds of doubt also count now. A foot that was out of sight near the sideline for long enough to take a step can no longer pass as "in". Neither can a touch out of bounds that was too short to be called a step. Either one blocks a touchdown.

At first that caution went too far. A clear touchdown came back undetermined, because in a third of the rebuilds the trailing foot swept over the sideline in the air, slowed down sideways for an instant, and was taken for a touch. A foot that touches the ground stops moving up and down. This one never did. So a short stop now counts only if the foot also settles, and that dive is a touchdown again in 64 of 64. I set that rule after seeing this dive.

The caution still has a price. Two made-up touchdowns are now undetermined. In one the trailing toe really does drag close to the line. In the other the foot lands only 12 cm inside, and 57 of 64 rebuilds said touchdown where 61 are needed. Over all 17 made-up dives the score is 12 right, none wrong and 5 undetermined. The real dive didn't change: 58 of 64. None of this helps with what no camera saw. A step out of bounds before the clip starts still goes unnoticed.

### The tap nobody saw

The tester then hid a foot from every camera and had it tap out of bounds in the dark, for a thirtieth of a second. Two such dives came back as touchdowns, one of them in all 64 rebuilds.

The program was supposed to notice a foot that goes unseen for too long. But it treated each sighting as if it lasted a little before and after the picture, so a gap of two and a half frames looked like one and a half. Now the gap runs from one real sighting to the next. That alone wasn't enough, because the longest gap allowed was still 2.4 frames. It is now 1.5.

| Made-up dives, all new | Old rule | New rule |
|---|---|---|
| 90 hidden taps, unseen for 1 to 5 frames | 17 called a touchdown, all wrongly | 0 |
| 24 hidden taps, unseen for 0.8 to 1.4 frames | 5 | 1 |
| 40 clean touchdowns | 32 called | 31 called |

I chose the 1.5 on the first 54 taps and 20 touchdowns, then ran the rest. The tap that still gets through lasts a sixtieth of a second, half the time between two pictures.

The real dive is still undetermined, and the nearest step is still inside in 58 of 64 rebuilds. But only 36 of them now say touchdown, down from 58. The left foot goes unseen for about two and a half frames, two strides before the dive. It is about a meter inside, so it probably didn't touch out. The program doesn't try to argue that away.

### Putting it on a website

The method is Python, and a web page can't normally run Python. Rewriting it would have meant two versions that slowly drift apart. So the page loads a Python that runs inside the browser, and uses the very same files. On the same frames, the two put the joints 0.3 cm apart.

The first replays were nonsense: the player never moved. Every picture sent to the program was the first frame of the clip, because the test server couldn't jump to the middle of a video. The browser didn't complain. It showed the wrong frame. The page now checks that every jump landed where it should.

Then it was far too slow whenever the page was in a background tab, at about a second per picture. Browsers slow down hidden pages on purpose, so that work moved to a helper that isn't slowed down.

Firefox found another hole. It shows colors slightly differently, just enough that the cut between two angles of the same green field went unnoticed. A cut now also counts when the colors change a little less but the whole picture jumps.

Real clips were humbling. Out of six single broadcast angles it had never seen, two worked. The other four stopped. In one, too little of the field was in view. In another, no hand could be found near the ball. Two pairs of angles both failed to agree well enough. The page says why it stopped instead of showing a replay it doesn't trust.

### Making the page feel like a replay

The first page explained too much. Now it opens on the dive at real speed, stops time as the ball meets the pylon, and swings the camera round it. Then the visitor takes over. The call is one big word with the margin beside it.

Amber stripes used to mark guessed body parts, and they looked like a glitch. Those parts are now faded gray.

The first load was about 960 kB. A third of that was the 3D library, much of it comments meant for programmers. Removing them brought the load to about 770 kB, and a finished frame came out identical, pixel for pixel. It has since grown back to about 930 kB.

### A sample that ends in a call

The opening replay ends in "Too close", and so did the first sample. A visitor could try the site twice and never see it decide anything. The rules weren't the problem, so the sample changed and they didn't.

The new sample is the same dive moved 1 meter infield, a clear touchdown. Moving it wasn't enough. The program still held back, because the trailing foot was hidden from both pretend cameras for a moment. They were moved, and a third was added.

Next, a few rebuilds couldn't find a step at all. The dive was measured from real footage, and its planted feet slid and floated by a few centimeters. In the sample they now stay still, on the ground. That version was called a touchdown in Firefox and WebKit but not in Chromium, so it was thrown out. Closer camera views, which measure the field better, settled it: Chromium, Firefox and WebKit now all say touchdown, in 62 of 63 rebuilds. The truth is 102 cm inside, and they measure 89 to 123 cm.

The real dive still opened the page, and it was still too close to call.

### Two faults a visitor found

- **"Can't rebuild this one."** Someone opened a clip of their own, left it halfway, then pressed the sample. The page kept the abandoned clip and tried to rebuild it along with the sample. Every earlier test had started from a fresh page. The page now tells the engine exactly which clips belong to the play.
- **The man in the background.** He was a sideline official, drawn as a player in a helmet, along with two staff. Anyone who covers less than two metres per second over the play is now left out.

### Taking "Use your clip" off the page

The page let visitors bring their own clip, and I wanted to know how often that works. Before looking, I set a bar: a fixed list of 12 broadcast angles, at least 10 of them giving a believable replay, and none wrong.

It missed. The count stopped after four clips, because by then it couldn't pass. One replay came out as a mirror image of the play. In another, the runner kept the ball at the chest instead of reaching for the pylon. The other two stopped, because no hand could be found near the ball.

The wrong one came from the oldest problem in this log. A goal-line corner and its mirror image look alike, so the program works out which one it is seeing. It then solves every play as if it were the same corner, and nothing turned the finished replay back. The runner ran with the sideline on the wrong side.

So the option is gone, and the page is now the dive and the sample. The code that rebuilt visitors' clips stays in the project as an experiment.

Testing the page by wandering around turned up three ways to get stuck. If the engine crashed after starting, the page waited forever. Pressing Cancel while the sample was loading was undone a moment later. If the 3D code didn't arrive, the page said "Loading" for good. All three now end in one sentence and a button.

### Starting the page over

The page asked a visitor to wait three minutes while their own browser rebuilt a play. Few would. It also never showed the footage and the replay together, which is the first thing anyone wants to compare. So the browser version of the program is gone, and the page opens on saved results: footage on the left, the 3D replay on the right, one time bar for both.

That needed footage I'm allowed to publish, and none of the broadcast clips are. The new clips are drawn by the page's own 3D code, using the motion measured from the real dive. Three plays are staged with it. In two of them the ball passes inside the pylon, once by a hand's width and once well clear. In the third, at the opposite corner, a foot lands over the sideline first. Then the program gets the finished clips and has to find everything again.

The opposite corner was on purpose. The reversed replay described above had never been fixed. The program now remembers which corner it saw and turns the finished replay back, cameras included. It also refuses a play when its clips disagree about the corner. The self-check covers both.

A tester was asked whether a play was a touchdown. The page answered with how far the foot was inside the sideline, and they found that odd, because a touchdown is about the ball reaching the goal line. They were right: the page never said which rule it was applying. It now states the rule, draws the goal-line plane and the measured gap in the replay, and names the deciding moment on the time bar.

Knowing the true answer paid off three times. In the first clips of the close play, the blue markers that the replay uses for the goal line had been drawn into the footage itself, so it was filmed again. In the play at the opposite corner, the solved joints were 28 cm off, far worse than in the other two. The solver was right and the footage was wrong. Mirroring the runner had swapped left and right without renaming the hands and feet, so the runner had been drawn back to front. After filming it again, the error fell to about 5 cm.

The third was in the call. The page said how far the ball was from the goal line when the foot landed, and the true distance fell outside the range it gave. The program was timing the landing from when the shoe stood completely still, a frame and a half after it came down. It now reports the whole span, from when the shoe comes down low to when it is still. The range is wider, and the truth is inside it.

### Bringing the real play back

A second tester pointed out that the accuracy was circular: every play on the page was a drawing, measured against its own drawing. The real dive had only a sentence in the results. It is now the first play on the page, with its real answer, "undetermined".

I still can't publish a frame of the broadcast. But what the program took from each camera is mine: where it placed the field lines, which joints it used and where it saw the ball. Those are now drawn on plain green, one film per camera, in place of the footage. Where few joints are drawn, the program had few to go on.

The other changes came from the same test. The crowd was thousands of colored dots, which looked like static, so it became a plain dark bank and the staged plays were filmed and solved again. The jersey and pants met in a zigzag along the triangles of the body model, which looked like one cutting through the other. They now end along a straight line. And the results table showed the true distance beside a range while the demo showed the measured one, so the two never seemed to agree. The table now has a column for each.

### Piles, and a correction

The next plan was the hardest case: a ball that disappears under several players. A new part of the program keeps thousands of guesses about where the ball could be. Cameras that see it pull the guesses in. Cameras that are blocked rule out every spot they can see. Hands, gravity and ordinary limits on motion do the rest, forward and backward in time.

On 24 simulated piles kept aside for the test, the middle guess was typically 6 cm off (8 on average). Drawing a line between the last and next sightings was 16 cm off (27 on average). The region said to hold the ball nine times in ten held it 89% of the time. It named the right player as the holder in 74% of the frames.

It was also the wrong case. "Pile-up" had meant several players around one close call at the edge of the end zone: a leap for a pass near the line, or a dive at the pylon. Those are the plays that go to review. The pile work stopped there. The method stays, for a ball that is hidden for a moment behind a helmet or an arm.

### Fitting the ball

The replay had the ball a few centimeters away from where the footage showed it. The reason was simple. The program had been following the middle of the glove and the ball together, because both are the same color blob from far away.

It now draws a football-shaped outline, with a length, a width and a tilt, and moves it until its edge lies on the edge in the picture. All four cameras share one ball. Drawn back over the footage, the middle of the ball is typically 1 cm off in three cameras and 0.3 cm in the closest one. The two close-up cameras couldn't be placed well from the paint they showed, so the ball and the pylon now help to place them.

The pylon turned out to be smaller than the rulebook says: about 9 cm wide and 42 cm tall. It also stood 7 cm outside the corner.

Played slowly, the ball jumped 14 cm sideways in one sixtieth of a second, right at the goal line. The fit had been allowed to push the ball harder than any arm can. With a limit near what an arm can do, the jump is gone and the outline fits just as well.

One early version put a camera 150 m away, outside the stadium. The picture matched, so no number complained. Looking at the camera's position did.

### Laying the replay over the footage

A film for each camera now shows the original with the lines, joints and ball drawn on it. It then wipes to the 3D play, drawn from the same camera on the same frame, lets go of the camera and flies around the play. A beam runs straight down from the ball's outline to the grass, with its distance from the lines given as a range. When the ball reaches the goal line, it is 6 to 12 cm past the inside edge of the sideline and still in the air.

These films contain broadcast footage, so they aren't published.

### Looking for a play I can show

The page needs a real clip with at least two angles of the same close play, and a license that allows sharing it. Most football online fails the second test, and most of what passes has one angle. Two clips came close. One is a dive at the pylon, but both cameras stand on the same side. The other is a one-handed catch at the sideline, seen from the press box and from behind the end zone, about 90 degrees apart. That one is next.

### A dive filmed from one side

The dive I can show was filmed twice, from the same press box. Seen from the pylon, the two cameras are about 1 degree apart, so crossing their lines of sight says almost nothing about distance. The ball could be off by a meter toward the goal line.

One close view still says a lot. It shows the ball's direction and tilt to about half a centimeter. The missing distance comes from what the runner touches: a shoe planted on the turf, a forearm that hits the pylon, an elbow that lands. I tested how much the pylon matters by solving the play without it, and the ball moved about 30 cm. So the range on the grass is long along the line of sight, and longer still away from that moment.

When the arm hits the pylon, the front of the ball is somewhere between 21 cm past the goal line and 11 cm short of it. The clip can't settle where the ball was at that moment.

I also hid a third of the ball marks at a time and predicted them from the rest. Half of the predictions were within 0.5 cm in the picture, and 9 out of 10 within 3.8 cm. The worst came at the ends of the clip.

### A one-handed catch at the sideline

Three shots show this catch, two from the press box and one from behind the end zone. Seen from the ball, those two spots are 79 degrees apart, so this time the cameras really do fix the distance.

The press box view shows both painted rings on the ball, which gives its tilt in every picture. From behind the end zone the ball is a dark smudge about 10 pixels wide, but that is enough to place it. As a check I hid that view and let the catching hand stand in for it. The ball moved by 6 cm in a typical picture and 14 cm at most.

At first the ball sat a quarter of a meter off in the end zone view. My program put it between both hands, and this receiver used one. The play now says which hand has it.

The foot that comes down with the ball lands 55 to 82 cm inside the sideline, so the catch is in bounds. It wasn't a close call. The clip is from a broadcast I may not share, so it isn't published.

### A ball nobody holds

My test catches were wrong in a telling way. When a ball popped out of the hands, the estimate lost it by meters, because it treated a flying ball like one stuck in a pile. Now a loose ball away from everybody only falls. In simulated catches with made-up errors, the hidden ball is off by about 3 cm in half of the frames, against 10 cm for a straight line between sightings. The stated 90% range holds the truth 87% of the time overall, but only 77% while the ball is in the air. Those are simulations and say nothing about real film.

### One picture, two ways to look at it

The page used to have the footage on the left and the replay on the right, with line drawings where I couldn't show the film. Side by side, nobody can check whether they agree. Now they lie on top of each other, drawn from the same solved camera, and a handle wipes between them. If a foot or a line is off, it shows at the edge of the wipe.

Dragging the replay lets go of the filming camera. That camera stood about 60 meters away with a long zoom, and a close look around needs a wide lens a few meters off. Moving straight from one to the other made the players swell and shrink. The lens and the distance now change together, so the runner stays the same size on the screen while the background shifts.

Drawing the ball also showed a fault in the saved play. For the first few frames the ball flew in from 25 meters away, because the new fit was blended with an older path that had never seen the ball. It now starts where the fit starts.

Watching the page frame by frame turned up three more problems. In the wide shot the handle sat over a celebrating teammate, and the runner was only on the 3D side, so that shot is now enlarged around the runner. The official walked in front of the free camera just as the ball arrived, so anybody standing between that camera and the ball now turns to glass.

The third was in Safari's engine. After a jump to the pylon hit it kept the film frame from before the jump, and the page read out the ball's distance for the wrong moment. The page now takes the time from the film itself whenever it is paused.

The wipe also crossed while the film ran, so the diver was cut in half just when it mattered. The film now stops on the deciding picture, and the handle goes all the way over and back on that still.

In one close-up the drawn legs looked wrong at full stretch. The hips really do cross there, and the line that seemed to be a lower leg was the forearm behind it, drawn through an elbow nobody could see. The joints had been solved from the other cameras and drawn on every picture. Now a line is only drawn when that camera saw both of its ends.

### The rulebook settled what the camera couldn't

The page used to end on "this clip can't settle the call". That was true at the moment the runner's arm hits the pylon, but I had never checked that this was the moment that counts.

It isn't, in the NFL. Rule 3 says a runner is out when he touches anything on the boundary line except a player, an official or a pylon. So he had until his hand came down, about four pictures later, and the ball kept moving forward the whole time. I count only the first three, to be safe. By then it had broken the goal line in 96 of 100 rebuilds. College rules do put him out at the pylon, and there it was only 69 of 100.

Then someone looking at the page with fresh eyes noticed that the pylon is already bent in the picture I had marked as the hit. The hit falls between that picture and the one before, where the count is 43. So the college answer is "too close to call", with both numbers shown.

My first count jumped from 69 to 100 between two pictures. Each rebuild is meant to carry one error through the whole play, but the way I drew those errors could flip their sign from one moment to the next, so a rebuild that was short became one that was past. Drawing them another way fixed it, and the self-check now covers it.

The same reviewer found that the 3D pylon fell toward the field while the real one falls away from it. I had only ever drawn that fall. It now goes the way it does in the film.

The page now asks for your call first. After the wipe it goes to the goal line, where no camera stood, and a slider moves the ball through the other places it could have been.

A second reviewer said the best moment glitched: half the film snapped back just as the camera took off. The page had been jumping to the deciding moment and resetting the wipe in the same instant. Now the play runs on in slow motion while the camera flies, so you see the pylon go over on the way. The goal-line view also moved to the inside of the field, because from outside the falling pylon hid the ball. The runner's helmet was too big and his number too thin, which only showed up close, so both were redrawn to match the film.

Tested again, it had three new faults. Pressing Play after the answer showed an empty corner until the runner came through, so the camera now follows him while the play runs. The camera used to swing round behind his feet to the other side, and you lost track of which way he was diving; it now goes over the top. And a slider moved during that flight sprang back when it landed.

### Was it a touchdown? (still open)

Half of the question has an answer. The ball reached the pylon before anything touched down out of bounds in every rebuild, by about a tenth of a second. The free hand was still in the air.

The other half doesn't. The last step moved around as the method improved:

| Version | Nearest step inside the line | Answer |
|---|---|---|
| First full run | 4 of 20 rebuilds | Undetermined |
| Planted foot measured as one still point | 17 of 20 | Undetermined |
| Old cameras, glove and ball counted as doubt | 19 of 20 | Touchdown, by the narrowest margin |
| Corrected cameras, 64 rebuilds instead of 20 | 58 of 64 | Undetermined |
| Every step judged, not only the last | 58 of 64 | Undetermined |
| Ball fitted by its outline, close-ups placed again | 61 of 64 | Undetermined |

The third row is why there are now 64 rebuilds. With 20, one lucky draw decides the answer. The foot is most likely about 12 cm inside, but the rebuilds run from 4 cm out to 26 cm in. One sharp camera looking straight along the sideline would probably settle it.

## What it taught

- **Time is harder than space.** The largest remaining errors came from treating two pictures of different moments as the same one.
- **A confident tool can be guessing.** The joint network gave an answer for a foot that wasn't in the picture. Checking what it could actually see mattered more than its score.
- **Look at the picture.** Nearly every mistake here was found by drawing the answer back onto the frame.
- **"Undetermined" is a result.** A replay that looks this convincing makes it easy to claim too much.

## What's next

- More plays, from different stadiums. Most broadcast clips still get turned away.
- A play with a surveyed answer, to measure real accuracy rather than agreement between cameras.
- Finding the field lines and the ball without any marking by hand.
