# Story studio

Funny "Am I the jerk?" cartoon videos for a new TikTok account. Separate from `video_studio/`, which it never touches.

**Status:** step 1, waiting for the owner to pick an art style and an account name.

- `styles/` draws the same wedding scene in four styles: `node styles/sheet.js [marker,water,pad,court] [seed]` writes to `styles/out/`. A different seed redraws every line slightly, which is how the line will move in video.
  - `draw.js` hand-drawing core and our own lettering · `pens.js` the four styles · `cast.js` the characters · `scene.js` the scene
- `styles/more/` a second batch of eight styles where the characters, layout and lettering are redrawn for each one: `node styles/more/sheet.js [crayon,medieval,midcentury,kawaii,linocut,comic,gag,chalk]`. The owner knows them as numbers 5 to 12; the first four (marker, water, pad, court) are 1 to 4.
- `styles/three/` four real 3D looks, numbers 13 to 16 (movie, clay, vinyl, felt): `styles/three/setup.sh` once, then `node styles/three/shot.js [names] [passes] [scale]`. Mouths are real openings that can change shape. `time.js` measures seconds per video frame. Measured 2026-12-28 at 6 passes, scale 0.667: 3 to 5 s a frame with two or three characters, 6 to 8 s with all five, so a 75-second video at 12 drawings a second takes about 1 to 2 hours to draw. The flat styles take 0.1 to 3 s.
- `inbox.md` the owner's pasted dilemmas, summarized.

The cast plays different parts in each story: **Judge Crumb** (pigeon in a powdered wig, the host), **Dot** (tiny, big curls, always sure she is right), **Boyd** (did it, would do it again), **Lorraine** (a gasp for every occasion), **Walt** (slow, tall, mostly moustache). All are original.
