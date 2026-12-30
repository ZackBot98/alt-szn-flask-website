# Story studio

Funny "Am I the jerk?" cartoon videos for a new TikTok account. Separate from `video_studio/`, which it never touches.

**Status:** the owner picked style 15, vinyl toys, on 2026-12-28. Step 2, one full video (`stories/family-photo/`), was remade on 2026-12-30 to follow the post closely, then again without the judge, and is waiting for the owner's answer. The style is not locked yet.

Three more videos were made on 2026-12-30 so the owner can judge the show: `raw-steak`, `heart-cakes`, `toilet-paper`. New regular: Milo. Quiet extra: Bea.

**To do before the style is locked:** a single raised finger can look rude in a freeze-frame, so give the pointing hand a thumb (`engine/cast.js`, arm `point`) and redraw the shots in `family-photo` that use it.

**Read `STORY_RULES.md` before writing any story:** stay true to the post.

- `build.py voice|check|preview|final <story>` makes a video, after `./setup.sh`. `final` takes about half an hour because every frame is drawn in 3D; it can be stopped and run again.
- `stories/<story>/` holds `script.txt` (who says what), `scenes.js` (what they do), `sfx.txt` (sounds) and `post.md`.
- `engine/` is the vinyl cast, props, stage, captions and sounds. `cast.json` gives each character a voice and a caption color.

- `styles/` draws the same wedding scene in four styles: `node styles/sheet.js [marker,water,pad,court] [seed]` writes to `styles/out/`. A different seed redraws every line slightly, which is how the line will move in video.
  - `draw.js` hand-drawing core and our own lettering · `pens.js` the four styles · `cast.js` the characters · `scene.js` the scene
- `styles/more/` a second batch of eight styles where the characters, layout and lettering are redrawn for each one: `node styles/more/sheet.js [crayon,medieval,midcentury,kawaii,linocut,comic,gag,chalk]`. The owner knows them as numbers 5 to 12; the first four (marker, water, pad, court) are 1 to 4.
- `styles/three/` four real 3D looks, numbers 13 to 16 (movie, clay, vinyl, felt): `styles/three/setup.sh` once, then `node styles/three/shot.js [names] [passes] [scale]`. Mouths are real openings that can change shape. `time.js` measures seconds per video frame. Measured 2026-12-28 at 6 passes, scale 0.667: 3 to 5 s a frame with two or three characters, 6 to 8 s with all five, so a 75-second video at 12 drawings a second takes about 1 to 2 hours to draw. The flat styles take 0.1 to 3 s.
- `inbox.md` the owner's pasted dilemmas, summarized.

The cast plays different parts in each story: **Dot** (tiny, big curls, always sure she is right), **Boyd** (did it, would do it again), **Lorraine** (a gasp for every occasion), **Walt** (slow, tall, mostly moustache). All are original.
