# The Alt Signal logo

The alt cube: a block reading "alt", linked in a chain, with rising bars and a signal.

- `logo.svg`, `logo.png`: the logo on violet, 1080x1080. TikTok's circle crop trims the outer part of the two side cubes and nothing else.
- `colors/`: the logo on each website color. The website's color follows how many of the five signals are on: violet none, blue one, teal two, green three, yellow four, orange all five.
- `logo-animated.mp4`: 3.5 second vertical version with sound, for the end of a video.
- `ideas/`: earlier takes, with an A in place of "alt". Not in use.
- `endings/`: the same animation opening on each other video color. `build.py final` adds the right one to every video.
- `source/`: `make.sh` redraws `colors/`, `logo-animated.mp4` and `endings/`. The videos' template is locked to these files, so run `build.py lock` after a change the owner asked for.
- `source/site.js` draws the website's copies (icons, header mark, share image mark) into `app/`.

Colors: violet `#a9a3ea`, blue `#7cb4f4`, teal `#55cbc9`, green `#86d072`, yellow `#f6c52e`, orange `#ff7d47`, ink `#211b45`, white.
