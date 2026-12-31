# Video studio

Makes the short vertical videos for the thealtsignal TikTok: voiceover, captions and animation, all generated, with no third-party footage. It is separate from the website and nothing in the Flask app uses it.

    ./setup.sh                                        # voice model and speech checker, into .cache/
    .cache/venv/bin/python pull_data.py               # today's numbers, measured by the website's own code
    .cache/venv/bin/python build.py voice <slug>      # script.txt -> narration and timings
    .cache/venv/bin/python build.py preview <slug>    # contact sheet
    .cache/venv/bin/python build.py final <slug>      # out/<slug>/<slug>.mp4
    .cache/venv/bin/python opening.py <slug>          # does it open fast enough and keep moving?
    python3 buffer.py story <slug>                    # is this story new? run it before making the video
    python3 buffer.py draft <slug>                    # save it in Buffer as a TikTok draft; `buffer.py status` lists what is there
    python3 buffer.py schedule <slug>                 # let it post by itself today, unless post.md has an open question
    python3 buffer.py breaking <slug>                 # breaking news only: post in about 15 minutes
    python3 buffer.py stats                           # views and seconds watched for every posted video

Needs Node with Playwright and Chromium, ffmpeg and Python 3. The website's fonts are in `fonts/`. `PLAYBOOK.md` has the editorial rules and the weekly rhythm; `topics.md` is the log.

CoinGecko's free API does not appear to include a commercial license. Check their terms before earning money from videos that use its data.

**The look:** a video that sets `look:'season'` in its `scenes.js` uses `season.js` on top of `kit.js`: the website's colors and fonts, block charts, block people, and the animated logo from `brand/` added to the end by `build.py final`. It is the owner's approved template: `build.py` refuses videos that stray from it, and `template.lock` holds the approved version of each file. After a change the owner asked for, run `build.py lock`.
