# Video studio

Makes the short vertical videos for the thealtsignal TikTok: voiceover, captions and animation, all generated, with no third-party footage. It is separate from the website and nothing in the Flask app uses it.

    ./setup.sh                                        # voice model and speech checker, into .cache/
    python3 pull_data.py                              # today's numbers
    .cache/venv/bin/python build.py voice <slug>      # script.txt -> narration and timings
    .cache/venv/bin/python build.py preview <slug>    # contact sheet
    .cache/venv/bin/python build.py final <slug>      # out/<slug>/<slug>.mp4

Needs Node with Playwright and Chromium, ffmpeg, Python 3 and the Inter font. `PLAYBOOK.md` has the editorial rules and the weekly rhythm; `topics.md` is the log.

CoinGecko's free API does not appear to include a commercial license. Check their terms before earning money from videos that use its data.
