#!/usr/bin/env python3
"""python3 opening.py <slug>   after build.py final: does this video open fast enough and keep moving?

People decide in the first seconds (the first posts were watched for 4 to 6 seconds on average), so this measures
the opening, the length and still pictures. FIX means change the script or scenes; the approved look stays as it is."""
import json, os, re, subprocess, sys
import numpy as np
R = os.path.dirname(os.path.abspath(__file__)); FPS = 10

def stills(video, dur):
    """Longest stretches where nothing above the captions moves, as (start, seconds)."""
    w, h, top = 108, 192, 136  # the caption bar starts at 1369 of 1920
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-t', str(dur), '-i', video, '-vf', f'fps={FPS},scale={w}:{h},format=gray', '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, h, w)[:, :top].astype(int)
    moved = [np.mean(np.abs(a - b) > 12) > .002 for a, b in zip(f, f[1:])]  # at least 0.2% of the picture changes
    out, start = [], 0
    for i, m in enumerate(moved + [True]):
        if m:
            if i > start: out.append((start / FPS, (i - start) / FPS))
            start = i + 1
    return sorted(out, key=lambda x: -x[1])

def main(slug):
    t = json.load(open(f'{R}/out/{slug}/timing.json')); s = t['segs']; story = re.search(r"type:'(\w+)'", open(f'{R}/videos/{slug}/scenes.js', encoding='utf8').read())[1] == 'story'
    limit, still = 40 if story else 30, stills(f'{R}/out/{slug}/{slug}.mp4', t['dur']); early = max([min(a + d, 6) - a for a, d in still if a < 6] or [0]); longest = still[0] if still else (0, 0)
    words, second = len(t['words']), next((x['t0'] for x in s[1:] if x['scene'] != s[0]['scene']), t['dur'])
    rows = [(s[0]['t1'] <= 4.5, f"first line ends at {s[0]['t1']:.1f}s (want 3.5, at most 4.5)"), (second <= 4.6, f'second scene starts at {second:.1f}s (at most 4.6)'),
            (early <= 1.0, f'longest still picture in the first 6 seconds: {early:.1f}s (at most 1.0)'), (longest[1] <= 2.5, f'longest still picture: {longest[1]:.1f}s, from {longest[0]:.1f}s (at most 2.5)'),
            (t['dur'] <= limit, f"narration {t['dur']:.1f}s, {words} words (at most {limit}s{' for a story' if story else ''}; the logo adds 3.5)")]
    for ok, line in rows: print('ok  ' if ok else 'FIX ', line)
    sys.exit(0 if all(r[0] for r in rows) else 1)

if __name__ == '__main__':
    main(sys.argv[1]) if len(sys.argv) == 2 else print(__doc__)
