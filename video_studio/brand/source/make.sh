#!/usr/bin/env bash
# Redraws ../colors, ../logo-animated.mp4 (violet) and ../endings (the same animation opening on each other color).
set -euo pipefail
cd "$(dirname "$0")"; H=$PWD; node logo.js; mkdir -p ../endings; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
(cd "$W" && python3 "$H/sound.py")
VF='format=gbrp,scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp,format=yuv420p'
one(){ mkdir -p "$W/$1"; (cd "$W/$1" && START=$2 node "$H/animate.js"); ffmpeg -v error -y -framerate 30 -i "$W/$1/fr/%04d.jpg" -i "$W/sound.wav" -vf "$VF" -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -crf 14 -preset medium -c:a aac -b:a 192k -af loudnorm=I=-16:TP=-1.5 -ar 48000 -movflags +faststart -shortest "$3"; }
one violet '#a9a3ea' ../logo-animated.mp4
one blue '#7cb4f4' ../endings/blue.mp4 & one teal '#55cbc9' ../endings/teal.mp4 & one green '#86d072' ../endings/green.mp4 & wait
one yellow '#f6c52e' ../endings/yellow.mp4 & one orange '#ff7d47' ../endings/orange.mp4 & wait
