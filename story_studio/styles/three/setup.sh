#!/usr/bin/env bash
# Fetches three.js 0.188.0 (MIT) from npm into .cache/. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p .cache; cd .cache
[ -d three/build ] || { npm pack three@0.188.0 --silent >/dev/null; tar xzf three-0.188.0.tgz; mv package three; rm -f three-0.188.0.tgz; }
echo ready
