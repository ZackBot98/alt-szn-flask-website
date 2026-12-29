#!/usr/bin/env bash
# Fetches the voice model (Kokoro), voices, speech checker (Whisper small) and three.js (MIT) from npm into .cache/. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p .cache/pk; cd .cache
get(){ [ -d "pk/$2/package" ] || { mkdir -p "pk/$2"; (cd "pk/$2" && npm pack "$1" --silent >/dev/null && tar xzf ./*.tgz && rm -f ./*.tgz); }; }
get three@0.188.0 three & get kokoro-q8-shards@1.0.0 kokoro & get kokoro-js@1.2.1 voices &
for i in 0 1 2 3; do get @skillninja/shortmovie-telop-model-p$i@1.0.0 wh$i & done; wait
[ -f kokoro.onnx ] || cat pk/kokoro/package/kokoro-q8.part{0,1,2,3,4,5}.bin > kokoro.onnx
echo "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478  kokoro.onnx" | sha256sum -c --quiet
mkdir -p whisper; [ -f whisper/model.bin ] || { cp pk/wh0/package/{config,tokenizer,vocabulary,preprocessor_config}.json whisper/; cat pk/wh{0,1,2,3}/package/model.bin.part? > whisper/model.bin; }
echo "ca732cb1379efc49417d028465f543d83a39de2c61f3027678de103dc404ce73  whisper/model.bin" | sha256sum -c --quiet
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/python -c "import kokoro_onnx,faster_whisper,soundfile,numpy,requests" 2>/dev/null || venv/bin/pip -q install kokoro-onnx==0.7.0 faster-whisper soundfile numpy requests
echo ready
