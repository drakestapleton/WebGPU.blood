#!/bin/sh
# SPDX-License-Identifier: MIT
# Atlas at the direction of Drake Stapleton
# Build the app and check it. Needs Node 22 or newer, python3 with NumPy and Google Chrome.
# Downloads two model files the first time (416 MB). The kernel checks also need the python package wgpu.
# Without a GPU: CHROME_FLAGS="--enable-unsafe-webgpu --enable-features=Vulkan --use-vulkan=swiftshader --use-webgpu-adapter=swiftshader" sh check.sh
set -eu
cd "$(dirname "$0")"
t=$(mktemp -d); trap 'wait; rm -rf "$t"' EXIT
OMC=$(sh ./get-omc.sh); export OMC
q8=$(sh ./get-model.sh q8); f16=$(sh ./get-model.sh f16)
OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}; export OPENBLAS_NUM_THREADS
PY=${PYTHON:-python3}
sh ./build.sh; sh web/build.sh "$t/again" > /dev/null

start() { n=$1; shift; { "$@" > "$t/$n.log" 2>&1 && echo 0 || echo $?; } > "$t/$n.rc" & }
start twice sh -c 'cmp out/site/blood.wasm "$1/again/blood.wasm" && echo "PASS two builds are the same, byte for byte"' sh "$t"
start words node check/model.mjs words "$q8" "$f16"
start page node check/model.mjs page "$q8" "$f16"
start gpu node check/model.mjs gpu "$q8" "$f16"
if "$PY" -c 'import wgpu' 2> /dev/null; then
  start kernels sh -c '"$1" check/compile.py && "$1" check/run.py' sh "$PY"
else
  echo "NOT_RUN: the python package wgpu is not installed" > "$t/kernels.log"; echo 75 > "$t/kernels.rc"
fi
wait
bad=0; skipped=
for n in twice words page gpu kernels; do
  rc=$(cat "$t/$n.rc"); echo "== $n"; cat "$t/$n.log"
  case $rc in 0) ;; 75) skipped="$skipped $n" ;; *) bad=1 ;; esac
done
[ $bad = 0 ] || { echo "WEBGPU_BLOOD_CHECK FAIL"; exit 1; }
echo "WEBGPU_BLOOD_CHECK PASS${skipped:+, NOT_RUN:$skipped}"
