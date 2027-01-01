#!/bin/sh
# SPDX-License-Identifier: MIT
# Atlas at the direction of Drake Stapleton
# Build the browser app into out/site: blood.wasm from Omega, and the page.
set -eu
cd "$(dirname "$0")/.."
OMC=${OMC:-$(sh ./get-omc.sh)}
O=${1:-out/site}; mkdir -p "$O"; t=$(mktemp); trap 'rm -f "$t"' EXIT
{ echo om2; cat web/exp.om web/file.om web/unicode.om web/talk.om web/shaders.om; } > "$t"
"$OMC" --target wasm --out "$O/blood.wasm.new" < "$t"
mv "$O/blood.wasm.new" "$O/blood.wasm"
cp web/index.html web/blood.js web/llms.txt "$O/"
echo "$O/blood.wasm $(wc -c < "$O/blood.wasm") bytes"
