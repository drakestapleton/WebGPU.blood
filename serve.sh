#!/bin/sh
# SPDX-License-Identifier: MIT
# Atlas at the direction of Drake Stapleton
# Show the app at http://localhost:8080 on this computer only. Any web server that hands out files will do.
set -eu
cd "$(dirname "$0")"
[ -f out/site/blood.wasm ] || sh ./build.sh
echo "Open http://localhost:${1:-8080} in a browser with WebGPU, such as Chrome. Ctrl-C stops it."
exec python3 -m http.server "${1:-8080}" --bind 127.0.0.1 --directory out/site
