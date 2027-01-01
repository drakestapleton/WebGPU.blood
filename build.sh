#!/bin/sh
# SPDX-License-Identifier: MIT
# Atlas at the direction of Drake Stapleton
# Build the browser app into out/site.
set -eu
cd "$(dirname "$0")"
sh web/build.sh out/site
