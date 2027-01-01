#!/bin/sh
# Atlas at the direction of Drake Stapleton
# Rebuild kernels/*.wgsl with Omega. Usage: OMEGA=/path/to/omega-mv sh emit/build.sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "${OMEGA:?set OMEGA to an omega-mv checkout}"
case "$(uname -m)" in aarch64) T=a64linux; OMC=seed/out/omc ;; *) T=x86linux; OMC=seed/out/omc-x86_64 ;; esac
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
{ printf 'target %s\nom2\n' "$T"; cat $(cat gpu/tile/compiler.units) gpu/tile/emit_wgsl.om "$HERE/emit/dump.om"; } > "$TMP/all.om"
$OMC < "$TMP/all.om" > "$TMP/dump"; chmod +x "$TMP/dump"
"$TMP/dump" > "$TMP/all.wgsl"
python3 -I - "$TMP/all.wgsl" "$HERE/kernels" <<'PY'
import sys, re, pathlib
out = pathlib.Path(sys.argv[2])
for part in pathlib.Path(sys.argv[1]).read_text().split("\n//===OP\n"):
    if part.strip():
        name = re.findall(r"@compute[^{]*?fn\s+(\w+)", part, re.S)[0]
        if name == "pass1_fwd_bwd": name = "tsnc_mlp_train_step"
        (out / (name + ".wgsl")).write_text(part)
PY
echo "kernels written to $HERE/kernels"
