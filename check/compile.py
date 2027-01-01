# SPDX-License-Identifier: MIT
# Atlas at the direction of Drake Stapleton
"""Compile every shader in kernels/ as a WebGPU compute pipeline."""
import sys, glob, pathlib, re, wgpu
ad = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
info = ad.info
print("adapter:", info.get("device"), "|", info.get("adapter_type"), "| backend", info.get("backend_type"), "| wgpu", wgpu.__version__)
need = [f for f in ("shader-f16","subgroup") if f in ad.features]
dev = ad.request_device_sync(required_features=need, required_limits={k: ad.limits[k] for k in ("max-storage-buffers-per-shader-stage","max-compute-invocations-per-workgroup","max-compute-workgroup-storage-size","max-compute-workgroup-size-x","max-compute-workgroup-size-y") if k in ad.limits})
print("features:", need)
ok=bad=0
for f in sorted(glob.glob(str(pathlib.Path(__file__).resolve().parent.parent/"kernels/*.wgsl"))):
    src = pathlib.Path(f).read_text()
    entries = re.findall(r"@compute[^{]*?fn\s+(\w+)", src, re.S)
    try:
        mod = dev.create_shader_module(code=src)
        for e in entries:
            dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": e})
        ok+=1; print("PASS", pathlib.Path(f).name, entries)
    except Exception as ex:
        bad+=1; print("FAIL", pathlib.Path(f).name, str(ex)[:600])
print("ok", ok, "bad", bad)
sys.exit(1 if bad else 0)
