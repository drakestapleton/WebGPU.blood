# SPDX-License-Identifier: MIT
# Atlas at the direction of Drake Stapleton
"""Run five model kernels in WebGPU and compare each with NumPy."""
import sys, pathlib, struct, numpy as np, wgpu, wgpu.utils.compute as wc
K = pathlib.Path(__file__).resolve().parent.parent / "kernels"; rng = np.random.default_rng(7)
ad = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
dev = ad.request_device_sync(required_features=[f for f in ("shader-f16","subgroup") if f in ad.features])
def run(file, entry, cfg, inputs, n_out, groups):
    mod = dev.create_shader_module(code=(K/file).read_text())
    pipe = dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": entry})
    bufs = [dev.create_buffer_with_data(data=struct.pack("4I", *cfg), usage=wgpu.BufferUsage.UNIFORM)]
    bufs += [dev.create_buffer_with_data(data=a.tobytes(), usage=wgpu.BufferUsage.STORAGE) for a in inputs]
    out = dev.create_buffer(size=n_out*4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC); bufs.append(out)
    bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in enumerate(bufs)])
    enc = dev.create_command_encoder(); p = enc.begin_compute_pass(); p.set_pipeline(pipe); p.set_bind_group(0, bg); p.dispatch_workgroups(*groups); p.end(); dev.queue.submit([enc.finish()])
    return np.frombuffer(dev.queue.read_buffer(out), np.float32).copy()
res = []
def check(name, got, want):
    want = np.asarray(want, np.float64).ravel(); err = np.max(np.abs(got - want) / (1 + np.abs(want)))
    ok = bool(got.size == want.size and err < 1e-4); res.append(ok); print("PASS" if ok else "FAIL", name, f"values={want.size} max_err={err:.2e}")
f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
# rotary position
n = 1000; x = f32(2*n); ang = rng.uniform(0, 6.28, n); cs = np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32).ravel()
z = (x[0::2] + 1j*x[1::2].astype(np.float64)) * (cs[0::2].astype(np.float64) + 1j*cs[1::2])
check("rope_f32", run("rope_f32.wgsl", "rope_f32", (n, 64, 1, 0), [x, cs], 2*n, (16,)), np.stack([z.real, z.imag], 1))
# causal attention
s, d = 96, 48; q, k, v = f32(s, d), f32(s, d), f32(s, d)
sc = q.astype(np.float64) @ k.T.astype(np.float64) / np.sqrt(d); sc[np.triu_indices(s, 1)] = -np.inf
w = np.exp(sc - sc.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
check("sdpa_tile", run("sdpa_tile.wgsl", "sdpa_tile", (s, d, 1, 0), [q, k, v], s*d, (2,)), w @ v.astype(np.float64))
# matrix-vector, column major
m, kk = 300, 200; a = f32(kk, m); xv = f32(kk); b = f32(m)
check("coop_vec_matvec", run("coop_vec_matvec.wgsl", "coop_vec_matvec", (m, 1, kk, 0), [a, xv, b], m, (5,)), a.T.astype(np.float64) @ xv.astype(np.float64) + b)
# packed 4-bit matrix multiply
m, nn, kk = 128, 24, 64; nib = rng.integers(0, 16, (m, kk), dtype=np.uint32); flat = nib.ravel()
words = np.zeros((flat.size + 7)//8, np.uint32)
for i in range(8): words |= flat[i::8] << np.uint32(4*i)
scl = np.abs(f32(m)) + 0.1; xm = f32(kk, nn)
check("quant_int4_gemm", run("quant_int4_gemm.wgsl", "quant_int4_gemm", (m, nn, kk, 0), [words, scl, xm], m*nn, (2, nn)), ((nib.astype(np.float64) - 8) * scl[:, None]) @ xm.astype(np.float64))
# FP8 matrix-vector
m, kk = 200, 256; by = rng.integers(0, 256, (m, kk), dtype=np.uint8); by[(by & 0x7f) == 0x7f] = 0x3c
sign = np.where(by >> 7, -1.0, 1.0); e = ((by >> 3) & 15).astype(np.int64); man = (by & 7).astype(np.float64)
dec = sign * np.where(e == 0, man/8 * 2.0**-6, (1 + man/8) * 2.0**(e - 7))
sc8 = np.abs(f32(m)) + 0.1; xv = f32(kk)
check("fp8_gemv", run("fp8_gemv.wgsl", "fp8_gemv", (m, kk, 0, 0), [by.view(np.uint32).copy(), sc8, xv], m, (4,)), (dec @ xv.astype(np.float64)) * sc8)
print("passed", sum(res), "of", len(res))
sys.exit(0 if all(res) else 1)
