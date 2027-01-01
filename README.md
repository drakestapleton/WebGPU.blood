<p align="center">
  <img src="media/brand/banner.webp" alt="WebGPU.blood: an electrified blood drop with a blue Omega core. LLM kernels for WebGPU, compiled by Omega." width="100%">
</p>
<p align="center">
  <img src="media/brand/badge-license.png" alt="License: MIT" height="28">
  <a href="https://github.com/drakestapleton/omega-mv"><img src="media/brand/badge-compiler.png" alt="Compiler: Omega 2.1.7" height="28"></a>
  <a href="#whats-in-it"><img src="media/brand/badge-gpu.png" alt="WebGPU: WGSL" height="28"></a>
  <a href="#the-checks"><img src="media/brand/badge-api.png" alt="Shaders: 13 compile" height="28"></a>
  <a href="#the-checks"><img src="media/brand/badge-coldstart.png" alt="Checks: match NumPy" height="28"></a>
  <a href="#up-next"><img src="media/brand/badge-decode.png" alt="Next: first GPU run" height="28"></a>
</p>

# WebGPU.blood: LLM kernels for WebGPU, compiled by Omega

WebGPU is the GPU interface built into web browsers, and WGSL is its shader language. Omega writes the model kernels of an LLM straight to WGSL. This is the early stage: the shaders compile and run in a WebGPU engine on a software graphics driver, and the first GPU run is next.

<img src="media/brand/header-serve.png" alt="" width="100%">

## Run it

With `python3`, and a Vulkan, Metal or Direct3D driver (Mesa's software driver works):

```sh
git clone https://github.com/drakestapleton/WebGPU.blood && cd WebGPU.blood
python3 -m pip install wgpu numpy
python3 check/compile.py   # every shader becomes a compute pipeline
python3 check/run.py       # five kernels run and are compared with NumPy
```

To rebuild the shaders from Omega source:

```sh
git clone https://github.com/drakestapleton/omega-mv
git -C omega-mv checkout ded69d01   # Omega 2.1.7
OMEGA=$PWD/omega-mv sh emit/build.sh
```

<img src="media/brand/header-scoreboard.png" alt="" width="100%">

## The checks

| Check, 2026-12-31 | Result |
|---|---|
| Shaders compiled as compute pipelines in wgpu 0.33 | **13 of 13** pass |
| Kernels run on the software driver and compared with NumPy | **5 of 5** match |
| Largest difference from NumPy | **0.0036%** |
| Omega's WebGPU check: shader builds across six chip profiles | **59** pass, repeat builds identical |
| Requests the chip profile cannot fit | **19** refused as intended |

<img src="media/brand/header-models.png" alt="" width="100%">

## What's in it

| Shader | What it does in a model | Run and compared |
|---|---|---|
| `fp8_gemv` | FP8 matrix-vector | yes |
| `mxfp4_gemv` | packed 4-bit matrix-vector | compiles |
| `rope_f32` | rotary position encoding | yes |
| `sdpa_tile` | attention | yes |
| `flash_attn_coop` | cooperative attention | compiles |
| `quant_int4_gemm` | 4-bit matrix multiply | yes |
| `coop_vec_matvec` | matrix-vector | yes |
| `xmx_dpas_bf16` | bf16 matrix multiply | compiles |
| `gdn_step` | gated delta recurrence | compiles |
| `mxfp4_moe_gemm` | mixture-of-experts layer | compiles |
| `rmsnorm_mxfp4_moe` | normalization plus experts | compiles |
| `tsnc_mlp_decode`, `tsnc_mlp_train_step` | neural texture decode and training | compiles |

<img src="media/brand/header-how.png" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  T["Tile kernel"] --> O(["omc<br/>Omega compiler"])
  O --> W["WGSL shader"]
  W --> E["WebGPU engine"]
  E --> G["GPU"]
```

<img src="media/brand/header-more.png" alt="" width="100%">

## Up next

1. First run on a physical GPU, in a browser.
2. Chain the kernels into a token-by-token model.
3. A page that runs a model in the browser.

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). WebGPU and WGSL are W3C specifications. WebGPU.blood is an independent project by Drake Stapleton.
