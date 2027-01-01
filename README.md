<p align="center">
  <img src="media/brand/banner.webp" alt="WebGPU.blood: an electrified blood drop with a blue Omega core. A language model in your browser, compiled by Omega." width="100%">
</p>
<p align="center">
  <img src="media/brand/badge-license.png" alt="License: MIT" height="28">
  <a href="https://github.com/drakestapleton/omega-mv"><img src="media/brand/badge-compiler.png" alt="Compiler: Omega 2.1.7" height="28"></a>
  <a href="#whats-in-it"><img src="media/brand/badge-gpu.png" alt="WebGPU: WGSL" height="28"></a>
  <a href="#run-it"><img src="media/brand/badge-api.png" alt="Runs in: your browser" height="28"></a>
  <a href="#the-checks"><img src="media/brand/badge-coldstart.png" alt="Checks: match NumPy" height="28"></a>
  <a href="#whats-in-it"><img src="media/brand/badge-decode.png" alt="App: 51 KB" height="28"></a>
</p>

# WebGPU.blood: a language model in your browser, compiled by Omega

Chat with a real trained language model that runs on your own GPU, inside a web page. Nothing you type leaves your computer. Omega builds the engine, from the file reader and tokenizer to the GPU programs, into one 51 KB file. It runs the [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) models from ordinary GGUF files.

<img src="media/brand/header-serve.png" alt="" width="100%">

## Run it

On Linux or a Mac with Apple silicon, with `python3`:

```sh
git clone https://github.com/drakestapleton/WebGPU.blood && cd WebGPU.blood
sh build.sh     # fetches the Omega compiler once, then builds out/site
sh serve.sh     # shows it at http://localhost:8080
```

Open that address, press **Load model** and ask something. The model (145 MB) comes from Hugging Face once, and your browser keeps it. You can also pick a GGUF file of your own.

It needs a browser with WebGPU. Chrome on Linux has it behind two switches: turn on `#enable-unsafe-webgpu` and `#enable-vulkan` in `chrome://flags`.

`out/site` is four plain files, so any web server can host it.

## Use it from code

```js
import {Blood} from './blood.js';
const model = await Blood.load('q8');          // or 'q4', 'f16', an address, or a File
for await (const text of model.chat([{role: 'user', content: 'Hello'}], {maxTokens: 200})) console.log(text);
```

Opening the page with `?model=q8&q=Your+question` loads the model and asks in one step. [llms.txt](web/llms.txt) tells agents the same.

<img src="media/brand/header-scoreboard.png" alt="" width="100%">

## The checks

`sh check.sh` runs these. It needs Node 22, Google Chrome and `python3` with NumPy, and fetches the 16-bit model file too (271 MB).

| Check, 2026-12-31 with Omega 2.1.7, Chrome 153 on an NVIDIA GB10 | Result |
|---|---|
| Next-token scores against a separate NumPy model, 16-bit and 8-bit files | agree to about **one part in a million** |
| Whole answers against llama.cpp, same 16-bit file | **6 of 6** the same, word for word |
| Tokenizer against Hugging Face's original | **216 of 216** texts the same |
| The page itself: load, ask, follow up, stop, wrong file | **pass** |
| Broken model files | **6 of 6** refused, changed weights caught |
| Single kernels run on the GPU and compared with NumPy | **5 of 5** match, within 0.0024% |
| Single kernels compiled as WebGPU pipelines | **13 of 13** |
| Speed on a GPU with nothing else running | NOT_RUN |
| Other browsers and GPUs | NOT_RUN |

Other jobs kept the GPU busy during these runs. There it wrote about one token per second, which says more about the queue than about the engine.

<img src="media/brand/header-models.png" alt="" width="100%">

## What's in it

| Part | What it does |
|---|---|
| `web/file.om` | reads the model file: F32, F16, Q8_0, Q4_0 and Q4_1 weights |
| `web/talk.om` | the tokenizer, and the choice of each next token |
| `web/shaders.om` | the GPU programs: attention, matrix products, positions, normalization |
| `web/blood.js`, `web/index.html` | hand the work to WebGPU, and the chat page |
| `check/` | the outside references and the tests |
| `kernels/` | 13 more kernels from Omega's own GPU compiler, for 4-bit, FP8, mixture-of-experts and other models |

The first three become `blood.wasm`. Browsers only take JavaScript for the last step to the GPU, so `blood.js` does that part. It runs the SmolLM2 family; other GGUF files are refused with a plain message.

To write `kernels/` again from Omegese source:

```sh
git clone https://github.com/drakestapleton/omega-mv
git -C omega-mv checkout 46ba4cbb
OMEGA=$PWD/omega-mv sh emit/build.sh
```

<img src="media/brand/header-how.png" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  E["Engine in Omegese"] --> O(["omc<br/>Omega compiler"])
  O --> W["blood.wasm, 51 KB"]
  W --> P["web page"]
  G["GGUF model file"] --> P
  P --> U["WebGPU"]
  U --> C["your GPU"]
```

<img src="media/brand/header-more.png" alt="" width="100%">

## Up next

1. Measure the speed on a quiet GPU, and on other browsers and GPUs.
2. More model families and tokenizers.
3. Use the 4-bit and FP8 kernels for larger models.

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The SmolLM2 models are by Hugging Face under the Apache License 2.0 and are downloaded, not included. WebGPU and WGSL are W3C specifications. WebGPU.blood is an independent project by Drake Stapleton.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="media/hub/head-webgpu-light.webp"><source media="(prefers-color-scheme: dark)" srcset="media/hub/head-webgpu.webp"><img src="media/hub/head-webgpu.webp" width="100%" alt="WebGPU.blood: A language model in your browser, compiled by Omega. Its drop hops on a chip."></picture></p>

<p align="center"><a href="https://github.com/drakestapleton/cuda.blood">CUDA</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/AMD.blood">AMD</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Intel.blood">Intel</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Apple.blood">Apple</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/ARM.blood">ARM</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/x86.blood">x86</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/SPIR.blood">SPIR</a> &nbsp;·&nbsp; <b>WebGPU</b><br><a href="https://github.com/drakestapleton">All my projects</a></p>
