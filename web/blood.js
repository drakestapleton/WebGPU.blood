// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
// Connects blood.wasm (file reader, tokenizer, sampler and GPU programs, all built by Omega) to WebGPU.
//
//   import {Blood} from './blood.js';
//   const b = await Blood.load('model.gguf');
//   for await (const text of b.chat([{role: 'user', content: 'Hello'}])) console.log(text);

const HF = 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-';
export const MODELS = {q8: HF + 'Q8_0.gguf', q4: HF + 'Q4_0.gguf', f16: HF + 'f16.gguf'};
const WHY = ['', 'This is not a GGUF version 3 file.', 'The model file is cut short.', 'This page runs models whose GGUF architecture is llama.',
  'This page has the SmolLM tokenizer only; the file asks for another one.', 'The model file has a damaged setting.', 'The model file has a missing tensor or setting.',
  'This page does not run a model of this shape.', 'This page reads F32, F16, Q8_0, Q4_0 and Q4_1 weights only.', 'The model file is too large for this page.'];
const READERS = {0: 'sF32', 1: 'sF16', 2: 'sQ40', 3: 'sQ41', 8: 'sQ8'}, HEAD = 8388608, ROWS = 64, utf8 = new TextEncoder();
const SYSTEM = {role: 'system', content: 'You are a helpful AI assistant named SmolLM, trained by Hugging Face'};

/** blood.wasm and its memory */
export class Words {
  constructor(instance) { this.x = instance.exports; this.mem = this.x.memory.buffer; }
  static async load(bytes) {
    if (bytes) return new Words((await WebAssembly.instantiate(bytes)).instance);
    return Words.load(await (await fetch(new URL('blood.wasm', import.meta.url))).arrayBuffer());
  }
  at(name, Type, length) { return new Type(this.mem, this.x['region.' + name].value, length); }
  num(i) { return Number(this.at('mNum', BigUint64Array, 9)[i]); }
  text(name) { const b = this.at(name, Uint8Array, 8192); return new TextDecoder().decode(b.slice(0, b.indexOf(126))); }
  /** Read the front part of a model file */
  open(head, size) {
    this.at('gIn', Uint8Array, HEAD).set(head);
    let ok = false;
    try { ok = this.x.mOpen(BigInt(head.length), BigInt(size)); } catch (e) { if (!(e instanceof WebAssembly.RuntimeError)) throw e; throw Error(WHY[5]); }
    if (!ok) throw Error(WHY[Number(this.at('gErr', BigUint64Array, 1)[0])]);
    this.x.ctInit(); this.start = this.mark('<|im_start|>'); this.end = this.mark('<|im_end|>'); this.eos = this.num(7);
    const get = n => this.at(n, BigUint64Array, 2570), [kind, off, bytes, cols, rows] = ['tKind', 'tOff', 'tSize', 'tCols', 'tRows'].map(get);
    this.tensors = [];
    for (let i = 0; i < this.num(0) * 9 + 3; i++) this.tensors.push({kind: Number(kind[i]), at: Number(off[i]), size: Number(bytes[i]), cols: Number(cols[i]), rows: Number(rows[i])});
  }
  put(text) {
    const b = utf8.encode(text); if (b.length > 1048576) throw Error('The text is too long.');
    this.at('ctIn', Uint8Array, 1048576).set(b); return BigInt(b.length);
  }
  mark(name) { return Number(this.x.ctMark(this.put(name))); }
  /** The tokens of plain text. Names of special tokens in it stay ordinary text. */
  encode(text) {
    const n = this.at('ctN', BigUint64Array, 1); n[0] = 0n; this.x.ctEncode(0n, this.put(text));
    return [...this.at('ctIds', Uint32Array, Number(n[0]))];
  }
  /** The tokens of a conversation, ready for the assistant's answer */
  prompt(messages) {
    if (this.start === 0xffffffff || this.end === 0xffffffff) throw Error('The vocabulary has no chat markers.');
    if (messages[0]?.role !== 'system') messages = [SYSTEM, ...messages];
    const nl = this.encode('\n');
    return [...messages.flatMap(m => [this.start, ...this.encode(m.role + '\n' + m.content), this.end, ...nl]), this.start, ...this.encode('assistant\n')];
  }
  bytes(id) {
    if (this.at('vType', Uint8Array, 262144)[id] !== 1) return new Uint8Array();
    const o = this.at('vOff', Uint32Array, 262144)[id]; return this.at('vRaw', Uint8Array, 4194304).slice(o, o + this.at('vLen', Uint32Array, 262144)[id]);
  }
  pick(scores, temperature, topP) { this.at('gScore', Float32Array, 262144).set(scores); return Number(this.x.gPick(temperature, topP)); }
}

async function source(from) {
  if (from instanceof Blob) return {size: from.size, body: from.stream()};
  const url = new URL(MODELS[from] ?? from, document.baseURI).href; let store, r;
  try { store = await caches.open('blood-models'); r = await store.match(url); } catch { /* no storage here: download each time */ }
  if (!r) {
    r = await fetch(url); if (!r.ok) throw Error(`The model download failed (${r.status}).`);
    store?.put(url, r.clone()).catch(() => {});
  }
  const size = Number(r.headers.get('content-length')); if (!size) throw Error('The server did not say how large the model is.');
  return {size, body: r.body};
}

export class Blood {
  /** from: 'q8', 'q4', 'f16', an address, or a File. progress(part) goes from 0 to 1. */
  static async load(from = 'q8', {context = 2048, progress = () => {}, words} = {}) {
    if (!globalThis.navigator?.gpu) throw Error('This browser has no WebGPU. Try a current Chrome, Edge, Safari or Firefox.');
    const b = new Blood(), w = b.words = words ?? await Words.load(), {size, body} = await source(from), rd = body.getReader();
    try {
      // The front part holds everything but the weights.
      const parts = []; let have = 0, done = false;
      while (have < Math.min(size, HEAD) && !done) { const r = await rd.read(); done = r.done; if (r.value) { parts.push(r.value); have += r.value.length; } }
      const front = new Uint8Array(have); have = 0; for (const p of parts) { front.set(p, have); have += p.length; }
      w.open(front.subarray(0, HEAD), size);
      await b.#device(Math.min(context, w.num(6), 8192));
      const list = w.tensors.filter(t => t.kind !== 99).sort((x, y) => x.at - y.at); let pos = 0, i = 0, buf = null;
      const feed = chunk => {
        for (let k = 0; i < list.length;) {
          const t = list[i], a = Math.max(t.at, pos + k), z = Math.min(t.at + t.size, pos + chunk.length);
          if (a >= z && t.at + t.size > pos + k) break;
          buf ??= new Uint8Array(t.size); buf.set(chunk.subarray(a - pos, z - pos), a - t.at); k = z - pos;
          if (z < t.at + t.size) break;
          t.buffer = b.#buffer(t.size); b.gpu.queue.writeBuffer(t.buffer, 0, buf); buf = null; i++;
        }
        pos += chunk.length; progress(Math.min(1, pos / size));
      };
      feed(front);
      while (!done) { const r = await rd.read(); done = r.done; if (r.value) feed(r.value); }
      if (i < list.length) throw Error(WHY[2]);
      await b.#plan(); return b;
    } catch (e) { rd.cancel().catch(() => {}); b.close(); throw e; }
  }

  async #device(ctx) {
    const w = this.words, [layers, dim, ff, heads, kv, vocab] = [0, 1, 2, 3, 4, 5].map(i => w.num(i));
    Object.assign(this, {layers, dim, ff, heads, kv, vocab, ctx, past: []});
    // The first request can fail while the driver starts, so ask a few times.
    let ad; for (let i = 0; i < 4 && !ad; i++) { if (i) await new Promise(r => setTimeout(r, 250 * i)); ad = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'}); }
    if (!ad) throw Error('This browser could not open a GPU.');
    const need = Math.max(134217728, ctx * kv * 256, ROWS * heads * ctx * 4, ...w.tensors.map(t => t.size));
    if (need > Math.min(ad.limits.maxStorageBufferBindingSize, ad.limits.maxBufferSize)) throw Error('This GPU cannot hold a model this large.');
    this.gpu = await ad.requestDevice({requiredLimits: {maxStorageBufferBindingSize: need, maxBufferSize: Math.max(268435456, need)}});
    this.info = ad.info; this.gpu.lost.then(e => { this.lost = e.message || 'The GPU stopped.'; });
    this.gpu.addEventListener('uncapturederror', e => { this.lost = e.error.message; });
  }
  #buffer(size, usage = GPUBufferUsage.STORAGE) { return this.gpu.createBuffer({size, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC}); }

  async #plan() {
    const {words: w, gpu, layers, dim, ff, heads, kv, vocab, ctx} = this, text = {}, made = {}, t = w.tensors;
    for (const n of ['sHead', 'sEmbed', 'sNorm', 'sMat', 'sRope', 'sAttn', 'sGate', ...Object.values(READERS)]) text[n] = w.text(n);
    const pipe = (kernel, kind) => made[kernel + kind] ??= gpu.createComputePipelineAsync({layout: 'auto', compute: {entryPoint: 'main',
      module: gpu.createShaderModule({code: text.sHead + (kind === undefined ? '' : text[READERS[kind]]) + text[kernel]})}});
    const f = n => this.#buffer(n * 4), [x, h, q, o, a, c, turn, soft] = [ROWS * dim, ROWS * dim, ROWS * dim, ROWS * dim, ROWS * ff, ROWS * ff, ctx * 64, ROWS * heads * ctx].map(f);
    this.ids = f(ROWS); this.out = f(vocab); this.step = this.#buffer(32, GPUBufferUsage.UNIFORM);
    this.read = gpu.createBuffer({size: vocab * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    w.x.mRope(BigInt(ctx)); gpu.queue.writeBuffer(turn, 0, w.at('rCs', Float32Array, ctx * 64));
    const sets = [], ops = [], add = (kernel, kind, p, buffers, groups) => { ops.push({kernel, kind, p: p && sets.push(p) - 1, buffers, groups}); };
    const mat = (m, from, to, mode = 0) => add('sMat', m.kind, [m.rows, m.cols, mode, 0], [m.buffer, from, to], n => [Math.ceil(m.rows / 64), mode === 3 ? 1 : n]);
    const norm = (m, from, to) => add('sNorm', m.kind, [0, dim, 0, 0], [m.buffer, from, to], n => [n]);
    const each = (width, part) => n => [Math.ceil(n * width / part / 64)];
    add('sEmbed', t[layers * 9].kind, [0, dim, 0, 0], [t[layers * 9].buffer, this.ids, x], each(dim, 4));
    for (let l = 0; l < layers; l++) {
      const [n1, wq, wk, wv, wo, n2, gate, up, down] = t.slice(l * 9, l * 9 + 9), k = f(ctx * kv * 64), v = f(ctx * kv * 64);
      norm(n1, x, h); mat(wq, h, q); mat(wk, h, k, 2); mat(wv, h, v, 2);
      add('sRope', undefined, [0, dim, 0, 0], [q, turn], each(dim, 2)); add('sRope', undefined, [0, kv * 64, 2, 0], [k, turn], each(kv * 64, 2));
      add('sAttn', undefined, null, [q, k, v, soft, o], n => [heads, n]); mat(wo, o, x, 1);
      norm(n2, x, h); mat(gate, h, a); mat(up, h, c); add('sGate', undefined, [0, ff, 0, 0], [a, c], each(ff, 4)); mat(down, a, x, 1);
    }
    this.body = ops.length; norm(t[layers * 9 + 1], x, h);
    const last = t[layers * 9 + 2], emb = t[layers * 9]; mat(last.kind === 99 ? emb : last, h, this.out, 3);
    const u = this.#buffer(sets.length * 256, GPUBufferUsage.UNIFORM), all = new Uint32Array(sets.length * 64); sets.forEach((p, i) => all.set(p, i * 64)); gpu.queue.writeBuffer(u, 0, all);
    this.ops = await Promise.all(ops.map(async ({kernel, kind, p, buffers, groups}) => {
      const pipeline = await pipe(kernel, kind), entries = [{binding: 0, resource: {buffer: this.step}}];
      if (p !== null) entries.push({binding: 1, resource: {buffer: u, offset: p * 256, size: 16}});
      buffers.forEach((buffer, i) => entries.push({binding: i + 2, resource: {buffer}}));
      return {pipeline, groups, bind: gpu.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries})};
    }));
  }

  #run(ids, pos, scores) {
    const {gpu} = this, n = ids.length, s = new ArrayBuffer(32); new Uint32Array(s).set([n, pos, this.dim, this.heads, this.kv, this.ctx]);
    new Float32Array(s)[6] = this.words.at('mFlt', Float32Array, 2)[0]; gpu.queue.writeBuffer(this.step, 0, s); gpu.queue.writeBuffer(this.ids, 0, new Uint32Array(ids));
    const e = gpu.createCommandEncoder(), c = e.beginComputePass();
    for (const o of scores ? this.ops : this.ops.slice(0, this.body)) { c.setPipeline(o.pipeline); c.setBindGroup(0, o.bind); c.dispatchWorkgroups(...o.groups(n)); }
    c.end(); if (scores) e.copyBufferToBuffer(this.out, 0, this.read, 0, this.vocab * 4); gpu.queue.submit([e.finish()]);
  }
  /** Scores for the token after ids. What the last call already read is not read again. */
  async scores(ids) {
    if (!ids.length || ids.length > this.ctx) throw Error(`The conversation is longer than ${this.ctx} tokens.`);
    let p = 0; while (p < this.past.length && p < ids.length - 1 && this.past[p] === ids[p]) p++;
    this.reused = p; this.past.length = p;
    for (; p < ids.length; p += ROWS) this.#run(ids.slice(p, p + ROWS), p, p + ROWS >= ids.length);
    try { await this.read.mapAsync(GPUMapMode.READ); } catch (e) { throw Error(this.lost ?? e.message); }
    if (this.lost) throw Error(this.lost);
    const r = new Float32Array(this.read.getMappedRange()).slice(); this.read.unmap(); this.past = [...ids]; return r;
  }
  /** Yields the text that follows ids, piece by piece. this.stats holds counts and times. */
  async *generate(ids, {maxTokens = 512, temperature = 0, topP = 1, seed = 1, signal} = {}) {
    const w = this.words, d = new TextDecoder('utf-8'), st = this.stats = {prompt: ids.length, tokens: 0, firstMs: 0, restMs: 0, end: 'length'}, all = [...ids];
    w.at('gSeed', BigUint64Array, 1)[0] = BigInt(seed); const t0 = performance.now(); let t1;
    while (st.tokens < maxTokens && all.length <= this.ctx) {
      if (signal?.aborted) { st.end = 'stopped'; break; }
      const id = w.pick(await this.scores(all), temperature, topP); if (t1) st.restMs = performance.now() - t1; else { t1 = performance.now(); st.firstMs = t1 - t0; }
      if (id === w.eos || id === w.end) { st.end = 'stop'; break; }
      all.push(id); st.tokens++; const s = d.decode(w.bytes(id), {stream: true}); if (s) yield s;
    }
    const s = d.decode(); if (s) yield s;
  }
  chat(messages, options) { return this.generate(this.words.prompt(messages), options); }
  close() { this.gpu?.destroy(); }
}
