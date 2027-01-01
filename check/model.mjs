// SPDX-License-Identifier: MIT
// Atlas at the direction of Drake Stapleton
// usage: node check/model.mjs words|gpu|page Q8.gguf F16.gguf
//   words  tokenizer against Hugging Face's tokenizers 0.23.3, and damaged files refused (no GPU)
//   gpu    in Chrome: next-token scores against NumPy, a changed weight caught, whole answers against llama.cpp 55070e61
//   page   in Chrome: load a model through the page, ask, read the answer, stop an answer, see an error in plain words
// CHROME_FLAGS adds switches, for example the software GPU: --enable-unsafe-webgpu --enable-features=Vulkan --use-vulkan=swiftshader --use-webgpu-adapter=swiftshader
import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path'; import {spawnSync} from 'node:child_process';
import {Words} from '../web/blood.js'; import {chrome, serve} from './chrome.mjs';
const [part, q8, f16] = process.argv.slice(2), here = import.meta.dirname, site = path.join(here, '../out/site'), HEAD = 8388608; let bad = 0;
const say = (ok, what) => { console.log(ok ? 'PASS' : 'FAIL', what); if (!ok) bad++; };
const lines = f => fs.readFileSync(path.join(here, f), 'utf8').trim().split('\n').map(l => JSON.parse(l));
const front = f => { const d = Buffer.alloc(HEAD), h = fs.openSync(f); fs.readSync(h, d, 0, HEAD, 0); fs.closeSync(h); return d; };

if (part === 'words') {
  const w = await Words.load(fs.readFileSync(path.join(site, 'blood.wasm'))), size = fs.statSync(q8).size, head = front(q8); w.open(head, size);
  const cases = lines('tokens.jsonl'), good = cases.filter(([s, ids]) => String(w.encode(s)) === String(ids)).length;
  say(good === cases.length, `tokenizer: ${good} of ${cases.length} texts give the original tokenizer's numbers`);
  const edit = (from, to) => { const d = Buffer.from(head), i = d.indexOf(Buffer.from(from, 'latin1')); if (i < 0) throw Error('pattern not found'); d.write(to, i, 'latin1'); return d; };
  const broken = {'not a model': [Buffer.from('hello'.repeat(100)), 500], 'cut short': [head, size >> 1], 'cut inside the vocabulary': [head.subarray(0, 400000), 400000],
    'another architecture': [edit('\x05\0\0\0\0\0\0\0llama', '\x05\0\0\0\0\0\0\0mamba'), size], 'another tokenizer': [edit('\x06\0\0\0\0\0\0\0smollm', '\x06\0\0\0\0\0\0\0smollx'), size],
    'missing tensor': [edit('blk.7.attn_q.weight', 'blk.7.attn_x.weight'), size]};
  for (const [name, [d, n]] of Object.entries(broken)) { let why = ''; try { w.open(d, n); } catch (e) { why = e.message; } say(why.endsWith('.') && why.length < 90, `refused, ${name}: ${why}`); }
} else {
  const changed = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'blood-')), 'changed.gguf');
  const s = await serve(site, {'/q8.gguf': q8, '/f16.gguf': f16, '/changed.gguf': changed, '/broken.gguf': path.join(site, 'blood.wasm')});
  const c = await chrome((process.env.CHROME_FLAGS ?? '').split(' ').filter(Boolean)); if (!c) { console.log('NOT_RUN: Google Chrome was not found. Set CHROME to its path.'); process.exit(75); }
  try {
    await c.open(s.url);
    const load = async f => { const t = Date.now(), r = await c.run(async f => { const {Blood} = await import('/blood.js'); window.model?.close(); window.model = await Blood.load(f); return `${model.info.vendor} ${model.info.architecture}`.trim(); }, f); console.log(`  ${f} loaded on ${r} in ${((Date.now() - t) / 1000).toFixed(1)} s`); };
    if (part === 'gpu') {
      const file = path.join(path.dirname(changed), 'scores'), score = async ref => {
        const [ids, b64] = await c.run(async () => { const ids = model.words.prompt([{role: 'user', content: 'Explain why the sky is blue, in 2 sentences.'}]), u = new Uint8Array((await model.scores(ids)).buffer); let o = ''; for (let i = 0; i < u.length; i += 8192) o += String.fromCharCode(...u.subarray(i, i + 8192)); return [ids, btoa(o)]; });
        fs.writeFileSync(file, Buffer.from(b64, 'base64')); const r = spawnSync('python3', [path.join(here, 'reference.py'), ref, file, ...ids.map(String)], {encoding: 'utf8'}); return [r.status, (r.stdout.trim() || r.stderr.slice(-300))];
      };
      await load('/q8.gguf'); let r = await score(q8); say(r[0] === 0, 'scores, 8-bit file against NumPy: ' + r[1]);
      const d = fs.readFileSync(q8); d.fill(0, d.length - 20000000, d.length - 18000000); fs.writeFileSync(changed, d); await load('/changed.gguf'); r = await score(q8); say(r[0] === 1 && r[1].startsWith('FAIL'), 'changed weights are caught: ' + r[1]);
      await load('/f16.gguf'); r = await score(f16); say(r[0] === 0, 'scores, 16-bit file against NumPy: ' + r[1]);
      // The short answer first, then as many as fit in the time. A busy or software GPU gets through fewer.
      const all = lines('answers.jsonl').sort((a, z) => a[1].length - z[1].length), end = Date.now() + 1000 * (process.env.SECONDS_ANSWERS ?? 20); let n = 0, good = 0, tokens = 0, ms = 0;
      for (const [q, want] of all) { if (n && Date.now() > end) break; const [o, st] = await c.run(async q => { let o = ''; for await (const t of model.chat([{role: 'user', content: q}], {maxTokens: 48})) o += t; return [o, model.stats]; }, q); n++; good += o === want; if (o !== want) console.log('  got', JSON.stringify(o)); tokens += st.tokens - 1; ms += st.restMs; }
      say(good === n, `answers: ${good} of ${n} are word for word those of llama.cpp (${all.length} on file), ${(tokens / ms * 1000).toFixed(1)} tokens per second`);
    } else {
      const until = (what, sec = 40) => c.run(async (what, ms) => { const f = new Function('return ' + what), t = Date.now(); while (!f()) { if (Date.now() - t > ms) return false; await new Promise(r => setTimeout(r, 100)); } return true; }, what, sec * 1000);
      await c.open(s.url + '?model=/broken.gguf'); await until("document.querySelector('.a')"); const why = await c.run(() => document.querySelector('.a')?.textContent); say(why === 'This is not a GGUF version 3 file.', 'a wrong file gives a plain message: ' + why);
      await c.open(s.url + '?model=/q8.gguf&q=What+is+the+capital+of+France%3F'); await until("document.querySelector('.a')?.textContent.includes('Paris')");
      const a = await c.run(() => document.querySelector('.a')?.textContent); say(a?.startsWith('The capital of France is Paris'), 'asked through the address: ' + a?.slice(0, 60));
      await c.run(() => { if (document.getElementById('b').textContent === 'Stop') document.getElementById('f').requestSubmit(); }); say(await until("document.getElementById('b').textContent === 'Send'"), 'the Stop button ends the answer');
      await c.run(() => { document.getElementById('q').value = 'Why is the sky blue?'; document.getElementById('f').requestSubmit(); }); say(await until("document.querySelectorAll('.a')[1]?.textContent.length > 20"), 'a typed follow-up question is answered');
      if (process.env.SHOT) { await c.shot(process.env.SHOT, 900, 620); await c.open(s.url); await c.shot(process.env.SHOT.replace('.png', '-start.png'), 390, 700); }
    }
  } catch (e) { say(false, e.message); }
  await c.close(); s.close(); fs.rmSync(path.dirname(changed), {recursive: true, force: true});
}
process.exit(bad ? 1 : 0);
