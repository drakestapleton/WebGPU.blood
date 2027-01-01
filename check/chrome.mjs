// SPDX-License-Identifier: MIT
// Atlas at the direction of Drake Stapleton
// Opens out/site in a real Chrome and lets a test run code in the page. No packages needed, only Node 22 or newer.
import {spawn} from 'node:child_process'; import fs from 'node:fs'; import http from 'node:http'; import os from 'node:os'; import path from 'node:path';

/** Serve a folder, plus single files under other names, on this computer only */
export async function serve(root, extra = {}) {
  const type = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.wasm': 'application/wasm', '.txt': 'text/plain; charset=utf-8'};
  const server = http.createServer((q, r) => {
    const name = decodeURIComponent(new URL(q.url, 'http://x').pathname), file = extra[name] ?? path.join(root, name === '/' ? 'index.html' : path.normalize(name));
    fs.stat(file, (e, s) => {
      if (e || !s.isFile()) { r.writeHead(404).end(); return; }
      r.writeHead(200, {'content-length': s.size, 'content-type': type[path.extname(file)] ?? 'application/octet-stream'}); fs.createReadStream(file).pipe(r);
    });
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return {url: `http://127.0.0.1:${server.address().port}/`, close: () => { server.close(); server.closeAllConnections(); }};
}

/** flags: extra Chrome switches. Gives {open, run, shot, close}. */
export async function chrome(flags = []) {
  const bin = [process.env.CHROME, '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(p => p && fs.existsSync(p));
  if (!bin) return null;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'blood-chrome-'));
  const gpu = process.platform === 'linux' ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan'] : ['--enable-unsafe-webgpu'];
  const p = spawn(bin, ['--headless=new', '--no-first-run', '--password-store=basic', '--use-mock-keychain', '--remote-debugging-port=0', '--user-data-dir=' + dir, ...(flags.length ? flags : gpu), 'about:blank'], {stdio: ['ignore', 'ignore', 'pipe']});
  const close = () => new Promise(r => { p.once('exit', () => { fs.rmSync(dir, {recursive: true, force: true, maxRetries: 5, retryDelay: 100}); r(); }); p.kill(); });
  const port = await new Promise((r, j) => { let b = ''; p.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/[^/]+:(\d+)/); if (m) r(m[1]); }); setTimeout(() => j(Error('Chrome did not start: ' + b.slice(-300))), 30000).unref(); });
  const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page'), ws = new WebSocket(page.webSocketDebuggerUrl), wait = {}; let id = 0, loaded = () => {};
  await new Promise(r => { ws.onopen = r; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { wait[m.id](m); delete wait[m.id]; } else if (m.method === 'Page.loadEventFired') loaded(); else if (m.method === 'Runtime.exceptionThrown') console.log('page error:', m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); };
  const send = (method, params = {}) => new Promise(r => { wait[++id] = r; ws.send(JSON.stringify({id, method, params})); });
  await send('Page.enable'); await send('Runtime.enable');
  return {
    close,
    open: async url => { const l = new Promise(r => { loaded = r; }); await send('Page.navigate', {url}); await l; },
    /** Run an async function's text in the page and give its answer */
    run: async (fn, ...args) => {
      const m = await send('Runtime.evaluate', {expression: `(${fn})(...${JSON.stringify(args)})`, awaitPromise: true, returnByValue: true});
      if (m.error || m.result.exceptionDetails) throw Error(m.error?.message ?? m.result.exceptionDetails.exception?.description ?? m.result.exceptionDetails.text); return m.result.result.value;
    },
    shot: async (file, width, height) => {
      await send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: width < 500}); await new Promise(r => setTimeout(r, 200));
      fs.writeFileSync(file, Buffer.from((await send('Page.captureScreenshot', {format: 'png'})).result.data, 'base64'));
    },
  };
}
