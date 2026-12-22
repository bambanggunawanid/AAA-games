/** Builds the sound engine the way the game ships it (bundled, minified) and starts it inside a sandboxed frame under different content policies.
 *    node tests/audio/sandbox.mjs */
import { createRequire } from 'node:module';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { build } from 'vite';

const root = new URL('../..', import.meta.url).pathname, { chromium } = createRequire(import.meta.url)('playwright');
const built = await build({ root, configFile: false, logLevel: 'error', build: { write: false, minify: true, target: 'es2022', lib: { entry: join(root, 'tests/audio/page.ts'), name: 'dk', formats: ['iife'] } } });
const code = (Array.isArray(built) ? built[0] : built).output[0].code;
const run = `dkRender('slide').then(r => { const u = atob(r.wav.slice(0, 4e6)), b = new Uint8Array(u.length); for (let i = 0; i < u.length; i++) b[i] = u.charCodeAt(i); let top = 0; for (const x of new Float32Array(b.buffer)) top = Math.max(top, Math.abs(x)); parent.postMessage({ worklet: r.worklet, top, secure: isSecureContext }, '*'); }, e => parent.postMessage({ error: String(e) }, '*'));`;
const cases = {
  'no policy': '', 'blob and data': "script-src 'unsafe-inline' blob: data:", 'blob only': "script-src 'unsafe-inline' blob:", 'data only': "script-src 'unsafe-inline' data:", 'own files only': "script-src 'unsafe-inline' http://localhost:*", 'inline only': "script-src 'unsafe-inline'",
};
const server = createServer((q, r) => {
  const path = decodeURIComponent(new URL(q.url, 'http://x').pathname), file = join(root, 'public', path);
  r.setHeader('access-control-allow-origin', '*');
  if (path === '/') return r.setHeader('content-type', 'text/html').end('<!doctype html>');
  if (path === '/frame') { const csp = cases[new URL(q.url, 'http://x').searchParams.get('c')]; if (csp) r.setHeader('content-security-policy', csp); return r.setHeader('content-type', 'text/html').end(`<!doctype html><script>${code.replace(/<\/script/g, '<\\/script')}</script><script>${run}</script>`); }
  if (!path.includes('..') && existsSync(file)) return r.setHeader('content-type', path.endsWith('.js') ? 'text/javascript' : 'application/octet-stream').end(readFileSync(file));
  r.statusCode = 404; r.end();
}).listen(0, '127.0.0.1');
await new Promise(r => server.once('listening', r));
const browser = await chromium.launch(); let bad = 0;
try {
  const page = await browser.newPage(); await page.goto(`http://localhost:${server.address().port}/`);
  for (const name of Object.keys(cases)) {
    const r = await page.evaluate(c => new Promise(ok => { const f = document.createElement('iframe'); f.sandbox = 'allow-scripts'; f.src = '/frame?c=' + encodeURIComponent(c); addEventListener('message', e => { f.remove(); ok(e.data); }, { once: true }); document.body.append(f); }), name);
    if (r.error || !(r.top > 0.05)) bad++;
    console.log(name.padEnd(16), r.error ?? `${r.worklet ? 'AudioWorklet' : 'fallback    '}  peak ${r.top.toFixed(2)}  secure ${r.secure}`);
  }
} finally { await browser.close(); server.close(); }
process.exit(bad ? 1 : 0);
