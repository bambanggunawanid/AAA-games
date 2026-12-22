/** Renders scenes through the real engine in Chromium and writes wav files.
 *    node tests/audio/render.mjs <out folder> [scene ...] [--fallback] [--built]      without names: all scenes
 *  --fallback renders without AudioWorklet, --live checks the public interface on a running context, --cost measures the page's share. */
import { mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createServer } from 'vite';
import { wav } from './kernel.mjs';

const args = process.argv.slice(2), flag = k => args.includes('--' + k), [out, ...names] = args.filter(a => !a.startsWith('--')), root = new URL('../..', import.meta.url).pathname;
const { chromium } = createRequire(import.meta.url)('playwright');
const server = await createServer({ root, configFile: false, logLevel: 'error', cacheDir: join(process.env.DK_CACHE ?? tmpdir(), 'dk-audio-vite'), server: { port: 0, host: '127.0.0.1', hmr: false, watch: null }, optimizeDeps: { noDiscovery: true, include: [] } });
await server.listen();
const url = `http://127.0.0.1:${server.httpServer.address().port}`, browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required'] });
try {
  const page = await browser.newPage();
  page.on('console', m => console.log('page:', m.text())); page.on('pageerror', e => console.log('page error:', e.message));
  await page.route('**/blank.html', r => r.fulfill({ contentType: 'text/html', body: '<!doctype html><title>.</title>' }));
  await page.goto(url + '/blank.html'); await page.evaluate(() => import('/tests/audio/page.ts'));
  mkdirSync(out, { recursive: true });
  if (flag('live')) console.log('live:', JSON.stringify(await page.evaluate(() => globalThis.dkLive())));
  if (flag('cost')) console.log('update():', (await page.evaluate(() => globalThis.dkCost())).update.toFixed(3), 'ms per frame');
  const list = names.length ? names : flag('live') || flag('cost') ? [] : await page.evaluate(async () => Object.keys((await import('/tests/audio/scenes.ts')).scenes));
  for (const name of list) {
    const r = await page.evaluate(([n, w]) => globalThis.dkRender(n, { worklet: w }), [name, !flag('fallback')]), b = Buffer.from(r.wav, 'base64'), x = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), n = x.length / 2, c = [new Float32Array(n), new Float32Array(n)];
    for (let i = 0; i < n; i++) { c[0][i] = x[2 * i]; c[1][i] = x[2 * i + 1]; }
    writeFileSync; wav(join(out, name + (flag('fallback') ? '-fallback' : '') + '.wav'), c);
    console.log(`${name.padEnd(10)} ${r.seconds} s  worklet ${r.worklet}  rendered in ${(r.ms / 1000).toFixed(1)} s = ${(r.ms / r.seconds / 10).toFixed(1)}% of a core`);
  }
} finally { await browser.close(); await server.close(); }
