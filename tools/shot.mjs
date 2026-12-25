/**
 * Stills from the renderer, headless.   node tools/shot.mjs [views.json | '{"name":{...view}}'] [--out dir] [--w 960] [--h 540] [--q high] [--gl 1] [--overlay dir]
 * A view is {"s":200} (chase position at 200 m along the road) or {"at":[x,y,z],"to":[x,y,z],"above":true}; see tools/view.ts.
 * --gl 1 draws with WebGL 2 instead of WebGPU, --gl plain without the extensions that few phones have; both need --q low. --pack none does without compressed textures, --pack mobile takes those of phones.
 * --overlay serves files from another folder in place of missing ones under public/assets.
 */
import { createServer } from 'vite';
import { createRequire } from 'node:module';
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const args = process.argv.slice(2), opt = (n, d) => { let v = d; for (let i; (i = args.lastIndexOf(`--${n}`)) >= 0;) v = args.splice(i, 2)[1]; return v; };
const out = opt('out', 'shots'), w = +opt('w', 960), h = +opt('h', 540), quality = opt('q', 'high'), overlay = opt('overlay', ''), scale = opt('scale', '1'), shadow = opt('shadow', ''), port = +opt('port', 5190), prefix = opt('prefix', ''), grass = opt('grass', ''), off = opt('off', ''), pack = opt('pack', ''), tally = opt('tally', '') !== '', gl = opt('gl', ''), limit = +opt('limit', 240);
const spec = args[0] ?? '{"start":{"s":60}}', views = JSON.parse(spec.trim().startsWith('{') ? spec : readFileSync(spec, 'utf8'));
mkdirSync(out, { recursive: true });
const root = resolve(import.meta.dirname, '..');
const extra = { name: 'overlay', configureServer(s) { s.middlewares.use((req, res, next) => {
  const p = decodeURIComponent((req.url ?? '').split('?')[0]).replace(/^\/assets\//, ''); if (p === req.url || p.includes('..')) return next();
  const own = join(root, 'public/assets', p), alt = overlay && join(resolve(overlay), p), f = existsSync(own) && statSync(own).isFile() ? own : alt && existsSync(alt) && statSync(alt).isFile() ? alt : '';
  if (!f) { if (/^\/assets\//.test(req.url ?? '')) { res.statusCode = 404; return res.end('no such asset'); } return next(); }
  res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res);
}); } };
const server = await createServer({ root, server: { port, strictPort: false, hmr: false, watch: null }, plugins: [extra], logLevel: 'silent' }); await server.listen();
const url = `${server.resolvedUrls.local[0]}tools/view.html?w=${w}&h=${h}&q=${quality}&scale=${scale}${shadow ? `&shadow=${shadow}` : ''}${grass ? `&grass=${grass}` : ''}${off ? `&off=${off}` : ''}${pack ? `&pack=${pack}` : ''}${gl ? `&gl=${gl}` : ''}`;
const { chromium } = createRequire(import.meta.url)('playwright');
const debug = args.includes('--debug') && args.splice(args.indexOf('--debug'), 1).length > 0;
const browser = await chromium.launch({ ...(debug ? { env: { ...process.env, DEBUG: 'pw:browser' } } : {}), args: [...(debug ? ['--enable-logging=stderr'] : []), ...(gl ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan,WebGPU']), '--ignore-gpu-blocklist', '--js-flags=--max-old-space-size=4096'] });
let failed = 0; const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(1)} s`;
try {
  const page = await browser.newPage({ viewport: { width: 400, height: 300 } }); page.setDefaultTimeout(limit * 1000);
  page.on('console', m => { const t = m.text(); if ((m.type() === 'error' || m.type() === 'warning') && !/404 \(Not Found\)|Error while parsing WGSL|left out: models|is invalid due to a previous error/.test(t)) console.log(`[${m.type()}] ${t.slice(0, 1800)}`); }); page.on('pageerror', e => console.log('[page]', e.stack ?? e));
  await page.addInitScript(() => { let s = 7; Math.random = () => (s = s * 16807 % 2147483647) / 2147483647; });                        // the same picture every time, for comparing
  await page.goto(url); await page.waitForFunction(() => window.dk || window.dkFailed, null, { timeout: limit * 1000 });
  const bad = await page.evaluate(() => window.dkFailed); if (bad) throw new Error(bad);
  console.log(`ready after ${at()}: ${await page.evaluate(() => window.dk.engine.stats())}`);
  for (const [name, v] of Object.entries(views)) {
    await page.evaluate(v => window.dk.view(v), v); const f = join(out, `${prefix}${name}.png`); writeFileSync(f, Buffer.from(await page.evaluate(() => window.dk.png()), 'base64')); console.log(`${f} at ${at()}`);
    if (tally) { const t = await page.evaluate(() => window.dk.engine.shared.scene.tally()), sum = {}, per = {}; for (const e of t) { sum[e.view] = (sum[e.view] ?? 0) + e.tris; const k = `${e.view ? 'shadow' : 'view'} ${e.model} lod${e.lod}`; per[k] ??= [0, 0]; per[k][0] += e.n; per[k][1] += e.tris; } console.log(`  triangles: camera ${Math.round(sum[0] ?? 0)}, shadows ${[1, 2, 3, 4].map(v => Math.round(sum[v] ?? 0)).join(' ')}`); for (const [k, [n, tr]] of Object.entries(per).sort((a, b) => b[1][1] - a[1][1]).slice(0, 12)) console.log(`    ${k}: ${n} x, ${Math.round(tr)}`); }
  }
  const errs = await page.evaluate(() => window.dk.errors); if (errs.length) { failed = 1; console.log(`${errs.length} GPU errors, first: ${errs[0].slice(0, 1500)}`); }
} catch (e) { failed = 1; console.log(String(e.stack ?? e).slice(0, 4000)); } finally { await browser.close(); await server.close(); }
process.exit(failed);
