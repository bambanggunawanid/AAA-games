/** How near the light way comes with fewer pixels to a picture in which every pixel of the screen was drawn, in numbers, at a few places along the road:
 *    node tools/sharp.mjs <folder> [--rows 360,432,540,649] [--w 2402 --h 1081] [--views views.json] [--only open,night] [--old <folder with another version of the game>] [--same 1] [--port 5945]
 *  `--rows` are lines that are really drawn. For each number three pictures are compared with the full one: on the canvas the game would take for so many pixels, on a canvas as fine as the screen, and by the other version.
 *  `--same` also compares both versions where neither has to bring anything up: how much the look itself has changed. A canvas that is coarser than the screen is brought up as browsers do it. PSNR in dB and SSIM (1 = alike), more is better; crisp: strength of the finest detail next to the full picture. The pictures stay in the folder. */
import { createServer } from 'vite';
import { createRequire } from 'node:module';
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';

const require = createRequire(import.meta.url), sharp = require('sharp'), { chromium } = require('playwright'), args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i >= 0 ? args.splice(i, 2)[1] : d; };
const rows = opt('rows', '360,432,540,649').split(',').map(Number), W = +opt('w', 2402), H = +opt('h', 1081), old = opt('old', ''), port = +opt('port', 5945), only = opt('only', ''), same = opt('same', ''), limit = +opt('limit', 900), root = resolve(import.meta.dirname, '..');
const VIEWS = {
  open: { s: 548, d: 1.2, back: 4.2, up: 1.8, riders: [{ s: 550, d: 0.9 }, { s: 558, d: -0.6, who: 3, gear: 1 }], cars: [{ kind: 'wagon', s: 580, d: -2 }], frames: 3 }, oaks: { s: 200, d: 1.4, back: 4.2, up: 1.8, riders: [{ s: 202, d: 1.2 }], cars: [{ kind: 'van', s: 228, d: -2 }], frames: 3 },
  bend: { s: 2620, d: 1, back: 4.2, up: 1.8, riders: [{ s: 2622, d: 0.4 }], cars: [{ kind: 'pickup', s: 2650, d: -2 }], frames: 3 }, night: { s: 640, d: 1.2, back: 4.2, up: 1.8, night: 1, riders: [{ s: 642, d: 0.9, flags: 16384 }], cars: [{ kind: 'wagon', s: 670, d: -2 }], frames: 3 },
}, file = opt('views', ''), views = Object.entries(file ? JSON.parse(readFileSync(file, 'utf8')) : VIEWS).filter(([n]) => !only || only.split(',').includes(n)), out = resolve(args[0] ?? 'sharp'); mkdirSync(out, { recursive: true });
const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`, killer = setTimeout(() => { console.error(`gave up after ${limit} s`); process.exit(3); }, limit * 1000);

/** Opens the bench of one version and gives pictures of the same moment on canvases of different sizes. */
async function open(folder, n) {
  const assets = { name: 'assets', configureServer(s) { s.middlewares.use((q, res, next) => { const p = decodeURIComponent((q.url ?? '').split('?')[0]); if (!p.startsWith('/assets/') || p.includes('..')) return next(); const f = join(root, 'public', p); if (!existsSync(f) || !statSync(f).isFile()) { res.statusCode = 404; return res.end(); } res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res); }); } };
  const server = await createServer({ root: folder, configFile: join(folder, 'vite.config.ts'), server: { port: port + n, strictPort: false, hmr: false, watch: null }, plugins: [assets], logLevel: 'silent' }); await server.listen();
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--js-flags=--max-old-space-size=4096'] }), page = await browser.newPage({ viewport: { width: 400, height: 300 } }); page.setDefaultTimeout(limit * 1000); page.on('pageerror', e => console.log('[page]', String(e.stack ?? e).slice(0, 600)));
  await page.addInitScript(() => { let s = 7; Math.random = () => (s = s * 16807 % 2147483647) / 2147483647; }); await page.goto(`${server.resolvedUrls.local[0]}tools/view.html?w=320&h=144&q=low&gl=1&scale=1&shadow=1024`); await page.waitForFunction(() => window.dk || window.dkFailed); const bad = await page.evaluate(() => window.dkFailed); if (bad) throw new Error(bad);
  await page.evaluate(() => { const e = window.dk.engine, draw = e.render; e.render = f => { window.moment = { ...f, camera: { ...f.camera }, cut: false }; draw(f); }; const q = e.g.queue, put = q.writeBuffer; q.writeBuffer = (b, at, d, ...a) => { if (b.label === 'final options') new Float32Array(d, a[0] ?? 0, 2)[1] = 0; return put.call(q, b, at, d, ...a); };          // no grain: the same in all pictures as fine as the screen, it would count for them
    window.shoot = async (w, h, scale) => { e.setQuality({ ...e.quality, name: 'fixed', scale }); e.resize(w, h); for (let i = 0; i < 2; i++) { draw(window.moment); await e.g.queue.onSubmittedWorkDone(); } const s = e.stats().split(' ')[0]; return [s, await window.dk.png()]; }; });
  return { place: v => page.evaluate(async v => { window.dk.engine.resize(320, 144); await window.dk.view(v); }, v), async shoot(w, h, scale, name) { const [size, png] = await page.evaluate(a => window.shoot(...a), [w, h, scale]), f = join(out, `${name}.png`); await sharp(Buffer.from(png, 'base64')).resize(W, H, { fit: 'fill', kernel: 'linear' }).png().toFile(f); return { size, px: await grey(f) }; }, async close() { await browser.close(); await server.close(); } };
}
const grey = async f => { const b = await sharp(f).removeAlpha().raw().toBuffer(), o = new Float32Array(W * H); for (let i = 0; i < o.length; i++) o[i] = (b[i * 3] + 2 * b[i * 3 + 1] + b[i * 3 + 2]) / 1020; return o; };
/** Means over squares of 7 by 7, and then what the usual formula makes of them. */
function judge(a, b) {
  let e = 0; for (let i = 0; i < a.length; i++) e += (a[i] - b[i]) ** 2; const R = 7, sums = f => { const s = new Float64Array((W + 1) * (H + 1)); for (let y = 0; y < H; y++) { let r = 0; for (let x = 0; x < W; x++) { r += f(y * W + x); s[(y + 1) * (W + 1) + x + 1] = s[y * (W + 1) + x + 1] + r; } } return (x, y) => (s[(y + R) * (W + 1) + x + R] - s[y * (W + 1) + x + R] - s[(y + R) * (W + 1) + x] + s[y * (W + 1) + x]) / (R * R); };
  const ma = sums(i => a[i]), mb = sums(i => b[i]), aa = sums(i => a[i] * a[i]), bb = sums(i => b[i] * b[i]), ab = sums(i => a[i] * b[i]); let s = 0, n = 0; for (let y = 0; y + R <= H; y += 2) for (let x = 0; x + R <= W; x += 2) { const p = ma(x, y), q = mb(x, y), va = aa(x, y) - p * p, vb = bb(x, y) - q * q, c = ab(x, y) - p * q; s += (2 * p * q + 1e-4) * (2 * c + 9e-4) / ((p * p + q * q + 1e-4) * (va + vb + 9e-4)); n++; }
  const fine = p => { let d = 0; for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) { const i = y * W + x; d += Math.abs(p[i + 1] - p[i]) + Math.abs(p[i + W] - p[i]); } return d; }; return [-10 * Math.log10(e / a.length), s / n, fine(a) / fine(b)];
}
const now = await open(root, 0), was = old ? await open(resolve(old), 1) : null, { CANVAS } = await import(join(root, 'src/engine/quality.ts')), sum = {}; console.log(`ready at ${at()}`);
for (const [name, v] of views) {
  await now.place(v); await was?.place(v); const full = await now.shoot(W, H, 1, `${name}-full`); if (was && same) { const o = await was.shoot(W, H, 1, `${name}-old-full`), n = await now.shoot(...o.size.split('x').map(Number), 1, `${name}-new-full`), [p, s] = judge(o.px, n.px); let most = 0; for (let i = 0; i < o.px.length; i++) most = Math.max(most, Math.abs(o.px[i] - n.px[i])); console.log(`${name}: all pixels drawn, both versions: psnr ${p.toFixed(1)}, ssim ${s.toFixed(5)}, most ${(most * 255).toFixed(1)} of 255`); }
  for (const r of rows) {
    const ways = [['now', now, Math.min(1, Math.sqrt(CANVAS.per) * r / H)], ['now, canvas as fine as the screen', now, 1], ...(was ? [['old', was, 0]] : [])];
    for (const [k, page, c] of ways) { const o = c ? await page.shoot(Math.round(W * c), Math.round(H * c), r / Math.round(H * c), `${name}-${r}-${c === 1 ? 'fine' : 'now'}`) : await page.shoot(W, H, r / 719, `${name}-${r}-old`), j = judge(o.px, full.px), t = (sum[r] ??= {})[k] ??= { size: o.size, n: 0, j: [0, 0, 0] }; t.n++; j.forEach((x, i) => { t.j[i] += x; }); }
  } console.log(`${name} at ${at()}`);
}
await now.close(); await was?.close(); clearTimeout(killer);
console.log(`\ndrawn rows   canvas      psnr   ssim    crisp   (screen ${W}x${H}, ${views.length} places)`); for (const [r, ways] of Object.entries(sum)) for (const [k, { size, n, j }] of Object.entries(ways)) console.log(`${r.padStart(6)}      ${size.padEnd(10)}  ${(j[0] / n).toFixed(2)}  ${(j[1] / n).toFixed(4)}  ${(j[2] / n).toFixed(3)}   ${k}`);
process.exit(0);
