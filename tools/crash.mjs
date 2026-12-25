/** Film strips of falls in the real game, headless: puts the rider in front of a car (or a rail, a tree, or lets the wheels throw him), and takes pictures of what follows, from the game's own camera and from one
 *  that stands beside the road, all on one sheet.
 *
 *    node tools/crash.mjs --car wagon --speed 16 --out wagon.png                    a wagon head-on
 *    node tools/crash.mjs --car van --speed 8 --offset 0.9                          clipped: metres to the right of the middle of the car, as the rider sees it
 *    node tools/crash.mjs --car pickup --speed 14 --cross 5                         rides across the lane right in front of it, m/s to the left (negative: to the right)
 *    node tools/crash.mjs --rail 1 --speed 20     --tree 1 --speed 15     --cause highside --speed 22     (any cause of src/game/types.ts)
 *    node tools/crash.mjs '{"a":{"car":"wagon"},"b":{"car":"van","speed":28,"night":1}}' --out folder       several sheets with one start of the game
 *
 *  More for each strip: pose tuck|stand|brake|slide, who 0..7, gear 0..3, night 1, s 1500 (where on the road, the nearest place that suits), side left|right (where the second camera stands; else where it sees best), at 0,0.1,... (seconds of
 *  the race after the hit), seed 5, view game|side for only one of the cameras. For all: --q low|medium|high, --w 800 --h 450 (size of a picture), --tile 400 (width on the sheet), --port, --frames 3, --blank 1
 *  only reckons and tells. Prints what the body did. In software a picture takes a few seconds. */
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import sharp from 'sharp';
import { createServer } from 'vite';

const { chromium } = createRequire(import.meta.url)('playwright');
const args = process.argv.slice(2), opt = (n, d) => { let v = d; for (let i; (i = args.lastIndexOf(`--${n}`)) >= 0;) v = args.splice(i, 2)[1]; return v; };
const out = opt('out', 'crash.png'), quality = opt('q', 'low'), w = +opt('w', 800), h = +opt('h', 450), tile = +opt('tile', 400), port = +opt('port', 5600), shadow = opt('shadow', '1024'), frames = +opt('frames', quality === 'low' ? 1 : 4), limit = +opt('limit', 1500), blank = opt('blank', '') !== '', across = +opt('across', 4);
const one = {}; for (const k of ['car', 'speed', 'offset', 'cross', 'rail', 'tree', 'cause', 'pose', 'who', 'gear', 'night', 's', 'side', 'at', 'seed', 'view', 'zoom']) { const v = opt(k, ''); if (v !== '') one[k] = v; }
const given = args[0], many = given ? JSON.parse(given.trim().startsWith('{') ? given : readFileSync(given, 'utf8')) : null, strips = many ?? { [out.replace(/^.*\/|\.png$/g, '')]: one }, folder = many ? out : dirname(out); mkdirSync(folder, { recursive: true });
const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`, root = resolve(import.meta.dirname, '..');

const server = await createServer({ root, server: { port, strictPort: false, hmr: false, watch: null }, logLevel: 'error', plugins: [{ name: 'assets', enforce: 'pre', configureServer(s) { s.middlewares.use((req, res, next) => {
  const url = decodeURIComponent((req.url ?? '').split('?')[0]), p = url.replace(/^\/assets\//, ''); if (p === url || p.includes('..')) return next(); const f = join(root, 'public/assets', p); if (!existsSync(f) || !statSync(f).isFile()) { res.statusCode = 404; return res.end('no such asset'); }
  res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res);
}); } }] }); await server.listen();
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--js-flags=--max-old-space-size=4096'] });
const killer = setTimeout(async () => { console.error(`gave up after ${limit} s`); await browser.close().catch(() => {}); process.exit(3); }, limit * 1000); let bad = 0;
const page = await browser.newPage({ viewport: { width: w, height: h } }); page.setDefaultTimeout(limit * 1000);
page.on('console', m => { if (m.type() === 'error' && !/404 \(Not Found\)|502 \(Bad Gateway\)|ws:|WebSocket|ERR_CONNECTION/.test(m.text())) { bad++; console.log(`[error] ${m.text().slice(0, 700)}`); } }); page.on('pageerror', e => { bad++; console.log(`[page] ${(e.stack ?? String(e)).slice(0, 900)}`); });
// always the same light shirt, which is easy to see against road and trees
await page.addInitScript(q => localStorage.setItem('duskline.1', JSON.stringify({ look: { who: 0, gear: 0, shirt: 15656144, pants: 5005444, helmet: 2763048, shoes: 9133111, skin: 14001536, hair: 4140322, board: 0, wheels: 14964266 }, settings: { quality: q, assist: 0 }, unlocks: { rockets: true, aliens: true } })), quality);
await page.goto(`${server.resolvedUrls.local[0]}?test&shadow=${shadow}`); await page.waitForFunction(() => window.duskline || window.dusklineFailed); const failed = await page.evaluate(() => window.dusklineFailed); if (failed) { console.log('failed:', failed); await browser.close(); process.exit(1); }
console.log(`loaded at ${at()}`);

await page.evaluate(() => {
  const D = window.duskline, DT = 1 / 60, render = D.engine.render, wrap = a => Math.atan2(Math.sin(a), Math.cos(a)); let now = performance.now(), last = null, quiet = true, /* race clock that the last frame took: less in slow motion */ pace = 1000 / 60;
  // the better pictures are built up from those before them: after frames that were left out they have to start anew
  let gap = true; D.engine.render = f => { last = f; if (quiet) gap = true; else { render(gap ? { ...f, cut: true } : f); gap = false; } };
  /** One frame of the game; everybody is posed, only the picture itself is left out. */
  D.frame = () => { now += DT * 1000; D.game.step(now, DT); D.game.paint(); };
  const ride = () => D.game.state.ride, road = s => { const r = D.track.at(s), l = Math.hypot(r.tx, r.tz); return { ...r, tx: r.tx / l, tz: r.tz / l, yaw: Math.atan2(r.tx, r.tz) }; };
  const straight = (s, by = 45) => { let k = 0; for (let q = -by; q <= by; q += 5) k = Math.max(k, Math.abs(D.track.at(s + q).kappa)); return k; }, clear = (s, ms) => ride().bots.every(b => Math.abs(b.state.s - s) > 45);

  /** Starts a ride and brings it to the moment before the fall. Returns what has been set up. */
  D.scene = async o => {
    const look = { ...D.model.look, who: +(o.who ?? 0) }, first = [0, 0, 0, 1, 0, 2, 3, 3][look.who]; look.gear = +(o.gear ?? first); D.game.actions.profile('Rider', look); D.size();
    const model = ['rider_a', 'rider_b', 'rider_c', 'rider_d', 'rider_e', 'rider_f', 'alien_a', 'alien_b'][look.who]; for (const f of [model, 'gear', 'hover']) while (!D.engine.shared.need(f)) await new Promise(r => setTimeout(r, 100)); while (D.stage.riders.prepare(100));
    const random = Math.random; Math.random = () => (+(o.seed ?? 5) * 0.137) % 1; D.game.actions.ride(0, o.night ? 1 : 0); Math.random = random; const r = ride(), v = +(o.speed ?? 16); if (!r) throw new Error('no ride');
    const wait = +(o.lead ?? 1.4), aim = +(o.s ?? 1500), go = t => { let n = 0; while (D.game.state.clock < t && n++ < 60 * 400) { now += DT * 1000; if (r.rider.crash) r.respawn(); D.game.step(now, DT); } };
    if (o.car) {
      // the time and place, near the one asked for, at which a car of this kind is alone on a straight piece of road
      const c = {}, kind = o.car; let best = null; for (let i = 0; i < r.traffic.count; i++) for (let ms = 16000; ms < 170000; ms += 250) {
        const s = r.traffic.where(i, ms); if (s < 250 || s > 4100 || !r.traffic.pose(i, ms, c) || c.kind !== kind) continue; const cost = Math.abs(s - aim) / 300 + straight(s) * 400 + (D.track.at(s).flags & 4 ? 3 : 0); if (!best || cost < best.cost) best = { cost, i, ms, s, d: c.d, v: c.speed };
      }
      if (!best) throw new Error(`no ${kind} on this road`); const off = +(o.offset ?? 0), cross = +(o.cross ?? 0), lead = cross ? 0.7 : wait; go(best.ms - lead * 1000); r.traffic.pose(best.i, D.game.state.clock, c); const left = (best.ms - D.game.state.clock) / 1000;
      const nose = kind === 'wagon' ? 2.78 : kind === 'van' ? 2.44 : 2.46, s1 = best.s - nose - 0.35, along = Math.sqrt(Math.max(1, v * v - cross * cross)), lane = ms => best.d + off + cross * Math.max(0, best.ms - ms) / 1000; D.lane = lane; D.lean = cross;
      r.put(s1 - along * left, lane(D.game.state.clock), v, cross ? Math.atan2(cross, along) : 0); D.about = { car: best.i, s: best.s, carSpeed: +best.v.toFixed(1) };
    } else {
      let s = aim, d = 1.6, turn = 0; D.lane = () => d; D.lean = 0;
      if (o.rail) { let best = null; for (let q = 300; q < 4100; q += 5) { const f = D.track.at(q).flags; if (!(f & 3) || f & 4 || !(D.track.at(q + 40).flags & (f & 3))) continue; const cost = Math.abs(q - aim) / 300 + straight(q, 30) * 300; if (!best || cost < best.cost) best = { cost, s: q, side: f & 2 ? 1 : -1 }; } s = best.s - 14; d = best.side * 0.8; turn = -best.side * +(o.angle ?? 0.45); D.lane = null; }
      if (o.tree) { let best = null; for (const t of D.obstacles) { if (t.kind !== 'tree' || t.r < 0.2) continue; const p = D.track.project(t.x, t.z, 0), over = Math.abs(p.d) - 3.9; if (over < 0.3 || over > 7 || p.s < 300 || p.s > 4100) continue; const cost = Math.abs(p.s - aim) / 300 + over / 3 + straight(p.s, 30) * 300; if (!best || cost < best.cost) best = { cost, s: p.s, d: p.d }; }
        s = best.s - 12; d = best.d * 0.45; turn = -Math.atan2(best.d - d, 12); D.lane = null; }
      go(16000); r.put(o.rail || o.tree ? s : s - v * wait, d, v, turn); D.about = { s };
    }
    D.spot = null; D.pose = o.pose ?? ''; D.cause = o.cause ?? ''; return { ...D.about, ...look, clock: Math.round(D.game.state.clock) };
  };
  /** Holds his line until he falls. Returns how long that took, or -1. */
  D.until = seconds => {
    const r = ride(), end = D.game.state.clock + seconds * 1000, from = D.game.state.clock; while (D.game.state.clock < end) {
      const q = r.rider, lane = D.lane?.(D.game.state.clock); let steer = 0; if (lane !== undefined && !D.lean) { const p = road(q.s + 6 + q.speed * 0.45), e = wrap(Math.atan2(p.x - p.tz * lane - q.x, p.z + p.tx * lane - q.z) - q.yaw); steer = Math.max(-1, Math.min(1, -e * 3.2)); }
      D.input.touch({ steer, tuck: D.pose === 'tuck', brake: D.pose === 'brake', slide: D.pose === 'slide' && D.game.state.clock > end - (seconds - 0.7) * 1000 }); D.frame(); if (D.cause && D.game.state.clock - from > 1400) r.trip(D.cause); if (r.rider.crash) { D.input.touch({ steer: 0, tuck: false, brake: false, slide: false }); D.t0 = D.game.state.clock - r.rider.crash.time * 1000; const c = r.rider; D.where = { x: c.crash.x, y: c.crash.y, z: c.crash.z, s: c.s, d: c.d }; return (D.game.state.clock - from) / 1000; }
    } return -1;
  };
  /** Goes on to `t` seconds after the hit, draws the last few frames and gives both pictures back. */
  D.shot = async (t, n, side, zoom, want, blank) => {
    const r = ride(); while (D.game.state.clock - D.t0 < t * 1000 - 1e-3 && r.rider.crash) { const left = t * 1000 - (D.game.state.clock - D.t0), was = D.game.state.clock; if (!blank && left < pace * (n + 0.1)) quiet = false; D.frame(); pace = D.game.state.clock - was; } if (!blank && quiet && last) { quiet = false; D.game.paint(); }
    const down = r.fallen('me'), f = down?.fall, q = r.rider, tell = { t: +((D.game.state.clock - D.t0) / 1000).toFixed(2), down: !!q.crash, high: f ? +f.high.toFixed(2) : 0, v: +(f ? Math.hypot(...f.vel) : q.speed).toFixed(1), still: f ? +f.still.toFixed(2) : 0, far: +Math.hypot(q.x - D.where.x, q.z - D.where.z).toFixed(1), lens: +Math.hypot(last.camera.x - q.x, last.camera.y - q.y - 0.5, last.camera.z - q.z).toFixed(1), slow: 0 };
    const png = async () => { const c = await D.engine.capture(), o = new OffscreenCanvas(c.w, c.h); o.getContext('2d').putImageData(new ImageData(c.data, c.w, c.h), 0, 0); const b = new Uint8Array(await (await o.convertToBlob({ type: 'image/png' })).arrayBuffer()); let s = ''; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); };
    const pictures = []; if (!blank) {
      await D.engine.g.queue.onSubmittedWorkDone(); if (want !== 'side') { if (!D.bright) { D.bright = await D.engine.settle(); render(last); await D.engine.g.queue.onSubmittedWorkDone(); } pictures.push(await png()); }
      if (want !== 'game') {
        // stands still beside the road a little farther down where nothing is in its way, not on the side of the cars if that can be helped, turns after him, and keeps him and a few metres around him in the picture
        D.spot ??= (() => {
          let best = null; for (const sd of side === 'left' ? [-1] : side === 'right' ? [1] : [1, -1]) for (const by of [3.5, 6, 1, 9, -2]) for (const k of [7.2, 8.4, 6.2, 9.6]) {
            const p = road(D.where.s + by), x = p.x - p.tz * k * sd, z = p.z + p.tx * k * sd; let bad = 0; for (const o of D.obstacles) { if (o.h < 0.6 || Math.hypot(o.x - x, o.z - z) > 26) continue; if (Math.hypot(o.x - x, o.z - z) < o.r + 0.9) bad += 9;
              for (let a = -4; a <= 16; a += 2) { const q = D.track.at(D.where.s + a), dx = q.x - x, dz = q.z - z, l = dx * dx + dz * dz, t = Math.max(0, Math.min(1, ((o.x - x) * dx + (o.z - z) * dz) / l)); if (Math.hypot(o.x - x - dx * t, o.z - z - dz * t) < o.r + 0.15) bad += o.h > 1.5 ? 1 : 0.3; } }
            const y = Math.max(D.engine.shared.land.height(x, z), D.track.surfaceY(D.where.s + by, Math.max(-6, Math.min(6, k * sd)))) + 1.5, drop = Math.abs(y - 1.5 - p.y), cost = bad + drop * 0.4 + Math.abs(by - 3.5) * 0.05 + Math.abs(k - 7.2) * 0.1 + (sd < 0 ? (D.about.car === undefined ? 0.6 : 4) : 0); if (!best || cost < best.cost) best = { cost, x, y, z };
          } return best;
        })();
        const { x, y, z } = D.spot;
        const m = f ? f.mid : [q.x, q.y + 0.8, q.z], floor = q.y - Math.max(0, (f ? f.high : 0) - 0.9), low = Math.min(m[1], floor + 1.1), away = Math.max(3, Math.hypot(m[0] - x, m[2] - z)), tall = Math.max(3.4, m[1] - floor + 2.2) / zoom;
        const c = { x, y, z, tx: m[0], ty: (Math.max(m[1], low) + floor + 0.6) / 2, tz: m[2], roll: 0, fov: Math.max(0.12, Math.min(1.15, 2 * Math.atan(tall / 2 / away))), focus: 6, aperture: 0 }; for (let i = 0; i < Math.max(1, n); i++) { render({ ...last, camera: c, cut: i === 0, motionBlur: 0, dt: 1 / 60 }); await D.engine.g.queue.onSubmittedWorkDone(); } pictures.push(await png());
      }
    }
    quiet = true; return { tell, pictures };
  };
});

const label = (text, wide) => Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${wide}" height="20"><rect width="${wide}" height="20" fill="#000" opacity="0.55"/><text x="6" y="14.5" font-size="12.5" fill="#fff" font-family="sans-serif">${text}</text></svg>`);
for (const [name, o] of Object.entries(strips)) {
  try {
    const set = await page.evaluate(o => window.duskline.scene(o), o), took = await page.evaluate(() => window.duskline.until(6)); console.log(`${name}: ${JSON.stringify(set)}, falls after ${took.toFixed(2)} s, at ${at()}`); if (took < 0) { bad++; console.log('  he did not fall'); continue; }
    const times = String(o.at ?? '0.02,0.1,0.2,0.35,0.55,0.8,1.1,1.45,1.8,2.2,2.7,3.2').split(',').map(Number), tiles = [], tall = Math.round(tile * h / w), views = o.view === 'game' || o.view === 'side' ? 1 : 2; let most = 0;
    for (const t of times) {
      const { tell, pictures } = await page.evaluate(([t, n, side, zoom, view, blank]) => window.duskline.shot(t, n, side, zoom, view, blank), [t, frames, o.side ?? '', +(o.zoom ?? 1), o.view ?? 'both', blank]); most = Math.max(most, tell.high);
      console.log(`  ${tell.t.toFixed(2)} s: ${tell.down ? `${tell.high.toFixed(2)} m high, ${tell.v} m/s, ${tell.far} m from the hit${tell.still ? `, still for ${tell.still} s` : ''}` : 'rides again'}, lens ${tell.lens} m away${blank ? '' : `, at ${at()}`}`);
      for (const [k, p] of pictures.entries()) tiles.push({ k, png: await sharp(Buffer.from(p, 'base64')).resize(tile, tall).composite([{ input: label(`${tell.t.toFixed(2)} s   ${tell.high.toFixed(1)} m high   ${tell.v} m/s   ${tell.far} m`, tile), left: 0, top: 0 }]).png().toBuffer() }); if (!tell.down) break;
    }
    if (blank) continue; const n = tiles.length / views, rows = Math.ceil(n / across), parts = tiles.map((q, i) => { const m = Math.floor(i / views); return { input: q.png, left: m % across * tile, top: (Math.floor(m / across) * views + q.k) * tall + Math.floor(m / across) * 6 }; }), file = many ? join(folder, `${name}.png`) : out;
    await sharp({ create: { width: Math.min(n, across) * tile, height: rows * views * tall + (rows - 1) * 6, channels: 3, background: '#fff' } }).composite(parts).png({ compressionLevel: 9 }).toFile(file); console.log(`${file}: ${most.toFixed(1)} m high, at ${at()}`);
  } catch (e) { bad++; console.log(`${name}: ${String(e.stack ?? e).slice(0, 1200)}`); }
}
console.log(`done at ${at()}, ${bad} error(s)`); clearTimeout(killer); await browser.close(); await server.close(); process.exit(bad ? 2 : 0);
