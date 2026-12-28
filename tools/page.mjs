/** What the page itself costs a phone in every picture of a ride: JavaScript by part, style, layout, painting, garbage, and how much of the screen the interface lays over the picture again.
 *  It opens the game as it is built, with a WebGL that does nothing, so that only the page counts and not a graphics card that is not there.
 *    node tools/page.mjs [ride night many fight crash start finish pause] [--pictures 240] [--w 800] [--h 360] [--dpr 2] [--of DIR] [--slow 5] [--profile 30] [--garbage 30] [--hide .dk] [--json out.json] [--port 5930]
 *  Times are those of this computer in ms, counted as work of the thread, so that a busy machine disturbs them little; a common phone needs four to six times as long.
 *    all      everything on the main thread for one picture, without `render`, which is the engine's own part (and here without a driver)
 *    step     simulation, camera, model of the interface (and in the lines about single pictures `press`: what a pressed button does at once)    sound   what is told to the sound    stage   people, cars, lamps, dust
 *    ui       the interface's own JavaScript    page   what the browser makes of it: style, layout, paint, layers, commit    raster   painting itself, on another thread
 *    over     how often the whole screen is blended with something of the interface    writes   changes of the document in a picture
 *  --slow 5: the same with a processor that is five times slower by order of the browser, in time as it passes; then it is counted how many pictures come too late for 60 a second.
 *  Below each line: what the page column consists of, and which pictures took longest because of what.
 *  --profile n, --garbage n: the n functions that take most time, or leave most behind for the collector. --of: another work copy, to compare with. */
import { createReadStream, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { SourceMap, createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { basename, extname, join, resolve } from 'node:path';
import { build } from 'vite';

process.on('unhandledRejection', e => { console.error(String(e?.stack ?? e).slice(0, 900)); process.exit(1); });
const { chromium } = createRequire(import.meta.url)('playwright'), args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i < 0 ? d : args.splice(i, 2)[1]; };
const root = resolve(opt('of', join(import.meta.dirname, '..'))), w = +opt('w', 800), h = +opt('h', 360), dpr = +opt('dpr', 2), pictures = +opt('pictures', 240), slow = +opt('slow', 1), port = +opt('port', 5930), limit = +opt('limit', 170), profile = +opt('profile', 0), garbage = +opt('garbage', 0), hide = opt('hide', ''), json = opt('json', ''), keep = opt('trace', '');
const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`, scenes = args.length ? args : ['ride'], wait = ms => new Promise(ok => setTimeout(ok, ms));

/* ---------- the built game, names left as they are, and the files it asks for ---------- */
const dist = mkdtempSync(join(tmpdir(), 'duskline-page-')); await build({ root, configFile: join(root, 'vite.config.ts'), publicDir: false, logLevel: 'error', build: { outDir: dist, emptyOutDir: true, minify: false, sourcemap: 'hidden' } });
const maps = new Map(readdirSync(join(dist, 'app')).filter(f => f.endsWith('.js.map')).map(f => [f.slice(0, -4), new SourceMap(JSON.parse(readFileSync(join(dist, 'app', f), 'utf8')))]));
/** Where a function of the built page comes from. */
const home = c => { const m = maps.get(basename(c.url ?? '')), e = m?.findEntry(c.lineNumber, c.columnNumber); return e?.originalSource ? { file: e.originalSource.replace(/^.*?src\//, ''), line: e.originalLine + 1 } : { file: c.url ? 'the tool' : 'the browser', line: 0 }; };
const TYPE = { html: 'text/html', js: 'text/javascript', css: 'text/css', json: 'application/json', wasm: 'application/wasm', woff2: 'font/woff2', svg: 'image/svg+xml', png: 'image/png', jpg: 'image/jpeg', webp: 'image/webp', ogg: 'audio/ogg', mp3: 'audio/mpeg' };
const server = createServer((q, r) => {
  let p = decodeURIComponent(q.url.split('?')[0]); if (p === '/') p = '/index.html'; if (p === '/rooms' || p === '/times') { r.setHeader('content-type', 'application/json'); return r.end('[]'); }
  const f = p.startsWith('/assets/') ? join(root, 'public', p) : join(dist, p); if (p.includes('..') || !existsSync(f) || !statSync(f).isFile()) { r.statusCode = 404; return r.end(); }
  r.setHeader('content-type', TYPE[extname(f).slice(1)] ?? 'application/octet-stream'); r.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(r);
}); await new Promise((ok, no) => { server.once('error', no); server.listen(port, ok); });

/* ---------- a phone without a graphics card ---------- */
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required', `--force-device-scale-factor=${dpr}`, '--enable-precise-memory-info', '--js-flags=--max-old-space-size=2048'] });
const end = async code => { clearTimeout(killer); await browser.close().catch(() => {}); server.close(); rmSync(dist, { recursive: true, force: true }); process.exit(code); }, killer = setTimeout(() => { console.error(`gave up after ${limit} s`); void end(3); }, limit * 1000);
const context = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: dpr, isMobile: true, hasTouch: true, userAgent: 'Mozilla/5.0 (Linux; Android 14; Pixel 8; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/143.0.0.0 Mobile Safari/537.36' }), page = await context.newPage(); page.on('pageerror', e => console.log('[page]', String(e.stack ?? e).slice(0, 900)));
await page.addInitScript(() => {
  localStorage.setItem('duskline.1', JSON.stringify({ settings: { quality: 'low' }, step: 1, light: true, duel: 7, rides: 5, unlocks: { rockets: true, aliens: true } }));
  // every call to WebGL is taken and nothing is done
  const real = WebGL2RenderingContext, G = {}; for (const k of Object.getOwnPropertyNames(real)) if (typeof real[k] === 'number') G[k] = real[k];
  for (const k of Object.getOwnPropertyNames(real.prototype)) if (k !== 'constructor' && typeof Object.getOwnPropertyDescriptor(real.prototype, k).value === 'function') G[k] = /^(create|fenceSync|getUniformLocation)/.test(k) ? () => ({}) : () => undefined;
  const EXT = { EXT_color_buffer_float: {}, KHR_parallel_shader_compile: { COMPLETION_STATUS_KHR: 1 }, EXT_texture_filter_anisotropic: {}, WEBGL_compressed_texture_astc: {}, WEBGL_compressed_texture_etc: {} }, yes = () => true; let blocks = 0;
  Object.assign(G, { getExtension: n => EXT[n] ?? null, checkFramebufferStatus: () => G.FRAMEBUFFER_COMPLETE, getParameter: p => (p === G.RENDERER ? 'nothing' : 16), getShaderParameter: yes, getProgramParameter: yes, getUniformBlockIndex: () => blocks++ % 8, clientWaitSync: () => G.CONDITION_SATISFIED, getError: () => 0, isContextLost: () => false, getShaderInfoLog: () => '', getProgramInfoLog: () => '' });
  Element.prototype.setPointerCapture = () => {};              // the fingers of this tool are no real ones
  const get = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (kind, ...a) { return kind === 'webgl2' ? G : get.call(this, kind, ...a); };
});
await page.goto(`http://localhost:${port}/?test&gl=1`); await page.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: limit * 1000 }); const failed = await page.evaluate(() => window.dusklineFailed); if (failed) { console.log(failed); await end(1); }
await page.keyboard.press('Shift'); await page.evaluate(() => duskline.engine.enrich()); await page.waitForFunction(() => { duskline.game.step(performance.now(), 1 / 60); return duskline.audio.stream(); }, null, { timeout: 20000, polling: 50 }).catch(() => console.log('no sound'));
await page.evaluate(({ hide }) => {
  const D = window.duskline, DT = 1 / 60, wrap = a => Math.atan2(Math.sin(a), Math.cos(a)), P = window.P = { part: {}, now: performance.now(), writes: 0, count: 0, D };
  // the canvas of the game shows something new in every picture that is drawn, and that alone makes the browser put the page together again
  const view = document.getElementById('view'), show = document.createElement('canvas'); show.width = 16; show.height = 9; show.style.cssText = 'position:fixed;inset:0;width:100%;height:100%'; view.after(show); view.style.display = 'none'; const gl = show.getContext('webgl', { alpha: false, antialias: false, depth: false });
  if (hide) document.head.append(Object.assign(document.createElement('style'), { textContent: `${hide} { display: none !important; }` }));
  P.drive = () => {                                             // follows the racing line, brakes by sliding where the bend comes too fast, uses what there is
    const s = D.game.state.ride; if (!s) return; const r = s.rider, n = D.game.state.clock, p = D.track.at(r.s + 5 + r.speed * 0.5), d = p.line * 0.75, e = wrap(Math.atan2(p.x + p.rx * d - r.x, p.z + p.rz * d - r.z) - r.yaw), heat = Math.max(...D.model.hud.roadHeat.slice(0, 26)), blink = Math.floor(n / 250) % 2 === 0;
    P.want = P.off ? { steer: 1, tuck: true, slide: false, brake: false } : { steer: Math.max(-1, Math.min(1, -e * 3.4)), skill: s.arena.energy >= 1 && blink, fire: (s.arena.lock?.hold ?? 0) >= 1 && blink, tuck: r.speed < 5 || (heat < 0.05 && Math.abs(e) < 0.12), brake: heat > 0.3 && heat < 0.6, slide: heat > 0.6 || (r.crash !== null && blink) };
  };
  /** The same with two thumbs on the glass, as on a phone: there the knob goes with the left one in every picture. */
  const touch = (type, id, on, x, y) => on.dispatchEvent(new PointerEvent(type, { pointerId: id, clientX: x, clientY: y, pointerType: 'touch', isPrimary: id === 1, bubbles: true, cancelable: true })), find = q => document.querySelector(q); let pressed = '';
  P.thumbs = () => {
    const c = P.want, area = find('.touch .steer'), line = find('.touch .line'); if (!c || D.model.screen !== 'ride' || D.model.paused || D.model.crash) return; const x0 = innerWidth * 0.2, y = innerHeight * 0.72; if (!line.classList.contains('on')) { pressed = ''; touch('pointerdown', 1, area, x0, y); }
    touch('pointermove', 1, area, x0 + (c.steer ? Math.sign(c.steer) * (0.07 + 0.93 * Math.abs(c.steer)) : 0) * (P.reach ??= line.clientWidth / 2), y); const key = ['fire', 'skill', 'slide', 'brake', 'tuck'].find(k => c[k]) ?? ''; if (key === pressed) return; const pad = find('.touch .thumb'); if (pressed) touch('pointerup', 2, pad, 0, 0); pressed = key;
    if (key) { const b = find(`.touch .ring.${key}`).getBoundingClientRect(); touch('pointerdown', 2, pad, b.x + b.width / 2, b.y + b.height / 2); }
  };
  P.go = sec => { for (let i = 0; i < Math.round(sec / DT); i++) { P.drive(); if (P.want) D.input.touch(P.want); P.now += 1000 * DT; D.game.step(P.now, DT); } }; P.until = test => { for (let i = 0; i < 40000 && !test(); i++) P.go(DT); };
  const render = D.engine.render, hear = D.audio.update; let scene = null; D.engine.render = f => { scene = f; };
  new MutationObserver(l => { P.writes += l.length; }).observe(document.querySelector('.dk'), { subtree: true, childList: true, characterData: true, attributes: true });
  /** Runs `n` pictures as the page does, every part in a call of its own, so that the browser's own record tells them apart. */
  P.run = (n, each) => new Promise(done => {
    let left = n, frame = null; P.count = n; P.writes = 0; D.audio.update = f => { frame = f; };
    const part = (name, f) => { const me = () => { if (left > 0) P.part[requestAnimationFrame(me)] = name; f(); }; P.part[requestAnimationFrame(me)] = name; };
    part('tool', () => { P.drive(); P.now += 1000 * DT; left--; if (left <= 0) { D.audio.update = hear; setTimeout(done, 60); } });
    part('press', () => each?.(n - left - 1)); part('ui', () => P.thumbs()); part('step', () => D.game.step(P.now, DT)); part('sound', () => { if (frame) hear(frame); frame = null; }); part('stage', () => D.game.paint()); part('render', () => { if (scene) { render(scene); if (gl) { gl.clearColor(left % 2, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); } } scene = null; });
  });
  /** What leads up to each scene, and what happens in it. The ride gets the same seed every time, whatever else asks for chance just then: the same rivals, cars and crates, and in `crash` the same tree. */
  const chance = seed => () => { seed = (seed + 0x6d2b79f5) >>> 0; let t = Math.imul(seed ^ (seed >>> 15), seed | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const begin = (mode = 0, night = 0) => { Math.random = () => 0.37; D.game.actions.ride(mode, night); Math.random = chance(11); P.off = false; }, clock = s => () => D.game.state.clock > s * 1000, L = D.track;
  P.scenes = {
    ride: [() => { begin(); P.until(clock(20)); }], night: [() => { begin(0, 1); P.until(clock(20)); }],
    fight: [() => { begin(1); P.until(clock(38)); }], start: [() => { if (D.game.state.ride) D.game.actions.quit(); P.want = null; for (let i = 0; i < 90; i++) D.game.step(P.now += 1000 * DT, DT); }, i => { if (i === 20) begin(); }],
    crash: [() => { begin(); P.until(clock(18)); P.off = true; P.until(() => D.game.state.ride.rider.crash); P.off = false; P.want = null; D.input.touch({ steer: 0, tuck: false, slide: false, brake: false }); const was = P.drive; P.drive = () => {}; P.back = () => { P.drive = was; }; }],
    finish: [() => { begin(); P.until(clock(110)); D.game.state.ride.put(L.finish - 14, 0.5, 14); P.go(0.2); }], pause: [() => { begin(); P.until(clock(20)); }, i => { if (i === 30) for (const type of ['keydown', 'keyup']) document.body.dispatchEvent(new KeyboardEvent(type, { key: 'Escape', code: 'Escape', bubbles: true })); }],
    many: [async () => {                                        // a room with fifteen others, who ride all around
      const g = D.game, n = g.state.net; g.actions.open('friends'); g.actions.createRoom(); for (let i = 0; i < 400 && D.model.screen !== 'lobby'; i++) { await new Promise(ok => setTimeout(ok, 50)); P.now = performance.now(); g.step(P.now, DT); } if (D.model.screen !== 'lobby') throw new Error('no room opened');
      const look = i => ({ ...D.model.look, who: i % 6, gear: i % 6 === 5 ? 2 : i % 3 === 1 ? 1 : 0, shirt: (i * 0x35a7c1 + 0x406080) & 0xffffff }), fake = new Map(Array.from({ length: 15 }, (_, i) => [`x${i}`, { id: `x${i}`, name: `Friend ${i + 1}`, look: look(i), status: 'riding', isSelf: false, isHost: false, finishMs: null, ping: 40, lastSeen: 0, i }])), own = Object.getOwnPropertyDescriptor(n, 'players').get;
      let all = null, last = null; Object.defineProperty(n, 'players', { get() { const p = own.call(n); if (p !== last) { last = p; all = new Map([...p, ...fake]); } return all; }, configurable: true }); const sample = n.sample, heard = n.heard;
      const place = (i, o) => { const r = D.game.state.ride?.rider, s = Math.max(5, (r?.s ?? 40) + (i % 8) * 5.5 - 13 + 3 * Math.sin(P.now / 1700 + i)), d = ((i * 7) % 5 - 2) * 0.7, a = L.at(s), v = r?.speed ?? 0; return Object.assign(o, { t: D.game.state.clock, x: a.x + a.rx * d, y: a.y + a.ry * d, z: a.z + a.rz * d, vx: a.tx * v, vy: a.ty * v, vz: a.tz * v, yaw: Math.atan2(a.tx, a.tz), board: 0, lean: 0.5 * Math.sin(P.now / 900 + i), crouch: 0.5, slide: i % 5 ? 0 : 0.4, steer: 0, s, flags: 0, score: 100 * i }); };
      n.sample = (id, t, o) => (fake.has(id) ? place(fake.get(id).i, o) : sample.call(n, id, t, o)); n.heard = id => (fake.has(id) ? place(fake.get(id).i, {}) : heard.call(n, id)); P.now = performance.now(); g.actions.start(); const t = performance.now(); while (!g.state.ride && performance.now() - t < 5000) { await new Promise(ok => setTimeout(ok, 30)); g.step(P.now = performance.now(), DT); }
      if (!g.state.ride) throw new Error('the race did not start'); P.until(clock(16));
    }],
  };
  D.size();
}, { hide });

/* ---------- measuring ---------- */
const cdp = await context.newCDPSession(page), send = (m, p) => cdp.send(m, p); await send('HeapProfiler.enable'); await send('Profiler.enable'); await send('Profiler.setSamplingInterval', { interval: 100 });
async function trace(cats, f) { const all = [], on = e => all.push(...e.value); cdp.on('Tracing.dataCollected', on); await send('Tracing.start', { transferMode: 'ReportEvents', traceConfig: { includedCategories: cats, recordMode: 'recordContinuously' } }); await f(); const over = new Promise(ok => cdp.once('Tracing.tracingComplete', ok)); await send('Tracing.end'); await over; cdp.off('Tracing.dataCollected', on); return all; }
const mean = a => a.reduce((x, y) => x + y, 0) / (a.length || 1), rank = (a, f) => [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * f))] ?? 0, sum = o => Object.values(o).reduce((a, b) => a + b, 0);
const PAGE = { UpdateLayoutTree: 'style', Layout: 'layout', PrePaint: 'prepaint', Paint: 'paint', Layerize: 'layers', Commit: 'commit', MinorGC: 'garbage', MajorGC: 'garbage', 'V8.GCIncrementalMarking': 'garbage' };

/** One row a picture: thread time of every part. What lies inside of something else counts for itself. */
function split(events, ids) {
  const f0 = events.find(e => e.name === 'FireAnimationFrame'), key = slow > 1 ? 'dur' : 'tdur', main = events.filter(e => e.pid === f0.pid && e.tid === f0.tid && e.ph === 'X').sort((a, b) => a.ts - b.ts || b.dur - a.dur), id = e => (e.args.data ?? e.args).id, starts = main.filter(e => e.name === 'FireAnimationFrame' && ids[id(e)] === 'tool').map(e => e.ts), rows = starts.map(() => ({}));
  const stack = []; let i = -1; for (const e of main) {
    while (i + 1 < starts.length && e.ts >= starts[i + 1]) i++; if (i < 0) continue; while (stack.length && stack.at(-1).e.ts + stack.at(-1).e.dur <= e.ts) stack.pop();
    const name = e.name === 'FireAnimationFrame' ? ids[id(e)] ?? 'ui' : PAGE[e.name] ?? (e.name === 'RunTask' ? 'rest' : ''); if (!name) continue; const t = (e[key] ?? 0) / 1000, up = stack.at(-1); rows[i][name] = (rows[i][name] ?? 0) + t; if (up) rows[up.i][up.name] -= t; stack.push({ e, name, i });
  }
  const out = {}; for (const e of events) if (e.name === 'RasterTask' && e.ph === 'X') out.raster = (out.raster ?? 0) + (e.tdur ?? 0) / 1000; return { rows: rows.slice(0, -1), starts, raster: (out.raster ?? 0) / (rows.length || 1), late: starts.slice(1).map((t, k) => (t - starts[k]) / 1000) };
}
/** What of the interface the compositor blends over the picture: layers, pieces, and their area in screens. */
function overlay(events) {
  const shots = events.filter(e => e.name === 'LayerTreeHostImpl:snapshot' && e.args.snapshot?.frame), all = []; for (const e of shots) { const s = e.args.snapshot, size = s.device_viewport_size, screen = size.width * size.height; let area = 0, n = 0; for (const p of s.frame.render_passes) for (const q of p.quad_list) if (q.needs_blending) { const v = q.visible_rect_as_target_space_quad, dx = Math.min(size.width, Math.max(v[0], v[2], v[4])) - Math.max(0, Math.min(v[0], v[2], v[4])), dy = Math.min(size.height, Math.max(v[1], v[3], v[5])) - Math.max(0, Math.min(v[1], v[3], v[5])); area += Math.max(0, dx) * Math.max(0, dy); n++; } all.push({ area: area / screen, n, passes: s.frame.render_passes.length, layers: s.active_tree.layers.filter(l => l.draws_content && l.opacity > 0), size }); } return all;
}
const allocated = async f => { const used = async () => (await send('Runtime.getHeapUsage')).usedSize; const a = await used(), events = await f(), b = await used(); let gone = 0; for (const e of events) if ((e.name === 'MinorGC' || e.name === 'MajorGC') && e.args.usedHeapSizeBefore) gone += Math.max(0, e.args.usedHeapSizeBefore - e.args.usedHeapSizeAfter); return { events, kb: (b - a + gone) / 1024 }; };
const result = {}, n2 = v => v.toFixed(2), pad = (s, n) => String(s).padStart(n);
console.log(`${root}, ${w}x${h} at ${dpr}, ${pictures} pictures each${slow > 1 ? `, processor ${slow} times slower` : ''}${hide ? `, without ${hide}` : ''}; loaded at ${at()}\n`);
console.log(`${'ms in a picture'.padEnd(17)}${['all', '95 %', 'longest', 'step', 'sound', 'stage', 'ui', 'page', 'garbage', 'rest', 'render', 'raster', 'KB made', 'writes', 'over', 'layers'].map(x => pad(x, 9)).join('')}`);
for (const name of scenes) {
  if (!await page.evaluate(n => !!P.scenes[n], name)) { console.log(`unknown scene ${name}`); continue; }
  await page.evaluate(async n => { P.back?.(); P.back = null; await P.scenes[n][0](); }, name); const run = n => page.evaluate(([s, n]) => P.run(n, P.scenes[s][1]), [name, n]);
  if (!/crash|finish|start|pause/.test(name)) await run(20); if (slow > 1) await send('Emulation.setCPUThrottlingRate', { rate: slow });
  if (profile) await send('Profiler.start'); if (garbage) await send('HeapProfiler.startSampling', { samplingInterval: 4096, includeObjectsCollectedByMajorGC: true, includeObjectsCollectedByMinorGC: true });
  const { events, kb } = await allocated(() => trace(['devtools.timeline', 'disabled-by-default-devtools.timeline', 'disabled-by-default-v8.gc'], () => run(pictures))), { writes, ids } = await page.evaluate(() => ({ writes: P.writes / P.count, ids: P.part }));
  const nodes = profile ? (await send('Profiler.stop')).profile : null, left = garbage ? (await send('HeapProfiler.stopSampling')).profile : null; if (slow > 1) await send('Emulation.setCPUThrottlingRate', { rate: 1 }); if (keep) writeFileSync(`${keep}-${name}.json`, JSON.stringify({ events, ids }));
  const { rows, starts, raster, late } = split(events, ids), layers = overlay(await trace(['disabled-by-default-viz.quads', 'disabled-by-default-cc.debug'], () => run(3))), of = k => rows.map(r => r[k] ?? 0), some = k => mean(of(k)), looks = ['style', 'layout', 'prepaint', 'paint', 'layers', 'commit'], total = rows.map(r => sum(r) - (r.tool ?? 0) - (r.render ?? 0));
  const L = layers.at(-1), o = result[name] = { all: mean(total), p95: rank(total, 0.95), most: Math.max(...total), step: some('step'), sound: some('sound'), stage: some('stage'), ui: some('ui'), page: looks.reduce((a, k) => a + some(k), 0), garbage: some('garbage'), rest: some('rest'), render: some('render'), raster, kb: kb / pictures, writes, over: mean(layers.map(l => l.area)), layers: L?.layers.length ?? 0, looks: Object.fromEntries(looks.map(k => [k, some(k)])), late: late.filter(t => t > 17.5).length / late.length };
  console.log(`${name.padEnd(17)}${[o.all, o.p95, o.most, o.step, o.sound, o.stage, o.ui, o.page, o.garbage, o.rest, o.render, o.raster].map(v => pad(n2(v), 9)).join('')}${pad(o.kb.toFixed(1), 9)}${pad(o.writes.toFixed(1), 9)}${pad(n2(o.over), 9)}${pad(o.layers, 9)}${slow > 1 ? `   late: ${Math.round(o.late * 100)} %` : ''}`);
  if (args.length < 3 || json) console.log(`${''.padEnd(17)}  page: ${looks.map(k => `${k} ${n2(o.looks[k])}`).join(', ')}`);
  const longest = total.map((t, i) => [t, i]).sort((x, y) => y[0] - x[0]).slice(0, 3); console.log(`${''.padEnd(17)}  longest: ${longest.map(([t, i]) => `picture ${i} with ${n2(t)} (${Object.entries(rows[i]).filter(([k, v]) => !/tool|render/.test(k) && v > 0.1).sort((x, y) => y[1] - x[1]).slice(0, 4).map(([k, v]) => `${k} ${n2(v)}`).join(', ')})`).join('; ')}`);
  if (process.env.LAYERS && L) for (const l of L.layers) console.log(`     ${l.layer_name} ${l.bounds.width}x${l.bounds.height}`);
  if (nodes) {                                                  // own time of every function, and of every file
    const by = new Map(nodes.nodes.map(n => [n.id, n])), up = new Map(), called = n => { const c = n.callFrame, h = home(c); return `${`${h.file}${h.line ? `:${h.line}` : ''}`.padEnd(26)} ${c.functionName || '(nameless)'}`; }; for (const n of nodes.nodes) for (const c of n.children ?? []) up.set(c, n.id);
    const own = new Map(), list = new Map(), whole = new Map(), files = new Map(), add = (m, k, t) => m.set(k, (m.get(k) ?? 0) + t), names = new Map(nodes.nodes.map(n => [n.id, called(n)])); nodes.samples.forEach((s, i) => add(own, s, nodes.timeDeltas[i]));
    for (const [id, t] of own) { if (/^\((idle|program|root)/.test(by.get(id).callFrame.functionName)) continue; const seen = new Set(); add(list, names.get(id), t); add(files, home(by.get(id).callFrame).file, t); for (let k = id; k !== undefined; k = up.get(k)) if (!seen.has(names.get(k))) { seen.add(names.get(k)); add(whole, names.get(k), t); } }
    const top = m => [...m].sort((a, b) => b[1] - a[1]), us = t => pad((t / pictures).toFixed(1), 9); console.log(`  µs in a picture by file: ${top(files).slice(0, 24).map(([f, t]) => `${f} ${(t / pictures).toFixed(0)}`).join(', ')}\n  ${'own, and with everything it calls'.padEnd(60)}`); for (const [f, t] of top(list).slice(0, profile)) console.log(`    ${f.padEnd(56)}${us(t)}${us(whole.get(f))}`);
    // the same for the three longest pictures, each alone, everything it calls included; both records use one clock
    for (const [t1, i1] of longest) {
      const inside = new Map(); let now = nodes.startTime; nodes.samples.forEach((s, i) => { now += nodes.timeDeltas[i]; if (now < starts[i1] || now >= starts[i1 + 1] || /^\((idle|program|root)/.test(by.get(s).callFrame.functionName)) return; const seen = new Set(); for (let k = s; k !== undefined; k = up.get(k)) if (!seen.has(names.get(k))) { seen.add(names.get(k)); add(inside, names.get(k), nodes.timeDeltas[i]); } });
      console.log(`  ms as they pass in picture ${i1}, which took ${n2(t1)} without the engine`); for (const [f, t] of top(inside).filter(([f]) => !/^(the tool|engine\/(engine|gl|lite|scene))/.test(f)).slice(0, Math.min(24, profile))) console.log(`    ${f.padEnd(56)}${pad(n2(t / 1000), 9)}`);
    }
  }
  if (left) { const list = new Map(), files = new Map(); (function walk(n) { const c = n.callFrame, h = home(c), f = `${`${h.file}${h.line ? `:${h.line}` : ''}`.padEnd(26)} ${c.functionName || '(nameless)'}`; list.set(f, (list.get(f) ?? 0) + n.selfSize); files.set(h.file, (files.get(h.file) ?? 0) + n.selfSize); for (const k of n.children) walk(k); })(left.head);
    const top = m => [...m].sort((a, b) => b[1] - a[1]); console.log(`  KB made in a picture by file: ${top(files).slice(0, 24).map(([f, b]) => `${f} ${(b / 1024 / pictures).toFixed(1)}`).join(', ')}`); for (const [f, b] of top(list).slice(0, garbage)) console.log(`    ${f.padEnd(56)}${pad((b / pictures).toFixed(0), 9)}`); }
}
if (json) writeFileSync(json, JSON.stringify(result)); console.log(`\n${at()}`); await wait(50); await end(0);
