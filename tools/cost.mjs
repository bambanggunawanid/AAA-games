/** What one picture of the ride costs a phone, counted at places along the road, in a browser without a graphics card. Numbers, no pictures:
 *    node tools/cost.mjs [--at 200,600,1000] [--every 300] [--w 915] [--h 412] [--step 1] [--night 1] [--bots 3] [--only calls,area,reads,time,hidden,cpu] [--kinds road,terrain] [--sight 1] [--json out.json] [--port 5850] [--limit 280]
 *  calls   what is asked of the driver, draws, corners and triangles, bytes sent; `pieces`: how many draws there were if no call could take several of them (--multi 0: a browser that has no such call)
 *  area    how much of the screen each kind of surface works on, and how much of that is still seen in the end (1.00 = the whole screen once)
 *  reads   how many looks into textures a pixel of each kind takes, as they happen: what lies behind an `if` counts only where it is done (with area). A slanted look counts once
 *  time    how long the software rasteriser needs for each kind alone: a rough scale for how heavy its shader is, no time of a phone
 *  hidden  what was drawn although a hill stands before it: things, land, by rays over the heights
 *  cpu     JavaScript for one picture, by part; nothing is drawn meanwhile
 *  With --sight 1 the camera is not shown what a hill hides, found by the same rays: a picture as cheap as a perfect table in sight.ts would make it. Shadows stay.
 *  It always draws with WebGL, as phones do (--gl plain: without the extensions that few of them have). `--step` 0..3 as in quality.ts. */
import { createReadStream, existsSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { createServer } from 'vite';

process.on('unhandledRejection', e => { console.error(String(e).slice(0, 400)); process.exit(1); });
const { chromium } = createRequire(import.meta.url)('playwright'), args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i < 0 ? d : args.splice(i, 2)[1]; };
const root = resolve(import.meta.dirname, '..'), every = +opt('every', 0), places = every ? Array.from({ length: Math.floor(4000 / every) }, (_, i) => 80 + i * every) : opt('at', '300,900,1500,2100,2600,3100,3700').split(',').map(Number), w = +opt('w', 915), h = +opt('h', 412), step = +opt('step', 1), night = opt('night', '') === '1', bots = +opt('bots', 3);
const only = new Set(opt('only', 'calls,area,time,hidden,cpu').split(',')), json = opt('json', ''), kinds_ = opt('kinds', '').split(',').filter(Boolean), sight = opt('sight', '') === '1', port = +opt('port', 5850), limit = +opt('limit', 280), gl = opt('gl', '1'), multi = opt('multi', '1') !== '0', t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`;

/** The engine tells this tool what it draws. Only here: the game itself knows nothing of it. */
const TAPS = [
  [/src\/engine\/gl\/device\.ts$/, [['ready(false, from, 0)) {', 'ready(false, from, 0) && (globalThis as any).COST.draw(gl, pipe!.label, n, many)) {'], ['ready(true, from, base)) {', 'ready(true, from, base) && (globalThis as any).COST.draw(gl, pipe!.label, n, many)) {'],
    ['if (!n || !ready(true, 0, 0)) return;', 'if (!n || !ready(true, 0, 0) || !(globalThis as any).COST.pieces(gl, pipe!.label, corners, times, n, !!multi)) return;'],
    ['canvas.height : Math.max(1, t.height >> v.mip);', 'canvas.height : Math.max(1, t.height >> v.mip); (globalThis as any).COST.pass(d.label ?? \'\', w, h);'], ['gl.COLOR_BUFFER_BIT, gl.NEAREST); gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, COLOUR_ONLY);', 'gl.COLOR_BUFFER_BIT, gl.NEAREST); (globalThis as any).COST.resolved(gl, to, w, h); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, from); gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, COLOUR_ONLY);']]],
  [/src\/engine\/gl\/cull\.ts$/, [['for (let l = 0; l < len.length; l++) { const m = count[l] = len[l];', '(globalThis as any).COST.things = { P, at, kinds, len, lists }; (globalThis as any).COST.sieve?.(); for (let l = 0; l < len.length; l++) { const m = count[l] = len[l];']]],
  [/src\/engine\/terrain\.ts$/, [['if (count) write(g, nb, 0, sorted, count * 16);', '(globalThis as any).COST.nodes = { sorted, count }; if (count) write(g, nb, 0, sorted, count * 16);']]],
];
const plugins = [{ name: 'taps', enforce: 'pre',
  transform(code, id) { for (const [re, list] of TAPS) if (re.test(id.split('?')[0])) { for (const [a, b] of list) { if (!code.includes(a)) throw new Error(`cost.mjs: ${id} has changed, "${a.slice(0, 60)}" is not there`); code = code.replaceAll(a, b); } return code; } },
  configureServer(s) { s.middlewares.use((req, res, next) => { const p = decodeURIComponent((req.url ?? '').split('?')[0]).replace(/^\/assets\//, ''); if (!req.url.startsWith('/assets/') || p.includes('..')) return next(); const f = join(root, 'public/assets', p); if (!existsSync(f) || !statSync(f).isFile()) { res.statusCode = 404; return res.end(); } res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res); }); } }];
const server = await createServer({ root, server: { port, strictPort: false, hmr: false, watch: null }, logLevel: 'silent', plugins }); await server.listen(); const base = server.resolvedUrls.local[0];
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--js-flags=--max-old-space-size=4096'] }), killer = setTimeout(async () => { console.error(`gave up after ${limit} s`); await browser.close().catch(() => {}); process.exit(3); }, limit * 1000);
const page = await browser.newPage({ viewport: { width: w, height: h } }); page.on('pageerror', e => console.log('[page]', String(e.stack ?? e).slice(0, 600)));
await page.addInitScript(({ step, night, multi, reads }) => {
  localStorage.setItem('duskline.1', JSON.stringify({ settings: { quality: 'low' }, step, unlocks: { rockets: true, aliens: true } }));
  const kind = l => /^objects (inst|dyn|skin)(s|g)(c?)/.test(l) ? l.replace(/^objects (inst|dyn|skin)(s|g)(c?).*$/, (_, k, s, c) => `${s === 's' ? 'shadow ' : ''}${k === 'inst' ? 'things' : k === 'dyn' ? 'moving' : 'people'}${c ? ' leaves' : ''}`) : l;
  const C = window.COST = { mode: '', pick: '', where: '', rows: {}, passes: {}, calls: {}, bytes: 0, sum: 0, size: 0, things: null, nodes: null, kind, now: { blend: false, f: null },
    pass(l, w, h) { C.where = l; if (C.mode === 'count') { const p = C.passes[l] ??= { n: 0, w, h }; p.n++; } },
    draw(gl, label, n, many) {
      const k = kind(label); if (C.mode === 'count') { const r = C.rows[k] ??= { draws: 0, pieces: 0, many: 0, corners: 0 }; r.draws++; r.pieces++; r.many += many; r.corners += n * many; return true; }
      if (C.mode === 'none') return false; if (C.mode === 'only') return C.where !== 'picture' || k === C.pick;
      if (C.mode === 'worked' || C.mode === 'seen' || C.mode === 'reads') {
        if (C.where !== 'picture') return true; const own = k === C.pick; if (C.mode === 'seen' && C.now.blend) return false;
        const p = gl.getParameter(gl.CURRENT_PROGRAM), at = C.where_.get(p) ?? (C.where_.set(p, gl.getUniformLocation(p, 'cost_k')), C.where_.get(p)); if (at) C.raw.uniform1f.call(gl, at, own ? (C.mode === 'seen' ? 1 : C.mode === 'reads' ? 1000 : 4 / 255) : -1);
        if (C.mode !== 'seen') { C.raw.enable.call(gl, gl.BLEND); C.raw.blendFuncSeparate.call(gl, gl.ONE, gl.ONE, gl.ONE, gl.ONE); }
      } return true;
    },
    pieces(gl, label, corners, times, n, one) {
      if (C.mode !== 'count') return C.draw(gl, label, 0, 0); const r = C.rows[kind(label)] ??= { draws: 0, pieces: 0, many: 0, corners: 0 }; r.draws += one ? 1 : n; r.pieces += n; for (let i = 0; i < n; i++) { r.many += times[i]; r.corners += corners[i] * times[i]; } return true;
    },
    resolved(gl, to, w, h) { if (C.mode !== 'worked' && C.mode !== 'seen' && C.mode !== 'reads') return; const px = new Uint8Array(w * h * 4); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, to); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px); let s = 0; for (let i = 0; i < px.length; i += 4) s += px[i]; C.sum = s / (C.mode === 'seen' ? 255 : C.mode === 'reads' ? 1 : 4); C.size = w * h; },
    where_: new Map(), raw: {},
    /** Every look into a texture adds one before it is taken. */
    tally(code) { let o = '', at = 0; for (const m of code.matchAll(/\b(?:texture|textureGrad|textureLod|texelFetch)\(/g)) { if (m.index < at) continue; let j = m.index + m[0].length; for (let open = 1; open; j++) open += code[j] === '(' ? 1 : code[j] === ')' ? -1 : 0; o += `${code.slice(at, m.index)}(cost_r += 1.0, ${code.slice(m.index, j)})`; at = j; } return (o + code.slice(at)).replace('precision highp int;\n', 'precision highp int;\nfloat cost_r = 0.0;\n'); },
  };
  const G = WebGL2RenderingContext.prototype; for (const n of Object.getOwnPropertyNames(G)) { const d = Object.getOwnPropertyDescriptor(G, n); if (typeof d.value !== 'function' || n === 'constructor') continue; const f = C.raw[n] = d.value; G[n] = function (...a) {
    if (C.mode === 'count') { C.calls[n] = (C.calls[n] ?? 0) + 1; if (/^(bufferSubData|texSubImage2D|texSubImage3D|bufferData)$/.test(n)) { const v = a.find(x => ArrayBuffer.isView(x)), wide = { [this.RGBA32F]: 16, [this.RGBA]: 4, [this.RED]: 1 }; C.bytes += n === 'texSubImage2D' && a.length > 7 ? a[4] * a[5] * (a[7] === this.FLOAT ? 16 : wide[a[6]] ?? 4) : n === 'bufferSubData' && a[4] ? a[4] * (v?.BYTES_PER_ELEMENT ?? 1) : v?.byteLength ?? 0; } }
    if (n === 'enable' && a[0] === this.BLEND) C.now.blend = true; if (n === 'disable' && a[0] === this.BLEND) C.now.blend = false; if (n === 'blendFuncSeparate') C.now.f = a;
    if (n === 'shaderSource' && /\bout vec4 (\w+);/.test(a[1]) && a[1].includes('void main()')) { const o = /\bout vec4 (\w+);/.exec(a[1])[1]; const counted = reads && a[1].includes('precision highp int;\n'); a[1] = `${(counted ? C.tally(a[1]) : a[1]).replace('void main()', 'uniform float cost_k;\nvoid inner_()')}\nvoid main() { inner_(); if (cost_k > 100.0) ${o}.rgb = vec3(${counted ? 'cost_r' : '0.0'} / 255.0); else if (cost_k != 0.0) ${o}.rgb = vec3(max(cost_k, 0.0)); }\n`; }
    return f.apply(this, a); }; }
  const extension = G.getExtension; G.getExtension = function (n) { if (n !== 'WEBGL_multi_draw') return extension.call(this, n); const x = multi ? extension.call(this, n) : null; if (x && !x.counted) { x.counted = true; const f = x.multiDrawElementsInstancedWEBGL; x.multiDrawElementsInstancedWEBGL = (...a) => { if (C.mode === 'count') C.calls.multiDraw = (C.calls.multiDraw ?? 0) + 1; f.apply(x, a); }; } return x; };
  C.clean = gl => { for (const at of C.where_.entries()) { const [p, l] = at; if (l) { const was = gl.getParameter(gl.CURRENT_PROGRAM); C.raw.useProgram.call(gl, p); C.raw.uniform1f.call(gl, l, 0); C.raw.useProgram.call(gl, was); } } C.raw[C.now.blend ? 'enable' : 'disable'].call(gl, gl.BLEND); if (C.now.f) C.raw.blendFuncSeparate.apply(gl, C.now.f); C.mode = ''; };
}, { step, night, multi, reads: only.has('reads') });
await page.goto(`${base}?test&gl=${gl}&shadow=1024`); await page.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: limit * 1000 }); const failed = await page.evaluate(() => window.dusklineFailed); if (failed) { console.log(failed); process.exit(1); }
await page.evaluate(() => window.duskline.engine.enrich()); console.error(`loaded at ${at()}`);
const out = await page.evaluate(async ({ places, only, night, bots, step, kinds_, sight }) => {
  const D = window.duskline, C = window.COST, gl = D.engine.g.gl.gl, sleep = () => new Promise(ok => setTimeout(ok)), done = [], DT = 1 / 60; let now = performance.now(); D.engine.setQuality({ ...D.engine.quality, name: 'fixed' });
  const render = D.engine.render; D.engine.render = f => { window.COST_EYE = [f.camera.x, f.camera.y, f.camera.z]; render(f); }; D.size(); D.game.actions.ride(0, night ? 1 : 0); const go = (sec, paint = false) => { for (let i = 0; i < Math.round(sec / DT); i++) { now += DT * 1000; D.game.step(now, DT); if (paint) D.game.paint(); } }; go(6); D.ui.render(D.model); D.size(); void bots;
  const land = D.engine.shared.land, height = (x, z) => land.height(x, z), clear = (e, x, y, z) => { const dx = x - e[0], dy = y - e[1], dz = z - e[2], l = Math.hypot(dx, dz); for (let t = 3; t < l - 6; t += Math.max(2, t * 0.02)) { const k = t / l; if (height(e[0] + dx * k, e[2] + dz * k) > e[1] + dy * k + 0.15) return false; } return true; };
  const paint = mode => { C.mode = mode; D.game.paint(); const px = new Uint8Array(4); C.raw.readPixels.call(gl, 0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };
  // a sphere is seen if one of six places on it is, a square of land if one of 81 is
  const ball = (e, [x, y, z, R]) => clear(e, x, y + R * 0.8, z) || clear(e, x, y, z) || clear(e, x + R * 0.6, y + R * 0.3, z) || clear(e, x - R * 0.6, y + R * 0.3, z) || clear(e, x, y + R * 0.3, z + R * 0.6) || clear(e, x, y + R * 0.3, z - R * 0.6), square = (e, x, z, size) => { for (let a = 0; a <= 8; a++) for (let b = 0; b <= 8; b++) { const u = x + size * a / 8, v = z + size * b / 8; if (clear(e, u, height(u, v) + 0.5, v)) return true; } return false; };
  if (sight) {
    let from = [1e9, 0, 0], known = new Map(); const at = () => { const e = window.COST_EYE; if (Math.hypot(e[0] - from[0], e[1] - from[1], e[2] - from[2]) > 4) { from = e; known = new Map(); } return from; }, ask = (k, f) => { let v = known.get(k); if (v === undefined) known.set(k, v = f()); return v; };
    C.sieve = () => { const { P, at: where, len, lists } = C.things, e = at(); for (let l = 0; l < len.length; l++) { if (l % 12 > 3) continue; const a = lists[l]; let m = 0; for (let i = 0; i < len[l]; i++) { const id = a[i], o = where[id & 0xfffff]; if (ask(o, () => ball(e, P.subarray(o * 4, o * 4 + 4)))) a[m++] = id; } len[l] = m; } };
    const Q = D.engine.shared.terrain.squares; if (Q) { const was = Q.seen; Q.seen = (x, z, size) => (!was || was(x, z, size)) && ask(`${x} ${z} ${size}`, () => square(at(), x, z, size)); }
  }
  for (const s of places) {
    const ride = D.game.state.ride, r = { s }; ride.put(s, 0.6, 15); go(0.7); D.engine.rings?.rush(); for (let i = 0; i < 3; i++) { go(DT); paint(''); await D.engine.shared.shade?.fill(); } r.size = D.engine.stats().split(' at ')[0];
    // two pictures, because the second shadow box is drawn in every other one
    if (only.includes('calls') || only.includes('area') || only.includes('time')) { C.rows = {}; C.passes = {}; C.calls = {}; C.bytes = 0; for (let i = 0; i < 2; i++) { go(DT); paint('count'); } C.mode = ''; const half = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, typeof v === 'number' ? v / 2 : Object.fromEntries(Object.entries(v).map(([a, b]) => [a, a === 'w' || a === 'h' ? b : b / 2]))])); r.rows = half(C.rows); r.passes = half(C.passes); r.calls = half(C.calls); r.bytes = C.bytes / 2; }
    const kinds = Object.keys(r.rows ?? {}).filter(k => !/shadow|glow|to the screen|^ring /.test(k) && (!kinds_.length || kinds_.includes(k)));
    if (only.includes('area')) { r.area = {}; for (const k of kinds) { C.pick = k; paint('worked'); const worked = C.sum / C.size; C.clean(gl); let seen = null; if (!/^(marks|glass|vs_|glows|puff|cone|shade)/.test(k)) { C.pick = k; paint('seen'); seen = C.sum / C.size; C.clean(gl); } r.area[k] = [worked, seen]; if (only.includes('reads') && worked) { C.pick = k; paint('reads'); (r.reads ??= {})[k] = C.sum / C.size / worked; C.clean(gl); } } paint(''); }
    if (only.includes('time')) { r.time = {}; const run = () => { let best = 1e9; for (let i = 0; i < 3; i++) { const t = performance.now(); paint(C.mode); best = Math.min(best, performance.now() - t); } return best; }; C.mode = 'only'; C.pick = '-'; const empty = run(); for (const k of kinds) { C.mode = 'only'; C.pick = k; r.time[k] = Math.max(0, run() - empty); } C.mode = ''; r.time['all of it'] = run(); r.time['passes, shadows, glow'] = empty; }
    if (only.includes('hidden')) {
      const p = D.engine.shared, T = C.things, e = window.COST_EYE; const list = {}; let n = 0, gone = 0;
      for (let k = 0; k < T.kinds.length; k++) for (let l = 0; l < 4; l++) { const at_ = k * 12 + l, m = T.len[at_]; for (let i = 0; i < m; i++) { const o = T.at[T.lists[at_][i] & 0xfffff] * 4, see = ball(e, T.P.subarray(o, o + 4)); n++; if (!see) gone++; const q = list[`${k} ${l}`] ??= [0, 0]; q[0]++; if (!see) q[1]++; } }
      // triangles of what no hill hides: that is what the table of sight.ts leaves over
      const names = p.scene.instances.names, each = new Map((await p.scene.tally()).filter(o => o.view === 0).map(o => [`${o.model} ${o.lod}`, o.tris / o.n])); let left = 0; for (const [k, [a, b]] of Object.entries(list)) { const [kind, l] = k.split(' '); left += (a - b) * (each.get(`${names[kind]} ${l}`) ?? 0); }
      const tally = (await p.scene.tally()).filter(o => o.view === 0 && o.model !== 'moving'); let tris = 0; for (const o of tally) tris += o.tris; r.things = { n, hidden: gone, tris, left };
      const N = C.nodes; let patches = 0, dark = 0; for (let i = 0; i < N.count; i++) { const see = square(e, ...N.sorted.subarray(i * 4, i * 4 + 3)); patches++; if (!see) dark++; } r.land = { patches, hidden: dark, left: (patches - dark) / patches * (r.rows?.terrain?.corners ?? 0) / 3 };
    }
    if (only.includes('cpu')) { const steps = [], paints = []; for (let i = 0; i < 90; i++) { now += DT * 1000; const a = performance.now(); D.game.step(now, DT); const b = performance.now(); C.mode = 'none'; D.game.paint(); const c = performance.now(); C.mode = ''; steps.push(b - a); paints.push(c - b); if (i % 10 === 9) await sleep(); } const mid = a => a.sort((x, y) => x - y)[a.length >> 1]; r.cpu = { step: mid(steps), paint: mid(paints), worst: Math.max(...steps) + Math.max(...paints) }; }
    // what the ride paints anew of the ground around the lens (rings.ts), all levels together; last, because it goes on for a while
    if (D.engine.rings) { let sum = 0, most = 0; for (let i = 0; i < 24; i++) { go(DT); paint('none'); sum += D.engine.rings.painted; most = Math.max(most, D.engine.rings.painted); } C.mode = ''; D.engine.rings.forget(); r.ground = { mean: sum / 24, most, speed: D.game.state.ride.rider.speed }; }
    done.push(r); await sleep();
  } return { step: D.engine.step, quality: D.engine.quality, places: done };
}, { places, only: [...only], night, bots, step, kinds_, sight });
clearTimeout(killer); await browser.close(); await server.close(); if (json) writeFileSync(json, JSON.stringify(out));

/* ---------- tables ---------- */
const P = out.places, mean = f => P.reduce((a, p) => a + f(p), 0) / P.length, most = f => Math.max(...P.map(f)), n0 = v => Math.round(v).toLocaleString('en-US'), pad = (s, n) => String(s).padStart(n), all = key => [...new Set(P.flatMap(p => Object.keys(p[key] ?? {})))];
console.log(`${P.length} places, ${P[0].size}, step ${out.step}, lod ${out.quality.lod}, grass ${out.quality.grass}; middle over all places, and the most in brackets`);
if (P[0].rows) {
  const total = p => Object.values(p.rows).reduce((a, r) => ({ draws: a.draws + r.draws, pieces: a.pieces + r.pieces, corners: a.corners + r.corners }), { draws: 0, pieces: 0, corners: 0 }), calls = p => Object.values(p.calls).reduce((a, b) => a + b, 0);
  console.log(`\ndriver: ${n0(mean(calls))} (${n0(most(calls))}) calls, ${n0(mean(p => total(p).draws))} (${n0(most(p => total(p).draws))}) draws of ${n0(mean(p => total(p).pieces))} (${n0(most(p => total(p).pieces))}) pieces, ${n0(mean(p => total(p).corners / 3))} (${n0(most(p => total(p).corners / 3))}) triangles, ${n0(mean(p => p.bytes / 1024))} KB sent`);
  console.log(`  ${all('calls').map(k => [k, mean(p => p.calls[k] ?? 0)]).sort((a, b) => b[1] - a[1]).slice(0, 14).map(([k, v]) => `${k} ${v.toFixed(v < 10 ? 1 : 0)}`).join(', ')}`);
  console.log(`\n${'drawn'.padEnd(24)}${pad('draws', 8)}${pad('pieces', 8)}${pad('many', 9)}${pad('triangles', 11)}${only.has('area') ? pad('worked', 9) + pad('seen', 7) + pad('wasted', 8) : ''}${only.has('reads') ? pad('reads', 7) : ''}${only.has('time') ? pad('software ms', 13) : ''}`);
  for (const k of all('rows').sort((a, b) => mean(p => p.rows[b]?.corners ?? 0) - mean(p => p.rows[a]?.corners ?? 0))) { const A = mean(p => p.area?.[k]?.[0] ?? 0), S = mean(p => p.area?.[k]?.[1] ?? 0), T = mean(p => p.time?.[k] ?? 0); console.log(`${k.padEnd(24)}${pad(mean(p => p.rows[k]?.draws ?? 0).toFixed(1), 8)}${pad(mean(p => p.rows[k]?.pieces ?? 0).toFixed(1), 8)}${pad(n0(mean(p => p.rows[k]?.many ?? 0)), 9)}${pad(n0(mean(p => (p.rows[k]?.corners ?? 0) / 3)), 11)}${only.has('area') ? (A ? pad(A.toFixed(2), 9) + pad(S ? S.toFixed(2) : '-', 7) + pad(S ? `${Math.round((1 - Math.min(1, S / A)) * 100)} %` : '-', 8)  : pad('', 24)) : ''}${only.has('reads') ? pad(P.some(p => p.reads?.[k]) ? (P.reduce((a, p) => a + (p.reads?.[k] ?? 0), 0) / P.filter(p => p.reads?.[k]).length).toFixed(1) : '', 7) : ''}${only.has('time') && T ? pad(T.toFixed(0), 13) : ''}`); }
  if (only.has('time')) console.log(`${'passes, shadows, glow'.padEnd(60)}${pad('', only.has('area') ? 24 : 0)}${pad(mean(p => p.time['passes, shadows, glow']).toFixed(0), 13)}\n${'all of it'.padEnd(60)}${pad('', only.has('area') ? 24 : 0)}${pad(mean(p => p.time['all of it']).toFixed(0), 13)}`);
}
if (P[0].ground) console.log(`\nground painted for a picture at ${mean(p => p.ground.speed).toFixed(0)} m/s: ${n0(mean(p => p.ground.mean))} texels (most ${n0(most(p => p.ground.most))})`);
if (P[0].things) console.log(`\nbehind hills: ${n0(mean(p => p.things.hidden))} of ${n0(mean(p => p.things.n))} things (most ${Math.round(most(p => p.things.hidden / p.things.n) * 100)} %), ${mean(p => p.land.hidden).toFixed(0)} of ${mean(p => p.land.patches).toFixed(0)} pieces of land (most ${Math.round(most(p => p.land.hidden / p.land.patches) * 100)} %)`);
if (P[0].things && P[0].rows) { const all = p => Object.values(p.rows).reduce((a, r) => a + r.corners / 3, 0), left = p => all(p) - p.things.tris + p.things.left - (p.rows.terrain?.corners ?? 0) / 3 + p.land.left; console.log(`without them ${n0(mean(p => p.things.left))} of ${n0(mean(p => p.things.tris))} triangles of things and ${n0(mean(p => p.land.left))} of ${n0(mean(p => (p.rows.terrain?.corners ?? 0) / 3))} of land remain, in all ${n0(mean(left))} (${n0(most(left))})`); }
if (P[0].cpu) console.log(`\nJavaScript for one picture on this computer: ${mean(p => p.cpu.step).toFixed(2)} ms ride, ${mean(p => p.cpu.paint).toFixed(2)} ms picture, longest ${most(p => p.cpu.worst).toFixed(1)} ms`);
console.log(`\n${at()}`); process.exit(0);
