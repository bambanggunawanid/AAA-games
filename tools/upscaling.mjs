/**
 * How close the temporal filter comes to the truth, in numbers.
 *   node tools/upscaling.mjs record <folder> [--w 480 --h 270 --q high --port 5800] [--scenes ride,rail] [--lanes 1,0.67,0.5]
 *     rides through a few places and keeps what the filter is given each frame (light, motion, depth, the frame's numbers), once for every render scale ("lane"; "0.5b0" = without finer textures).
 *     The last frames are also drawn natively many times with other jitter: their average is the truth.
 *   node tools/upscaling.mjs toy <folder>   the same from a small made-up scene (upscaling-toy.ts), in a minute instead of an hour
 *   node tools/upscaling.mjs judge <folder> [--set '{"name":{"KEEN":2}}'] [--old <folder with src/engine of another version>] [--png 1: last pictures into the folder] [--only <pattern>]
 *     runs the filter over the recordings, as it is and with other constants, in seconds. PSNR (dB, more is better) over all and over the fine parts, flicker (how much more than the truth
 *     the picture changes from frame to frame, less is better), and how crisp it is next to the truth (1 = alike).
 */
import { createServer } from 'vite';
import { createRequire } from 'node:module';
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i >= 0 ? args.splice(i, 2)[1] : d; };
const w = +opt('w', 480), h = +opt('h', 270), q = opt('q', 'high'), port = +opt('port', 5800), scenes = opt('scenes', 'ride,pass,rail,night').split(','), lanes = opt('lanes', '1,0.67,0.5,0.5b0').split(','), set = JSON.parse(opt('set', '{}')), old = opt('old', ''), png = opt('png', '') !== '', only = opt('only', ''), many = +opt('many', 16);
const [mode, folder] = [args[0], resolve(args[1] ?? 'upscaling')], root = resolve(import.meta.dirname, '..'); mkdirSync(folder, { recursive: true });
const SCENES = {
  ride: { s: 300, speed: 14, back: 3.4, up: 1.5, riders: [{ d: 1.2, v: 14 }, { d: -0.6, v: 17, at: 5 }], cars: [{ kind: 'wagon', at: 34, d: -2, v: -12 }] },
  rail: { s: 3080, speed: 18, back: 3.4, up: 1.3, riders: [{ d: 1.4, v: 18 }], cars: [] },
  pass: { s: 655, speed: 0, back: 7, up: 1.3, side: 2, riders: [{ d: 0.4, v: 11, at: -4 }], cars: [{ kind: 'pickup', at: 20, d: -2, v: -13 }], smoke: true },
  night: { s: 640, speed: 14, back: 3.4, up: 1.5, night: true, riders: [{ d: 1.2, v: 14, flags: 16384 }], cars: [{ kind: 'wagon', at: 30, d: -2, v: -12 }] },
};
const extra = { name: 'recordings', configureServer(s) { s.middlewares.use((req, res, next) => {
  const u = decodeURIComponent((req.url ?? '').split('?')[0]); if (u === '/blank') { res.setHeader('content-type', 'text/html'); return res.end('<!doctype html><title>bench</title>'); } if (!u.startsWith('/rec/')) return next(); const f = join(folder, u.slice(5).replaceAll('..', ''));
  if (req.method === 'POST') { const parts = []; req.on('data', d => parts.push(d)); req.on('end', () => { writeFileSync(f, Buffer.concat(parts)); res.end('ok'); }); return; }
  if (!existsSync(f)) { res.statusCode = 404; return res.end(); } res.end(readFileSync(f));
}); } };
const server = await createServer({ root, server: { port, strictPort: false, hmr: false, watch: null }, plugins: [extra], logLevel: 'silent' }); await server.listen(); const url = server.resolvedUrls.local[0];
const { chromium } = createRequire(import.meta.url)('playwright'), browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--js-flags=--max-old-space-size=4096'] });
const page = await browser.newPage(), t0 = Date.now(), say = t => console.log(`${((Date.now() - t0) / 1000).toFixed(0)} s  ${t}`); page.setDefaultTimeout(3.6e6);
page.on('console', m => { if (m.type() === 'log' || (m.type() === 'error' && !/404/.test(m.text()))) say(m.text().slice(0, 1500)); }); page.on('pageerror', e => say(String(e.stack ?? e)));
let failed = 0;
try {
  if (mode === 'toy') {
    await page.goto(`${url}blank`); for (const name of opt('scenes2', 'toy-still,toy-ride,toy-fast,toy-turn,toy-pass').split(',')) { await page.evaluate(async ({ name, lanes, w, h, many }) => {
      const toy = window.toy ??= await (await import('/tools/upscaling-toy.ts')).createToy(), N = 40, K = 4, f11 = Float32Array.from({ length: 2048 }, (_, b) => { const e = b >> 6, m = (b & 63) / 64; return e ? 2 ** (e - 15) * (1 + m) : m * 2 ** -14; }), f10 = Float32Array.from({ length: 1024 }, (_, b) => { const e = b >> 5, m = (b & 31) / 32; return e ? 2 ** (e - 15) * (1 + m) : m * 2 ** -14; });
      for (const lane of lanes) {
        const scale = parseFloat(lane), plain = lane.includes('b0') ? 0 : null; toy.size(w, h, scale); for (let i = 0; i < N; i++) { const { numbers } = toy.frame(name, i, 0, plain), data = []; for (const l of ['hdr', 'plain', 'vel', 'depth']) data.push(await toy.read(l)); await fetch(`/rec/${name}.${lane}.${i}`, { method: 'POST', body: new Blob([numbers, ...data]) }); }
        await fetch(`/rec/${name}.${lane}.json`, { method: 'POST', body: JSON.stringify({ W: w, H: h, w: toy.w, h: toy.h, n: N, k: K, hdr: toy.hdr }) });
      }
      toy.size(w, h, 1); for (let i = N - K; i < N; i++) { const sum = new Float32Array(w * h * 3); for (let j = 0; j < many; j++) { toy.frame(name, i, j + 1, -1.5); const u = new Uint32Array((await toy.read('hdr')).buffer); for (let p = 0; p < u.length; p++) { const v = u[p], r = f11[v & 2047], gg = f11[(v >> 11) & 2047], b = f10[v >>> 22], k = 1 / (1 + Math.max(r, gg, b)) / many; sum[p * 3] += r * k; sum[p * 3 + 1] += gg * k; sum[p * 3 + 2] += b * k; } } await fetch(`/rec/${name}.truth.${i}`, { method: 'POST', body: sum }); }
    }, { name, lanes, w, h, many: Math.max(many, 32) }); say(name); }
  } else if (mode === 'record') {
    await page.addInitScript(() => {
      const make = GPUDevice.prototype.createTexture, put = GPUQueue.prototype.writeBuffer; window.kept = {}; window.numbers = null; window.bias = null;
      GPUDevice.prototype.createTexture = function (d) { const mine = ['hdr', 'plain', 'g3', 'depth'].includes(d.label), t = make.call(this, mine ? { ...d, usage: d.usage | 1 } : d); if (mine) window.kept[d.label] = t; return t; };
      // only what the filter reads is drawn, and the shadows of a frame that is repeated for the truth are still there
      const open = GPUCommandEncoder.prototype.beginRenderPass, P = GPURenderPassEncoder.prototype; window.again = false; GPUCommandEncoder.prototype.beginRenderPass = function (d) { const l = d.label ?? '', sh = l.startsWith('shadow'), skip = (sh && window.again) || /^(temporal|tiles|motion|bloom|final)/.test(l); if (skip && sh) d.depthStencilAttachment.depthLoadOp = 'load'; const p = open.call(this, d); p.skip = skip; return p; };
      for (const k of ['draw', 'drawIndexed', 'drawIndirect', 'drawIndexedIndirect', 'executeBundles']) { const f = P[k]; P[k] = function (...a) { if (!this.skip) f.apply(this, a); }; }
      GPUQueue.prototype.writeBuffer = function (b, at, data, from = 0, size) { if (b.label === 'frame') { const f = new Float32Array(data, from, 544); if (window.bias !== null) f[183] = window.bias; window.numbers = f.slice(); } return put.call(this, b, at, data, from, size); };
    });
    await page.goto(`${url}tools/view.html?w=${w}&h=${h}&q=${q}&shadow=1024`); await page.waitForFunction(() => window.dk || window.dkFailed, null, { timeout: 1.8e6 }); const bad = await page.evaluate(() => window.dkFailed); if (bad) throw new Error(bad); say(await page.evaluate(() => window.dk.engine.stats()));
    for (const name of scenes) for (const lane of lanes) {
      await page.evaluate(async ({ name, lane, S, w, h, many, truth }) => { const LIGHTER = { lod: 0.55, grass: 0.6, grassFar: 100, volumeSteps: 6, aoSteps: 3, aoSlices: 1 };
        const { engine, stage, track } = window.dk, g = engine.g, { blankRider } = await import('/src/game/rider.ts'), { LOOKS } = await import('/src/app/looks.ts'), scale = parseFloat(lane), plain = lane.includes('b0'), N = 22, K = 3, dt = 1 / 60;
        let seed = 7; Math.random = () => { seed = Math.imul(seed ^ (seed >>> 15), 2246822519) + 1 | 0; return ((seed ^ (seed >>> 13)) >>> 0) / 4294967296; };
        if (engine.night !== !!S.night) engine.night = !!S.night; engine.setQuality({ ...engine.quality, name: 'fixed', scale, ...LIGHTER }); for (let k = 0; k < 6000 && (engine.quality.scale !== scale || engine.quality.lod !== LIGHTER.lod); k++) await new Promise(ok => setTimeout(ok, 100)); window.bias = plain ? 0 : null; stage.clear();
        const f11 = Float32Array.from({ length: 2048 }, (_, b) => { const e = b >> 6, m = (b & 63) / 64; return e ? 2 ** (e - 15) * (1 + m) : m * 2 ** -14; }), f10 = Float32Array.from({ length: 1024 }, (_, b) => { const e = b >> 5, m = (b & 31) / 32; return e ? 2 ** (e - 15) * (1 + m) : m * 2 ** -14; });
        const read = async l => { const t = window.kept[l], row = Math.ceil(t.width * 4 / 256) * 256, b = g.device.createBuffer({ size: row * t.height, usage: 9 }), e = g.device.createCommandEncoder(); e.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: row }, [t.width, t.height]); g.queue.submit([e.finish()]); await b.mapAsync(1); const s = new Uint8Array(b.getMappedRange()), o = new Uint8Array(t.width * t.height * 4); for (let y = 0; y < t.height; y++) o.set(s.subarray(y * row, y * row + t.width * 4), y * t.width * 4); b.destroy(); return o; };
        const at = (s, d, up = 0) => { const a = track.at(s); return [a.x + a.rx * d + a.nx * up, a.y + a.ry * d + a.ny * up, a.z + a.rz * d + a.nz * up]; };
        for (let i = -20; i < N; i++) {
          const time = 20 + i * dt, s = S.s + Math.max(i, 0) * dt * S.speed, eye = at(s - S.back, 1.6 + (S.side ?? 0), S.up), to = at(s + 6, 1.6 - (S.side ?? 0) * 0.6, 0.9), l = Math.hypot(to[0] - eye[0], to[1] - eye[1], to[2] - eye[2]);
          const riders = S.riders.map((r, k) => { const rs = S.s + (r.at ?? 0) + i * dt * r.v, a = track.at(rs), st = Object.assign(blankRider(), { s: rs, d: r.d, flags: r.flags ?? 0 }), p = at(rs, r.d); st.x = p[0]; st.y = p[1]; st.z = p[2]; st.yaw = Math.atan2(a.tx, a.tz); st.speed = r.v; st.vx = a.tx * r.v; st.vy = a.ty * r.v; st.vz = a.tz * r.v; return { id: `r${k}`, look: { ...LOOKS[k], who: 0, gear: 0 }, state: st, up: [a.nx, a.ny, a.nz], hero: k === 0 }; });
          const cars = S.cars.map((c, k) => { const cs = S.s + c.at + i * dt * c.v, a = track.at(cs), p = at(cs, c.d); return { id: k, kind: c.kind, tint: 0xc7a878, x: p[0], y: p[1], z: p[2], yaw: Math.atan2(-a.tx, -a.tz), pitch: Math.asin(-a.grade), roll: -a.bank, s: cs, d: c.d, speed: 12, steer: 0, wheel: i * 0.6 }; });
          stage.draw({ riders, cars, dt, time, eye: i < 0 ? [0, 0, 0] : eye, ahead: to.map((v, a) => (v - eye[a]) / l), arena: null }); if (S.smoke && i >= 0) { const p = at(S.s - 4 + i * dt * 11, 0.4, 0.1); engine.effects.emit('smoke', p, [1, 0.3, 0], 2, 0.4, 0.8); } if (i < 0) continue; engine.effects.update(dt, (x, z) => engine.shared.land.height(x, z));
          const hero = riders[0].state, f = { time, dt, camera: { x: eye[0], y: eye[1], z: eye[2], tx: to[0], ty: to[1], tz: to[2], roll: 0, fov: 0.95, focus: 6, aperture: 0 }, speed: S.speed / 25, hero: [hero.x, hero.y, hero.z], fade: 1, cut: i === 0, motionBlur: 0, exposure: 1 };
          engine.render(f); const n = window.numbers, data = await Promise.all(['hdr', 'plain', 'g3', 'depth'].map(read)); await fetch(`/rec/${name}.${lane}.${i}`, { method: 'POST', body: new Blob([n, ...data]) }); if (i < 3 || i === N - 1) console.log(`${name} ${lane} frame ${i}`);
          if (truth && i >= N - K) {
            const sum = new Float32Array(w * h * 3); window.bias = -1; window.again = true;
            for (let j = 0; j < many; j++) { engine.render({ ...f, cut: false }); const u = new Uint32Array((await read('hdr')).buffer); for (let p = 0; p < u.length; p++) { const v = u[p], r = f11[v & 2047], gg = f11[(v >> 11) & 2047], b = f10[v >>> 22], k = 1 / (1 + Math.max(r, gg, b)) / many; sum[p * 3] += r * k; sum[p * 3 + 1] += gg * k; sum[p * 3 + 2] += b * k; } }
            window.again = false; window.bias = plain ? 0 : null; await fetch(`/rec/${name}.truth.${i}`, { method: 'POST', body: sum });
          }
        }
        const { width, height } = window.kept.hdr; await fetch(`/rec/${name}.${lane}.json`, { method: 'POST', body: JSON.stringify({ W: w, H: h, w: width, h: height, n: N, k: K, hdr: g.hdr }) });
      }, { name, lane, S: SCENES[name], w, h, many, truth: lane === '1' }); say(`${name} ${lane}`);
    }
  } else {
    const now = await import(join(root, 'src/engine/wgsl/post.ts')), variants = []; if (old) variants.push(['before', (await import(join(resolve(old), 'src/engine/wgsl/post.ts'))).TEMPORAL]); variants.push(['now', now.TEMPORAL]);
    for (const [n, o] of Object.entries(set)) { let c = now.TEMPORAL; for (const [k, v] of Object.entries(o)) { const was = c; c = k.startsWith('/') ? c.replace(k.slice(1), v) : c.replace(new RegExp(`const ${k} = [^;]+;`), `const ${k} = ${Number.isInteger(v) ? v.toFixed(1) : v};`); if (was === c) throw new Error(`no ${k}`); } variants.push([n, c]); }
    const recs = readdirSync(folder).filter(f => /\.json$/.test(f)).map(f => f.slice(0, -5)).filter(f => existsSync(join(folder, `${f.split('.')[0]}.1.json`)) && (!only || new RegExp(only).test(f))).sort(); await page.goto(`${url}blank`);
    const out = await page.evaluate(async ({ recs, variants, png }) => {
      const gpu = await import('/src/engine/gpu.ts'), g = await gpu.createGpu(m => console.error(m)), D = g.device, fl = gpu.layout(g, 'frame', ['uniform', 'samp', 'samp', 'tex'], 3), fb = gpu.buffer(g, 'frame', 2176, 64), samp = D.createSampler({ minFilter: 'linear', magFilter: 'linear' }), blue = gpu.dataTexture(g, 'b', 1, 1, 'rg8unorm', new Uint8Array(4), 2), fg = gpu.bind(g, fl, [fb, samp, samp, blue]);
      const made = variants.map(([n, c]) => ({ n, five: c.includes('var plain'), p: gpu.screenPass(g, n, c, ['rgba16float'], ['tex', 'tex', 'tex', 'depth', ...(c.includes('var plain') ? ['tex'] : [])], [fl]) })); await gpu.shadersReady();
      const half = Float32Array.from({ length: 65536 }, (_, v) => { const s = v >> 15 ? -1 : 1, e = (v >> 10) & 31, m = (v & 1023) / 1024; return s * (e ? 2 ** (e - 15) * (1 + m) : m * 2 ** -14); }), get = async u => (await fetch(`/rec/${u}`)).arrayBuffer(), rows = [], pics = [], truths = new Map(), see = v => Math.max(0, v) ** (1 / 2.2);
      // depth can only be filled by drawing
      const dl = gpu.layout(g, 'd', ['tex-uf'], 2), dm = D.createShaderModule({ code: `${gpu.FULLSCREEN} @group(0) @binding(0) var t: texture_2d<f32>; @fragment fn fs(i: FS) -> @builtin(frag_depth) f32 { return textureLoad(t, vec2i(i.pos.xy), 0).r; }` }), dp = D.createRenderPipeline({ layout: D.createPipelineLayout({ bindGroupLayouts: [dl] }), vertex: { module: dm }, fragment: { module: dm, targets: [] }, primitive: { topology: 'triangle-list' }, depthStencil: { format: 'depth32float', depthCompare: 'always', depthWriteEnabled: true } });
      for (const rec of recs) {
        const [scene] = rec.split('.'), M = JSON.parse(new TextDecoder().decode(await get(`${rec}.json`))), { W, H, w, h, n, k } = M, px = w * h, frames = [];
        for (let i = 0; i < n; i++) frames.push(await get(`${rec}.${i}`));
        if (!truths.has(scene)) { const a = []; for (let i = n - k; i < n; i++) a.push(new Float32Array(await get(`${scene}.truth.${i}`)).map(see)); const T = a[a.length - 1], mask = new Uint8Array(W * H), edge = new Float32Array(W * H); for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const o = (y * W + x) * 3 + 1; edge[y * W + x] = Math.abs(4 * T[o] - T[o - 3] - T[o + 3] - T[o - W * 3] - T[o + W * 3]); } const cut = edge.slice().sort()[Math.floor(W * H * 0.85)]; edge.forEach((e, i) => { mask[i] = e > cut ? 1 : 0; }); truths.set(scene, { a, mask }); }
        const { a: truth, mask } = truths.get(scene), T = (f, W, H, u) => D.createTexture({ size: [W, H], format: f, usage: u }), cur = T(M.hdr, w, h, 6), plain = T(M.hdr, w, h, 6), vel = T('rg16float', w, h, 6), df = T('r32float', w, h, 6), dep = T('depth32float', w, h, 20), hist = [0, 1].map(() => T('rgba16float', W, H, 21)), row = Math.ceil(W * 8 / 256) * 256, back = D.createBuffer({ size: row * H, usage: 9 }), dg = gpu.bind(g, dl, [df]);
        for (const v of made) {
          const groups = [0, 1].map(i => v.p.bind([cur, hist[1 - i], vel, dep, ...(v.five ? [plain] : [])])); let mse = 0, fine = 0, nf = 0, flick = 0, ff = 0, crisp = 0, crispT = 0, was = null, last = null;
          for (let i = 0; i < n; i++) {
            const b = frames[i], at = 2176; g.queue.writeBuffer(fb, 0, b, 0, 2176); [cur, plain, vel, df].forEach((t, j) => g.queue.writeTexture({ texture: t }, b, { offset: at + j * px * 4, bytesPerRow: w * 4 }, [w, h]));
            const e = D.createCommandEncoder(), d = e.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: dep.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } }); d.setPipeline(dp); d.setBindGroup(0, dg); d.draw(3); d.end();
            const p = e.beginRenderPass({ colorAttachments: [{ view: hist[i & 1].createView(), loadOp: 'clear', storeOp: 'store' }] }); v.p.draw(p, fg, groups[i & 1]); p.end(); const judged = i >= n - k; if (judged) e.copyTextureToBuffer({ texture: hist[i & 1] }, { buffer: back, bytesPerRow: row }, [W, H]); g.queue.submit([e.finish()]); if (!judged) continue;
            await back.mapAsync(1); const s = new Uint16Array(back.getMappedRange()), o = new Float32Array(W * H * 3); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const a = y * row / 2 + x * 4, r = half[s[a]], gg = half[s[a + 1]], bb = half[s[a + 2]], m = 1 / (1 + Math.max(r, gg, bb)), q = (y * W + x) * 3; o[q] = see(r * m); o[q + 1] = see(gg * m); o[q + 2] = see(bb * m); } back.unmap();
            const t = truth[i - n + k], tw = truth[i - n + k - 1]; for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const j = y * W + x, q = j * 3, e = ((o[q] - t[q]) ** 2 + (o[q + 1] - t[q + 1]) ** 2 + (o[q + 2] - t[q + 2]) ** 2) / 3; mse += e; if (mask[j]) { fine += e; nf++; } crisp += Math.abs(o[q + 1] - o[q + 4]); crispT += Math.abs(t[q + 1] - t[q + 4]); if (was) { const d = (o[q + 1] - was[q + 1] - t[q + 1] + tw[q + 1]) ** 2; flick += d; if (mask[j]) ff += d; } }
            was = o; last = o;
          }
          const all = (W - 2) * (H - 2), nm = nf / k; rows.push([rec, v.n, -10 * Math.log10(mse / all / k), -10 * Math.log10(fine / nf), 1000 * Math.sqrt(flick / all / (k - 1)), 1000 * Math.sqrt(ff / nm / (k - 1)), crisp / crispT]);
          if (png) pics.push([`${rec}.${v.n}`, last]); }
        if (png && !pics.some(p => p[0] === `${scene}.truth`)) pics.push([`${scene}.truth`, truth[k - 1]]); [cur, plain, vel, df, dep, ...hist, back].forEach(t => t.destroy()); if (png) for (const [name, o] of pics) if (o) { const im = new ImageData(W, H); for (let j = 0; j < W * H; j++) { for (let a = 0; a < 3; a++) im.data[j * 4 + a] = o[j * 3 + a] * 300; im.data[j * 4 + 3] = 255; } const c = new OffscreenCanvas(W, H); c.getContext('2d').putImageData(im, 0, 0); await fetch(`/rec/${name}.png`, { method: 'POST', body: await c.convertToBlob({ type: 'image/png' }) }); } pics.forEach(p => { p[1] = null; });
      }
      return rows;
    }, { recs, variants, png });
    console.log(`${'recording'.padEnd(14)}${'filter'.padEnd(12)}   PSNR   fine  flicker  fine   crisp`); let lastRec = ''; for (const [r, v, ...n] of out) { console.log(`${(r === lastRec ? '' : r).padEnd(14)}${v.padEnd(12)}${n.map((x, i) => x.toFixed(i < 2 ? 2 : i < 4 ? 1 : 3).padStart(7)).join('')}`); lastRec = r; }
    const by = new Map(); for (const [r, v, ...n] of out) { const k = `${r.slice(r.indexOf('.') + 1).padEnd(14)}${v.padEnd(12)}`, a = by.get(k) ?? by.set(k, [0, 0, 0, 0, 0, 0]).get(k); n.forEach((x, i) => { a[i] += x; }); a[5]++; } console.log('\nall scenes'); for (const [k, a] of [...by].sort((x, y) => (x[0] < y[0] ? -1 : 1))) console.log(k + a.slice(0, 5).map((x, i) => (x / a[5]).toFixed(i < 2 ? 2 : i < 4 ? 1 : 3).padStart(7)).join(''));
  }
} catch (e) { failed = 1; say(String(e.stack ?? e).slice(0, 4000)); } finally { await browser.close(); await server.close(); }
process.exit(failed);
