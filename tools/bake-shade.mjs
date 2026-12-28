/** Bakes the shadows of everything that stands still, for the sun and for the moon, as src/engine/shade.ts reads them: public/assets/world/shade-sun.bin and shade-moon.bin.
 *    node tools/bake-shade.mjs [--seconds 50]    draws pages until the time is up and keeps them in .cache/shade; run it again until it says that nothing is left. Then it writes both files
 *    node tools/bake-shade.mjs --check 1         only says whether the files still fit the world (tests/engine/shade.test.ts asks the same)
 *  --near 0,450 only the pages around this piece of the road; --light sun; --work folder; --out folder. All of it takes some twenty minutes on two cores ($DK_THREADS).
 *  Run it again after a change of what stands where, of the models of trees and houses, of the heights or of the light (evening.ts). */
import { createHash } from 'node:crypto';
import { deflateSync } from 'node:zlib';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { MOON, SUN } from '../src/engine/evening.ts';
import { ACROSS, AIR, AWAY, LEVELS, PAGE_U, PAGE_V, packPages } from '../src/engine/shade.ts';
import { MODELS, createCast, createHills } from './shade-cast.ts';

const root = resolve(import.meta.dirname, '..'), assets = join(root, 'public/assets'), me = fileURLToPath(import.meta.url), json = p => JSON.parse(readFileSync(join(assets, p), 'utf8'));
/** Everything the shadows depend on, in a few letters. The first number counts the ways of reckoning them: one more after every change of tools/shade-cast.ts that shows. */
export function fit() {
  const h = createHash('sha256').update(JSON.stringify([2, LEVELS, AIR, [...SUN, ...MOON].map(x => x.toFixed(5))]));
  for (const f of ['world/instances.json', 'world/dress.json', 'world/crowd.json', 'world/track.json', 'world/world.json', 'world/height.png', 'world/sunvis.png', ...MODELS.map(m => `models/${m}.glb`)]) h.update(createHash('sha256').update(readFileSync(join(assets, f))).digest()); return h.digest('hex').slice(0, 16);
}
/** How far beside the road each level of pages reaches, metres. */
const REACH = [20, 112, 768];
/** Pages along the road, those between two places of it with `near`. */
export function pages(near = []) {
  const { cols: c } = json('world/track.json'), all = []; LEVELS.forEach((L, level) => {
    const size = PAGE_U * L.u, r = near.length ? Math.min(REACH[level], [20, 100, 400][level]) : REACH[level], seen = new Set(); for (let k = Math.floor(near[0] ?? 0); k < Math.min(near[1] ?? 1e9, c.x.length); k++) {
      const u = c.x[k] * ACROSS[0] + c.z[k] * ACROSS[1], v = c.x[k] * AWAY[0] + c.z[k] * AWAY[1]; for (let i = Math.floor((u - r) / size); i <= Math.floor((u + r) / size); i++) for (let j = Math.floor((v - r) / size); j <= Math.floor((v + r) / size); j++) if (Math.hypot(Math.max(i * size, Math.min(u, (i + 1) * size)) - u, Math.max(j * size, Math.min(v, (j + 1) * size)) - v) < r) seen.add(`${i} ${j}`);
    } for (const s of seen) all.push([level, ...s.split(' ').map(Number)]);
  }); return all;
}

/** Things and hills together: a page as it goes into the file. Along the shadows, where nothing changes quickly, chance is smoothed away; that also makes the files smaller. */
export function finish(hills, level, i, j, soil, air) {
  const w = PAGE_U, a = soil.map((x, k) => { const up = k >= w ? soil[k - w] : x, down = k + w < soil.length ? soil[k + w] : x; return Math.round(x * 0.5 + (up + down) * 0.25); }), b = air?.slice() ?? null; hills(level, i, j, a, b); return { level, i, j, soil: a, air: b };
}

/** Wherever a finer page is known the coarser one takes over what it says: then nothing changes on the ground where one layer ends and the next one begins. */
export function mend(list) {
  const at = new Map(list.map(p => [`${p.level} ${p.i} ${p.j}`, p])); for (let level = 0; level < LEVELS.length - 1; level++) for (const p of list) {
    const up = p.level === level && at.get(`${level + 1} ${Math.floor(p.i / 4)} ${Math.floor(p.j / 4)}`); if (!up) continue; const w = PAGE_U / 4, h = PAGE_V / 4, to = (p.j & 3) * h * PAGE_U + (p.i & 3) * w;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let sum = 0; for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) sum += p.soil[(y * 4 + b) * PAGE_U + x * 4 + a]; up.soil[to + y * PAGE_U + x] = Math.round(sum / 16); }
  } return list;
}

async function main() {
  const args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i < 0 ? d : args.splice(i, 2)[1]; }, seconds = +opt('seconds', 50), near = opt('near', '').split(',').filter(Boolean).map(Number), only = opt('light', ''), t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`;
  const work = join(resolve(opt('work', join(root, '.cache/shade'))), fit()); mkdirSync(work, { recursive: true }); const name = ([light, level, i, j]) => join(work, `${light} ${level} ${i} ${j}`);
  const todo = ['sun', 'moon'].filter(l => !only || l === only).flatMap(l => pages(near).map(p => [l, ...p]).sort((a, b) => b[1] - a[1])), left = todo.filter(p => !existsSync(name(p))), all = left.length; console.log(`${todo.length} pages, ${left.length} to draw`);
  await Promise.all(Array.from({ length: Math.min(left.length, +(process.env.DK_THREADS ?? 2)) }, () => new Promise((ok, no) => {
    const w = new Worker(me, { workerData: assets }), next = () => { if (!left.length || Date.now() - t0 > seconds * 1000) { void w.terminate(); return ok(); } w.postMessage(left.shift()); };
    w.on('error', no); w.on('message', m => { if (m.page) { const to = name(m.page); writeFileSync(`${to}.new`, Buffer.concat([m.soil, m.air ?? new Uint8Array()])); renameSync(`${to}.new`, to); } next(); });
  }))); if (all) console.log(`${all - left.length} drawn, ${left.length} left, ${at()}`);
  if (left.length) return;
  const cast = await createCast(assets), hills = await createHills(assets, cast.surface), out = resolve(opt('out', join(assets, 'world'))); mkdirSync(out, { recursive: true });
  for (const l of ['sun', 'moon']) {
    const list = mend(todo.filter(p => p[0] === l).map(([, level, i, j]) => { const b = readFileSync(name([l, level, i, j])), n = PAGE_U * PAGE_V; return finish(hills, level, i, j, new Uint8Array(b.subarray(0, n)), LEVELS[level].air ? new Uint8Array(b.subarray(n)) : null); })); if (!list.length) continue;
    const file = packPages(fit(), list, b => deflateSync(b, { level: 9, memLevel: 9 })); writeFileSync(join(out, `shade-${l}.bin`), file); console.log(`shade-${l}.bin: ${list.length} pages, ${(file.length / 1048576).toFixed(2)} MB, ${at()}`);
  }
}
if (!isMainThread) { const cast = await createCast(workerData); parentPort.on('message', page => { const { soil, air } = cast.page(...page); parentPort.postMessage({ page, soil, air }); }); parentPort.postMessage({}); }
else if (process.argv[1] === me) await main();
