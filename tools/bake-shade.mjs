/** Bakes the shadows of everything that stands still, for the sun and for the moon, as src/engine/shade.ts reads them: public/assets/world/shade-sun.bin and shade-moon.bin.
 *    node tools/bake-shade.mjs [--seconds 50]    draws pages until the time is up and keeps them in .cache/shade; run it again until it says that nothing is left. Then it writes both files
 *    node tools/bake-shade.mjs --check           only says whether the files still fit the world (tests/engine/shade.test.ts asks the same)
 *  --near 0,450 only the pages around this piece of the road; --light sun; --work folder; --out folder. All of it takes some twenty minutes on two cores ($DK_THREADS).
 *  Run it again after a change of what stands where, of the models of trees and houses, of the heights or of the light (evening.ts). */
import { createHash } from 'node:crypto';
import { constants, deflateSync } from 'node:zlib';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { MOON, SUN } from '../src/engine/evening.ts';
import { parseGltf } from '../src/engine/files.ts';
import { ACROSS, AIR, AWAY, LEVELS, PAGE_U, PAGE_V, keyOf, openPages, packPages } from '../src/engine/shade.ts';
import { openGlb } from './pack-models.mjs';
import { MODELS, createCast, createHills } from './shade-cast.ts';

const root = resolve(import.meta.dirname, '..'), assets = join(root, 'public/assets'), me = fileURLToPath(import.meta.url), json = p => JSON.parse(readFileSync(join(assets, p), 'utf8'));
/** The part of a WebP that says where it is transparent, or all of it when there is no such part. */
function holes(b) { for (let at = 12; at + 8 < b.length;) { const n = b.readUInt32LE(at + 4); if (b.toString('latin1', at, at + 4) === 'ALPH') return b.subarray(at + 8, at + 8 + n); at += 8 + n + (n & 1); } return b; }
/** Everything the shadows depend on, in a few letters. The first number counts the ways of reckoning them: one more after every change of tools/shade-cast.ts that shows.
 *  Of the models only their shapes count and the holes in the pictures of their leaves: other colours change no shadow, nor does a fifth shape for the far distance. */
export async function fit() {
  const h = createHash('sha256'), add = x => h.update(createHash('sha256').update(x).digest()); add(JSON.stringify([3, LEVELS, AIR, [...SUN, ...MOON].map(x => x.toFixed(5))]));
  for (const f of ['instances.json', 'dress.json', 'crowd.json', 'track.json', 'world.json', 'height.png', 'sunvis.png']) add(readFileSync(join(assets, 'world', f)));
  for (const m of MODELS) {
    const b = readFileSync(join(assets, `models/${m}.glb`)), src = await parseGltf({ bytes: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }, m), { j, bin } = openGlb(b); for (const n of src.nodes) {
      const lod = /_LOD(\d)$/.exec(n.name)?.[1]; if (n.mesh < 0 || lod > 3) continue; add(JSON.stringify([m, n.name, n.t])); for (const p of src.meshes[n.mesh].prims) {
        const mat = src.materials[p.material]; if (mat?.shader === 'glass') continue; for (const a of [p.attrs.POSITION, p.attrs.TEXCOORD_0, p.attrs.COLOR_0].map(x => x?.data).concat([p.indices])) add(a ? new Uint8Array(a.buffer, a.byteOffset, a.byteLength) : 'none'); if (mat?.cutout && mat.base >= 0 && !(lod > 0)) { const v = j.bufferViews[j.images[mat.base].bufferView]; add(holes(bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength))); }
      }
    }
  } return h.digest('hex').slice(0, 16);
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

/** What is wrong with the files, in words; nothing when they fit the world as it is now. */
export async function check(folder = join(assets, 'world')) {
  const bad = [], now = await fit(), want = pages(); let size = 0; for (const l of ['sun', 'moon']) {
    const f = `shade-${l}.bin`, p = join(folder, f); if (!existsSync(p)) { bad.push(`${f} is not there`); continue; } const b = readFileSync(p); size += b.length; try {
      const book = openPages(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)), gone = want.filter(q => !book.at.has(keyOf(...q))).length; if (book.fit !== now) bad.push(`${f} was made for another world: ${book.fit}, and now it is ${now}`); if (gone) bad.push(`${f} lacks ${gone} of ${want.length} pages`);
    } catch (e) { bad.push(`${f}: ${e.message}`); }
  } if (size > 8 * 1048576) bad.push(`together they have ${(size / 1048576).toFixed(2)} MB, more than 8`); return bad;
}

async function main() {
  const args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i < 0 ? d : args.splice(i, 2)[1]; }, seconds = +opt('seconds', 50), near = opt('near', '').split(',').filter(Boolean).map(Number), only = opt('light', ''), t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`;
  const out = resolve(opt('out', join(assets, 'world'))); if (process.argv.includes('--check')) { const bad = await check(out); console.log(bad.length ? `${bad.join('\n')}\nrun tools/bake-shade.mjs` : 'the baked shadows fit the world'); process.exitCode = bad.length ? 1 : 0; return; }
  const now = await fit(), work = join(resolve(opt('work', join(root, '.cache/shade'))), now); mkdirSync(work, { recursive: true }); const name = ([light, level, i, j]) => join(work, `${light} ${level} ${i} ${j}`);
  const todo = ['sun', 'moon'].filter(l => !only || l === only).flatMap(l => pages(near).map(p => [l, ...p]).sort((a, b) => b[1] - a[1])), left = todo.filter(p => !existsSync(name(p))), all = left.length; console.log(`${todo.length} pages, ${left.length} to draw`);
  await Promise.all(Array.from({ length: Math.min(left.length, +(process.env.DK_THREADS ?? 2)) }, () => new Promise((ok, no) => {
    const w = new Worker(me, { workerData: assets }), next = () => { if (!left.length || Date.now() - t0 > seconds * 1000) { void w.terminate(); return ok(); } w.postMessage(left.shift()); };
    w.on('error', no); w.on('message', m => { if (m.page) { const to = name(m.page); writeFileSync(`${to}.new`, Buffer.concat([m.soil, m.air ?? new Uint8Array()])); renameSync(`${to}.new`, to); } next(); });
  }))); if (all) console.log(`${all - left.length} drawn, ${left.length} left, ${at()}`);
  if (left.length) return;
  const cast = await createCast(assets), hills = await createHills(assets, cast.surface); mkdirSync(out, { recursive: true });
  for (const l of ['sun', 'moon']) {
    const list = mend(todo.filter(p => p[0] === l).map(([, level, i, j]) => { const b = readFileSync(name([l, level, i, j])), n = PAGE_U * PAGE_V; return finish(hills, level, i, j, new Uint8Array(b.subarray(0, n)), LEVELS[level].air ? new Uint8Array(b.subarray(n)) : null); })); if (!list.length) continue;
    const file = packPages(now, list, b => deflateSync(b, { level: 9, memLevel: 9, strategy: constants.Z_FILTERED })); writeFileSync(join(out, `shade-${l}.bin`), file); console.log(`shade-${l}.bin: ${list.length} pages, ${(file.length / 1048576).toFixed(2)} MB, ${at()}`);
  }
}
if (!isMainThread) { const cast = await createCast(workerData); parentPort.on('message', page => { const { soil, air } = cast.page(...page); parentPort.postMessage({ page, soil, air }); }); parentPort.postMessage({}); }
else if (process.argv[1] === me) await main();
