/** Builds what the Android app carries into dist-android/assets/www: the program, and the assets as the light way of drawing needs them.
 *  Phones draw nothing else. It makes large pictures small while it loads them, so here they already come in that size; models are packed as for the
 *  web. Same picture, faster start, half the size.
 *    node tools/build-phone.mjs [--assets-only]          (then android/build.sh makes the APK) */
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateRawSync } from 'node:zlib';
import sharp from 'sharp';
import { follow } from './bake-coarse.mjs';
import { manifest } from './manifest.mjs';
import { makeGlb, openGlb, pack, squeeze } from './pack-models.mjs';

const root = fileURLToPath(new URL('..', import.meta.url)), me = fileURLToPath(import.meta.url);

/** Longest side of a picture in a model, as the light way uses it: `how` in src/engine/engine.ts and `most` in src/engine/models.ts, for a chip that can compress. */
export const modelPicture = (file, material, role) => (/^(rider|alien)/.test(file) && (role === 'data' || !/shirt|skin/.test(material)) ? 512 : 1024);
/** The same for the pictures of the land: `picture()` and `tiles()` in src/engine/engine.ts. */
export const landPicture = file => (/^(asphalt|cracks)/.test(file) ? 1024 : /^clouds/.test(file) ? 2048 : 512);
/** Only for the scripts in art/. The app never plays the MP3 files, but friends without it get the game from this phone, and older iPhones cannot read Opus. */
const UNUSED = /^tex\.json$/;

/** Half as wide and high: four pixels become one. `cut`: leaves and fences, where colour counts as much as it can be seen, so that edges do not get a dark rim. */
function halve(px, w, h, ch, cut) {
  const W = Math.max(1, w >> 1), H = Math.max(1, h >> 1), dx = w > 1 ? ch : 0, dy = h > 1 ? w * ch : 0, out = Buffer.alloc(W * H * ch);
  for (let y = 0, o = 0; y < H; y++) for (let x = 0; x < W; x++, o += ch) {
    const a = (y * 2 * w + x * 2) * ch, at = [a, a + dx, a + dy, a + dx + dy];
    if (cut && ch === 4) { let sum = 0; for (const i of at) sum += px[i + 3] + 5; for (let c = 0; c < 3; c++) { let v = 0; for (const i of at) v += px[i + c] * (px[i + 3] + 5); out[o + c] = Math.round(v / sum); } out[o + 3] = (sum - 20 + 2) >> 2; }
    else for (let c = 0; c < ch; c++) out[o + c] = (px[at[0] + c] + px[at[1] + c] + px[at[2] + c] + px[at[3] + c] + 2) >> 2;
  }
  return { px: out, w: W, h: H };
}

/** The picture with no side longer than `most`. One that is small enough is only saved better, as for the web. */
export async function shrink(bytes, mime, role, most, cut = false) {
  const { width, height } = await sharp(bytes).metadata(); if (Math.max(width, height) <= most) return squeeze(bytes, mime, role);
  const { data, info } = await sharp(bytes).raw().toBuffer({ resolveWithObject: true }); let p = { px: data, w: info.width, h: info.height }; while (Math.max(p.w, p.h) > most) p = halve(p.px, p.w, p.h, info.channels, cut);
  const out = sharp(p.px, { raw: { width: p.w, height: p.h, channels: info.channels } });
  // alpha is often no transparency but a mask for the dye of a shirt: the colour where it is zero has to stay as it is
  return /webp/.test(mime) ? out.webp({ quality: 80, alphaQuality: 90, effort: 6, smartSubsample: true, exact: !cut }).toBuffer() : out.jpeg({ quality: role === 'normal' ? 82 : 76, mozjpeg: true, chromaSubsampling: '4:4:4' }).toBuffer();
}

const WIDTH = { 5120: 1, 5121: 1, 5122: 2, 5123: 2 }, SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
/** Stores corners and triangles column by column as steps from the value before wherever an archive then packs them better; `walk` in src/engine/files.ts adds them up again.
 *  Everything keeps its place and length. */
export function step({ j, bin }) {
  for (const a of j.accessors) {
    const w = WIDTH[a.componentType], n = SIZE[a.type], v = j.bufferViews[a.bufferView], b = bin.subarray(v.byteOffset, v.byteOffset + v.byteLength), o = Buffer.alloc(b.length); if (!w || b.length !== a.count * n * w) continue;
    for (let c = 0, at = 0; c < n; c++, at += a.count * w) for (let k = 0, was = 0; k < a.count; k++) {
      const i = k * n + c, x = w === 2 ? b.readInt16LE(i * 2) : b.readInt8(i), d = w === 2 ? ((x - was) << 16) >> 16 : ((x - was) << 24) >> 24, z = (d << 1) ^ (d >> 31); was = x;
      o[at + k] = z & 255; if (w === 2) o[at + a.count + k] = (z >> 8) & 255;
    }
    if (deflateRawSync(o).length < deflateRawSync(b).length * 0.97) { o.copy(b); a.extras = { ...a.extras, dk_d: 1 }; }
  }
  return { j, bin };
}

/** A model with small pictures. */
async function model(name, bytes) {
  const { j, bin } = openGlb(bytes), chunks = [bin], source = t => (t === undefined ? -1 : j.textures[t.index].extensions?.EXT_texture_webp?.source ?? j.textures[t.index].source); let end = bin.length;
  for (const [i, im] of (j.images ?? []).entries()) {
    let most = 0, role = 'data', cut = false; const use = (m, r) => { most = Math.max(most, modelPicture(name, m.name ?? '', r)); role = r; };
    for (const m of j.materials ?? []) {
      const p = m.pbrMetallicRoughness ?? {};
      if (source(p.metallicRoughnessTexture) === i) use(m, 'data'); if (source(m.normalTexture) === i) use(m, 'normal');
      if (source(p.baseColorTexture) === i) { use(m, 'base'); cut ||= m.alphaMode === 'MASK' || m.extras?.dk_shader === 'foliage'; }
    }
    const v = j.bufferViews[im.bufferView], raw = bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), small = await shrink(raw, im.mimeType, role, most || 512, cut);
    // the new one goes to the end, the old one is left behind when the model is packed
    const pad = (4 - (end & 3)) & 3; chunks.push(Buffer.alloc(pad), small); j.bufferViews[im.bufferView] = { buffer: 0, byteOffset: end + pad, byteLength: small.length }; end += pad + small.length;
  }
  const d = step(await pack({ j, bin: Buffer.concat(chunks) })); d.j.asset = { ...d.j.asset, extras: { ...d.j.asset?.extras, dk_packed: 1 } }; return makeGlb(d.j, d.bin);
}

/** Writes the assets for phones into `out`. What has been made once by these very scripts is taken from .cache/phone. */
export async function packPhone(out, from = join(root, 'public/assets')) {
  const own = createHash('sha256').update(readFileSync(me)).update(readFileSync(new URL('./pack-models.mjs', import.meta.url))).digest(), store = join(root, '.cache/phone'), sum = {}; mkdirSync(store, { recursive: true });
  const kept = async (name, b, make) => { const at = join(store, createHash('sha256').update(own).update(name).update(b).digest('hex')); if (existsSync(at)) return readFileSync(at); const o = await make(); writeFileSync(`${at}.new`, o); renameSync(`${at}.new`, at); return o; };
  rmSync(out, { recursive: true, force: true }); const jobs = [];
  for (const kind of readdirSync(from, { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name)) {
    mkdirSync(join(out, kind), { recursive: true });
    for (const f of readdirSync(join(from, kind))) if (!UNUSED.test(f) && !f.startsWith('.')) jobs.push(async () => {
      const p = join(from, kind, f), to = join(out, kind, f), b = readFileSync(p), mime = f.endsWith('.webp') ? 'image/webp' : f.endsWith('.jpg') ? 'image/jpeg' : ''; let o = b;
      if (f === 'coarse.png') o = await kept(f, Buffer.concat([b, readFileSync(new URL('./bake-coarse.mjs', import.meta.url))]), () => follow(b, m => openGlb(readFileSync(join(from, 'models', `${m}.glb`)))));          // packing sorts the corners that these lists name
      else if (f.endsWith('.glb')) o = await kept(f, b, () => model(f.slice(0, -4), b)); else if (mime) o = await kept(f, b, () => shrink(b, mime, 'normal', landPicture(f)));
      if (o === b) copyFileSync(p, to); else writeFileSync(to, o); const s = sum[kind] ??= [0, 0]; s[0] += b.length; s[1] += o.length;
    });
  }
  await Promise.all([1, 2].map(async () => { while (jobs.length) await jobs.shift()(); }));
  manifest(out); for (const [k, [a, b]] of Object.entries(sum)) console.log(`${k} ${(a / 1048576).toFixed(1)} MB -> ${(b / 1048576).toFixed(1)} MB`);
}

if (process.argv[1] === me) {
  const www = join(root, 'dist-android/assets/www');
  if (!process.argv.includes('--assets-only')) {
    const { build } = await import('vite');
    // the app has an icon and a splash of its own, so the page needs no manifest for the home screen
    await build({ root, configFile: join(root, 'vite.config.ts'), publicDir: false, logLevel: 'warn', build: { outDir: www, emptyOutDir: true }, plugins: [{ name: 'page of the app', transformIndexHtml: { order: 'pre', handler: html => html.replace(/<link rel="manifest"[^>]*>\s*/, '') } }] });
  }
  await packPhone(join(www, 'assets'));
}
