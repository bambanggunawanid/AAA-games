/** Turns dist/ into a folder that can be uploaded as a hosted page: models become .gltf with their pictures beside them (such pages do not
 *  serve .glb files), the page learns its own address, and a list of files for the upload is written.
 *    node tools/build-artifact.mjs [--page https://...] [--out dist-artifact] */
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { manifest } from './manifest.mjs';

const root = fileURLToPath(new URL('..', import.meta.url)), arg = (n, d) => { const i = process.argv.indexOf(`--${n}`); return i < 0 ? d : process.argv[i + 1]; };
const dist = join(root, 'dist'), out = resolve(root, arg('out', 'dist-artifact')), page = arg('page', '');
if (!existsSync(join(dist, 'index.html'))) { console.error('Run "npm run build" first.'); process.exit(1); }
if (out === root || !out.startsWith(resolve(root) + sep)) { console.error('The output folder must lie inside the project.'); process.exit(1); }
rmSync(out, { recursive: true, force: true }); cpSync(dist, out, { recursive: true });

/** One .glb into a .gltf whose buffer holds geometry and animation only, and one file per picture. */
function unpack(path) {
  const b = readFileSync(path), n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n).toString('utf8')), bin = b.subarray(28 + n, 28 + n + b.readUInt32LE(20 + n)), name = basename(path, '.glb'), dir = dirname(path);
  const pictures = new Set(); (j.images ?? []).forEach((im, i) => {
    if (im.bufferView === undefined) return; const v = j.bufferViews[im.bufferView], file = `${name}.${i}.${{ 'image/webp': 'webp', 'image/jpeg': 'jpg', 'image/png': 'png' }[im.mimeType]}`;
    writeFileSync(join(dir, file), bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength)); pictures.add(im.bufferView); delete im.bufferView; im.uri = file;
  });
  const parts = [], map = new Map(); let at = 0;
  j.bufferViews = j.bufferViews.filter((v, i) => { if (pictures.has(i)) return false; map.set(i, map.size); const d = bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), pad = (4 - (d.length & 3)) & 3; parts.push(d, Buffer.alloc(pad)); v.byteOffset = at; v.buffer = 0; at += d.length + pad; return true; });
  for (const a of j.accessors ?? []) { if (a.bufferView !== undefined) a.bufferView = map.get(a.bufferView); if (a.sparse) for (const k of ['indices', 'values']) a.sparse[k].bufferView = map.get(a.sparse[k].bufferView); }
  j.buffers = [{ byteLength: at, uri: `data:application/octet-stream;base64,${Buffer.concat(parts).toString('base64')}` }];
  writeFileSync(join(dir, `${name}.gltf`), JSON.stringify(j)); rmSync(path);
}
const models = join(out, 'assets/models'); for (const f of readdirSync(models)) if (f.endsWith('.glb')) unpack(join(models, f));
manifest(join(out, 'assets'));

let html = readFileSync(join(out, 'index.html'), 'utf8'); if (page) html = html.replace('</title>', `</title>\n<meta name="duskline-page" content="${page.replace(/"/g, '')}">`); writeFileSync(join(out, 'index.html'), html);
const files = [], walk = dir => { for (const e of readdirSync(dir, { withFileTypes: true })) { const p = join(dir, e.name); if (e.isDirectory()) walk(p); else files.push({ as: relative(out, p).split(sep).join('/'), path: p, size: statSync(p).size }); } }; walk(out);
const total = files.reduce((a, f) => a + f.size, 0), big = files.filter(f => f.size > 32 * 1048576);
// uploads take at most 256 files and 64 MiB at a time
const calls = [[]]; let size = 0; for (const f of files.sort((a, b) => (a.as === 'index.html' ? 1 : b.as === 'index.html' ? -1 : a.as < b.as ? -1 : 1))) { if (calls.at(-1).length >= 250 || size + f.size > 56 * 1048576) { calls.push([]); size = 0; } calls.at(-1).push({ as: f.as, path: f.path }); size += f.size; }
writeFileSync(join(root, 'dist-artifact.json'), JSON.stringify(calls, null, 1));
console.log(`${files.length} files, ${(total / 1048576).toFixed(1)} MB, ${calls.length} upload(s)${big.length ? `; too large: ${big.map(f => f.as).join(', ')}` : ''}`); if (big.length) process.exitCode = 1;
