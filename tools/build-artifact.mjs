/** Turns dist/ into a folder that can be uploaded as a hosted page: models become .gltf with their pictures beside them (such pages do not
 *  serve .glb files), the page learns its own address, and a list of files for the upload is written.
 *    node tools/build-artifact.mjs [--page https://...] [--out dist-artifact] */
import { cpSync, existsSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { manifest } from './manifest.mjs';
import { unpack } from './unpack-glb.mjs';

const root = fileURLToPath(new URL('..', import.meta.url)), arg = (n, d) => { const i = process.argv.indexOf(`--${n}`); return i < 0 ? d : process.argv[i + 1]; };
const dist = join(root, 'dist'), out = resolve(root, arg('out', 'dist-artifact')), page = arg('page', '');
if (!existsSync(join(dist, 'index.html'))) { console.error('Run "npm run build" first.'); process.exit(1); }
if (out === root || !out.startsWith(resolve(root) + sep)) { console.error('The output folder must lie inside the project.'); process.exit(1); }
rmSync(out, { recursive: true, force: true }); cpSync(dist, out, { recursive: true });

const models = join(out, 'assets/models'); for (const f of readdirSync(models)) if (f.endsWith('.glb')) { unpack(join(models, f), models); rmSync(join(models, f)); }
// nor .wasm and .bin files, and people outside may not see a page with a file that cannot be read: the translator for browsers without WebGPU and the baked shadows go as text, see `plainBytes` in src/engine/files.ts
for (const f of ['gl/naga.wasm', 'world/shade-sun.bin', 'world/shade-moon.bin']) { const p = join(out, 'assets', f); writeFileSync(p.replace(/\.\w+$/, '.json'), `[\n${readFileSync(p).toString('base64').match(/.{1,1000}/g).map(l => `"${l}"`).join(',\n')}\n]\n`); rmSync(p); }
manifest(join(out, 'assets'));
// hosted pages cannot be put on the home screen as an app of their own, and do not serve the list for it
rmSync(join(out, 'app.webmanifest'), { force: true }); rmSync(join(out, 'icons'), { recursive: true, force: true });

let html = readFileSync(join(out, 'index.html'), 'utf8').replace(/<link rel="manifest"[^>]*>\s*/, ''); if (page) html = html.replace(/<meta name="claude:search"[^>]*>/, m => `${m}\n<meta name="duskline-page" content="${page.replace(/"/g, '')}">`); writeFileSync(join(out, 'index.html'), html);
const files = [], walk = dir => { for (const e of readdirSync(dir, { withFileTypes: true })) { const p = join(dir, e.name); if (e.isDirectory()) walk(p); else files.push({ as: relative(out, p).split(sep).join('/'), path: p, size: statSync(p).size }); } }; walk(out);
const total = files.reduce((a, f) => a + f.size, 0), big = files.filter(f => f.size > 32 * 1048576);
// uploads take at most 256 files and 64 MiB at a time
const calls = [[]]; let size = 0; for (const f of files.sort((a, b) => (a.as === 'index.html' ? 1 : b.as === 'index.html' ? -1 : a.as < b.as ? -1 : 1))) { if (calls.at(-1).length >= 250 || size + f.size > 56 * 1048576) { calls.push([]); size = 0; } calls.at(-1).push({ as: f.as, path: f.path }); size += f.size; }
writeFileSync(join(root, 'dist-artifact.json'), JSON.stringify(calls, null, 1));
console.log(`${files.length} files, ${(total / 1048576).toFixed(1)} MB, ${calls.length} upload(s)${big.length ? `; too large: ${big.map(f => f.as).join(', ')}` : ''}`); if (big.length) process.exitCode = 1;
