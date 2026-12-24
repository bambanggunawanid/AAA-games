/** Writes manifest.json into a folder of assets: every file the game loads with its size, so that the loading bar is honest and missing files are known.
 *    node tools/manifest.mjs [folder, public/assets] [--versions]
 *  With versions it also holds the start of each file's hash. The game then asks for name?v=version, and server/static.mjs lets browsers and
 *  Cloudflare keep that for good. Without them the names are used as they are, for places that serve files in their own way. */
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export function manifest(root, versions = false) {
  const out = {}, entry = p => (versions ? [statSync(p).size, createHash('sha256').update(readFileSync(p)).digest('base64url').slice(0, 10)] : statSync(p).size);
  const walk = dir => { for (const e of readdirSync(dir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) { const p = join(dir, e.name); if (e.isDirectory()) walk(p); else if (e.name !== 'manifest.json' && !e.name.startsWith('.')) out[relative(root, p).split(sep).join('/')] = entry(p); } };
  walk(root); writeFileSync(join(root, 'manifest.json'), JSON.stringify(out)); return out;
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [root = fileURLToPath(new URL('../public/assets', import.meta.url))] = process.argv.slice(2).filter(a => !a.startsWith('--')), m = manifest(root, process.argv.includes('--versions'));
  console.log(`${Object.keys(m).length} files, ${(Object.values(m).reduce((a, b) => a + (b[0] ?? b), 0) / 1048576).toFixed(1)} MB`);
}
