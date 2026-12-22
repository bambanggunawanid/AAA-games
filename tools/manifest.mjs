/** Writes public/assets/manifest.json: every file the game loads with its size, so that the loading bar is honest and missing files are known. */
import { readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export function manifest(root) {
  const out = {};
  const walk = dir => { for (const e of readdirSync(dir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) { const p = join(dir, e.name); if (e.isDirectory()) walk(p); else if (e.name !== 'manifest.json' && !e.name.startsWith('.')) out[relative(root, p).split(sep).join('/')] = statSync(p).size; } };
  walk(root); writeFileSync(join(root, 'manifest.json'), JSON.stringify(out)); return out;
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const root = process.argv[2] ?? fileURLToPath(new URL('../public/assets', import.meta.url)), m = manifest(root), total = Object.values(m).reduce((a, b) => a + b, 0);
  console.log(`${Object.keys(m).length} files, ${(total / 1048576).toFixed(1)} MB`);
}
