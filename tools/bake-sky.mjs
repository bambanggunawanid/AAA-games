/** Works out the two skies of the game beforehand, the evening and the night: a phone needs seconds for each of them.
 *    node tools/bake-sky.mjs        about 2 s; writes public/assets/world/sky.png, see packSkies in src/engine/atmosphere.ts
 *  Run it again when atmosphere.ts changes, or the height of sun or moon or the haze in evening.ts. Until then the game notices only another sun or haze, and works the sky out itself. */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { createServer } from 'vite';

const root = fileURLToPath(new URL('..', import.meta.url)), v = await createServer({ root, appType: 'custom', logLevel: 'silent', server: { middlewareMode: true, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true } });
const { computeSky, packSkies, SKY_W } = await v.ssrLoadModule('/src/engine/atmosphere.ts'), { EVENING, MOON, NIGHT, SUN } = await v.ssrLoadModule('/src/engine/evening.ts'), list = [[SUN, EVENING.haze], [MOON, NIGHT.haze]].map(([sun, haze]) => ({ sun, haze, sky: computeSky(sun, { haze }) }));
const d = packSkies(list), png = await sharp(d, { raw: { width: SKY_W, height: d.length / SKY_W / 3, channels: 3 } }).toColourspace('rgb16').png({ compressionLevel: 9, adaptiveFiltering: true, palette: false }).toBuffer(); await v.close();
writeFileSync(fileURLToPath(new URL('../public/assets/world/sky.png', import.meta.url)), png); console.log(`${list.length} skies, ${(png.length / 1024).toFixed(0)} KB`);
