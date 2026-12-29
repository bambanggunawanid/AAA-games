/** Plays the real game in a headless browser and takes pictures of it, interface included.
 *    node tools/play.mjs title rider ride:12 ride:40 finish --out shots --w 960 --h 540
 *  Scenes run in order in one page: title[:s], rider, settings, friends, count, ride:<race seconds>, crash, pause, finish, results.
 *  --q low|medium|high picture, --night 1, --mode 1 against the aliens, --who 3 --gear 1 the rider, --unlock 1 everything won already.
 *  --gl 1 draws with WebGL 2 instead of WebGPU, --gl plain without the extensions that few phones have. --strict 1 asks after every call to WebGL whether there is a complaint, by the rules of Android's web view.
 *  --blank 1 leaves the 3D picture out and checks only the course of the game and the interface.
 *  The simulation is stepped without drawing in between, so a whole race takes seconds; only the pictures cost time. */
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { createServer } from 'vite';
import { strict } from './strict.mjs';

const require = createRequire(import.meta.url), { chromium } = require('playwright');
const args = process.argv.slice(2), opt = (n, d) => { let v = d; for (let i; (i = args.lastIndexOf(`--${n}`)) >= 0;) v = args.splice(i, 2)[1]; return v; };
const out = opt('out', 'shots'), w = +opt('w', 960), h = +opt('h', 540), port = +opt('port', 5300 + Math.floor(Math.random() * 400)), overlay = opt('overlay', ''), shadow = opt('shadow', '1024'), frames = +opt('frames', 3), prefix = opt('prefix', ''), limit = +opt('limit', 600), extra = opt('query', ''), room = opt('room', ''), blank = opt('blank', '') !== '', gl = opt('gl', ''), asking = opt('strict', '') !== '';
const night = opt('night', '') === '1', mode = +opt('mode', 0), who = opt('who', ''), gear = opt('gear', ''), q = opt('q', ''), unlock = opt('unlock', '') === '1';
mkdirSync(out, { recursive: true }); const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`;
const root = resolve(import.meta.dirname, '..'), plugins = [{ name: 'stand-ins', enforce: 'pre',
  configureServer(s) { s.middlewares.use((req, res, next) => {
    const url = decodeURIComponent((req.url ?? '').split('?')[0]), p = url.replace(/^\/assets\//, ''); if (p === url || p.includes('..')) return next();
    const f = [join(root, 'public/assets', p), overlay && join(resolve(overlay), p)].find(x => x && existsSync(x) && statSync(x).isFile()); if (!f) { res.statusCode = 404; return res.end('no such asset'); }
    res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res);
  }); },
  // the sound engine may still be missing while other parts are tested
  resolveId(id) { return id.endsWith('/audio/index.ts') && !existsSync(join(root, 'src/audio/index.ts')) ? '\0silence' : null; },
  load(id) { return id === '\0silence' ? 'export const createAudio = () => ({ unlock: async () => {}, update() {}, cue() {}, music() {}, volumes() {}, muted: false, mute() {}, dispose() {} });' : null; },
}];
const server = await createServer({ root, server: { port, strictPort: false, hmr: false, watch: null }, logLevel: 'error', plugins }); await server.listen(); const base = server.resolvedUrls.local[0];
const browser = await chromium.launch({ args: [...(gl ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan,WebGPU']), '--ignore-gpu-blocklist', '--js-flags=--max-old-space-size=4096', '--autoplay-policy=no-user-gesture-required'] });
const killer = setTimeout(async () => { console.error(`gave up after ${limit} s`); await browser.close().catch(() => {}); process.exit(3); }, limit * 1000); let bad = 0;
const page = await browser.newPage({ viewport: { width: w, height: h } });
page.on('console', m => { if (/404 \(Not Found\)|stand-in|left out: models/.test(m.text())) return; if (m.type() === 'error' || m.type() === 'warning') { if (m.type() === 'error') bad++; console.log(`[${m.type()}] ${m.text().slice(0, 900)}`); } }); page.on('pageerror', e => { bad++; console.log(`[page] ${(e.stack ?? String(e)).slice(0, 900)}`); });
if (asking) await page.addInitScript(strict);
if (q || who || gear || unlock) await page.addInitScript(o => { if (!sessionStorage.getItem('set')) { sessionStorage.setItem('set', '1'); localStorage.setItem('duskline.1', JSON.stringify(o)); } }, { ...(q ? { settings: { quality: q } } : {}), look: { who: +(who || 0), ...(gear ? { gear: +gear } : {}) }, unlocks: { rockets: unlock, aliens: unlock || +who > 5 } });
await page.goto(`${base}?test&shadow=${shadow}${gl ? `&gl=${gl}` : ''}${extra ? `&${extra}` : ''}${room ? `&room=${room}` : ''}`); await page.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: limit * 1000 });
const failed = await page.evaluate(() => window.dusklineFailed); if (failed) { console.log('failed:', failed); await browser.close(); process.exit(1); }
await page.keyboard.press('Shift');                               // the first key switches the sound on, as it does for a player
console.log(`loaded at ${at()}`);
await page.evaluate(() => {
  const D = window.duskline; let now = performance.now(); const DT = 1 / 60, wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
  const drive = (D.drive = () => { // follows the racing line, brakes by sliding when told that the bend comes too fast
    const s = D.game.state.ride; if (!s) return; const r = s.rider, look = 5 + r.speed * 0.5, p = D.track.at(r.s + look), d = p.line * 0.75, x = p.x + p.rx * d, z = p.z + p.rz * d, want = Math.atan2(x - r.x, z - r.z), e = wrap(want - r.yaw);
    const heat = Math.max(...D.model.hud.roadHeat.slice(0, 26)); D.input.touch({ steer: Math.max(-1, Math.min(1, -e * 3.4)), skill: s.arena.energy >= 1 && Math.floor(now / 250) % 2 === 0, fire: (s.arena.lock?.hold ?? 0) >= 1 && Math.floor(now / 250) % 2 === 0, tuck: r.speed < 5 || (heat < 0.05 && Math.abs(e) < 0.12), brake: heat > 0.3 && heat < 0.6, slide: heat > 0.6 || (r.crash !== null && Math.floor(now / 300) % 2 === 0) });
  });
  D.pump = (seconds, driving = true) => { for (let i = 0; i < Math.round(seconds / DT); i++) { if (driving) drive(); now += DT * 1000; D.game.step(now, DT); } D.model.touch = false; D.ui.render(D.model); };
  D.still = document.createElement('canvas'); D.still.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;z-index:0'; document.getElementById('view').after(D.still);
  D.snap = async (n, driving) => { D.size(); D.stage.riders?.settle(); for (let i = 0; i < n; i++) { D.pump(DT, driving); D.game.paint(); await D.engine.g.queue.onSubmittedWorkDone(); if (i === 0) { await D.engine.shared.shade?.fill(); D.exposure = await D.engine.settle(); } } const c = await D.engine.capture(); D.still.width = c.w; D.still.height = c.h; D.still.getContext('2d').putImageData(new ImageData(c.data, c.w, c.h), 0, 0); };
  D.report = () => { const s = D.game.state, r = s.ride?.rider, f = s.ride?.arena; return { ...(f && (f.ammo || f.energy || f.won || f.shots.length) ? { ammo: f.ammo, energy: +f.energy.toFixed(2), drone: +f.drone.toFixed(2), foes: s.ride.bots.filter(b => b.maxHp).map(b => b.hp).join(''), shots: f.shots.length, crates: f.crates.length, won: f.won } : {}), screen: s.screen, ...(D.exposure ? { exposure: +D.exposure.toFixed(2) } : {}), clock: +(s.clock / 1000).toFixed(1), ...(r ? { s: +r.s.toFixed(0), d: +r.d.toFixed(1), mph: +(r.speed * 2.237).toFixed(0), slide: +r.slide.toFixed(2), crash: r.crash?.cause ?? null, score: r.score, done: s.ride.finished } : {}) }; };
});
const click = async text => { for (let n = 0; ; n++) { if (await page.evaluate(t => { const b = [...document.querySelectorAll('.dk button, .dk label')].find(x => x.offsetParent && x.textContent.trim().startsWith(t)); b?.click(); return !!b; }, text)) break; if (n > 60) throw new Error(`no button "${text}"`); await page.waitForTimeout(150); } await page.waitForTimeout(120); };
const snap = async (name, driving = true, wait = 450) => { await page.evaluate(([n, d, b]) => (b ? window.duskline.pump(n / 60, d) : window.duskline.snap(n, d)), [frames, driving, blank]); await page.waitForTimeout(wait); const f = `${out}/${prefix}${name}.png`; writeFileSync(f, await page.screenshot({ timeout: 120000 })); console.log(`${f} at ${at()} ${JSON.stringify(await page.evaluate(() => window.duskline.report()))}`); };
const until = (sec) => page.evaluate(async sec => { const D = window.duskline; let guard = 0; while (D.game.state.clock < sec * 1000 && D.game.state.ride && D.game.state.ride.finished === null && guard++ < 6000) { D.pump(0.1); if (guard % 100 === 0) await 0; } }, sec);
const inRide = async () => { if (await page.evaluate(() => !!window.duskline.game.state.ride)) return; await click('Ride'); if (night) await click('Night'); await click(mode ? 'Against' : 'Race'); };
for (const scene of args.length ? args : ['title']) {
  const [name, value] = scene.split(':'), tag = scene.replace(/[:.]/g, '-');
  if (name === 'title') { await page.evaluate(s => window.duskline.pump(s, false), +(value ?? 2)); await snap(tag, false, 1800); }
  else if (name === 'rider' || name === 'settings' || name === 'friends') { await click({ rider: 'Rider', settings: 'Settings', friends: 'Ride with friends' }[name]); await page.evaluate(() => window.duskline.pump(1, false)); await snap(tag, false); await click('Back'); }
  else if (name === 'count') { await inRide(); await page.evaluate(() => window.duskline.pump(1.5)); await snap(tag); }
  else if (name === 'ride') { await inRide(); await until(+value); await snap(tag); }
  else if (name === 'slide') { await inRide(); await page.evaluate(() => { const D = window.duskline; for (let i = 0; i < 9000 && D.game.state.ride.rider.slide < 0.75 && D.game.state.ride.finished === null; i++) D.pump(1 / 60); D.pump(0.25); }); await snap(tag); }
  else if (name === 'car') { await inRide(); await page.evaluate(m => { const D = window.duskline, near = () => D.game.state.ride.cars.some(c => c.s - D.game.state.ride.rider.s < m && c.s > D.game.state.ride.rider.s); for (let i = 0; i < 9000 && !near() && D.game.state.ride.finished === null; i++) D.pump(1 / 60); }, +(value ?? 22)); await snap(tag); }
  else if (name === 'enrich') await page.evaluate(() => window.duskline.engine.enrich());
  else if (name === 'rail') { // rides down to <s> and leans into what stands at the side of the road
    await inRide(); const what = await page.evaluate(async s => {
      const D = window.duskline, got = []; const was = D.stage.happened; D.stage.happened = e => { if (e.type === 'rail' || e.type === 'knock' || e.type === 'crash') got.push(`${e.type} ${e.what ?? e.title ?? ''} ${(e.strength ?? 0).toFixed(2)} at ${D.game.state.ride.rider.s.toFixed(0)}, ${(D.game.state.ride.rider.speed * 2.237).toFixed(0)} mph`); was(e); };
      let n = 0; while (D.game.state.ride.rider.s < s && n++ < 6000) { D.pump(0.1); if (n % 100 === 0) await 0; } const r = D.game.state.ride.rider, side = D.track.at(r.s).flags & 1 ? -1 : 1;
      for (let i = 0; i < 400 && !got.length; i++) { D.input.touch({ steer: side * (Math.abs(r.d) < 2.5 ? 0.55 : 0.3), tuck: false, slide: false, brake: false }); D.pump(1 / 60, false); } D.pump(0.05, false); return got.slice(0, 4);
    }, +(value ?? 3050)); console.log(what.join(' | ') || 'touched nothing'); await snap(tag, false); await page.evaluate(() => window.duskline.pump(0.5, false)); console.log(JSON.stringify(await page.evaluate(() => window.duskline.report())));
  }
  else if (name === 'crash') { await inRide(); await until(18); await page.evaluate(() => { const D = window.duskline; D.input.touch({ steer: 1, tuck: true, slide: false, brake: false }); for (let i = 0; i < 3000 && !D.game.state.ride.rider.crash; i++) D.pump(1 / 60, false); D.pump(0.5, false); }); await snap(tag, false); }
  else if (name === 'pause') { await inRide(); await page.keyboard.press('Escape'); await page.evaluate(() => window.duskline.pump(0.1)); await snap(tag, false); await page.keyboard.press('Escape'); await page.evaluate(() => window.duskline.pump(0.1)); }
  else if (name === 'finish') { await inRide(); await until(900); await page.evaluate(s => window.duskline.pump(s), +(value ?? 1.5)); await snap(tag); }
  else if (name === 'results') { await page.evaluate(() => window.duskline.pump(5)); await snap(tag); }
  else if (name === 'lobby') { await click('Ride with friends'); await click('Create a room'); await page.waitForFunction(() => window.duskline.model.screen === 'lobby', null, { timeout: 20000 }); await page.evaluate(() => window.duskline.pump(1, false)); await snap(tag, false); }
  else console.log(`unknown scene ${name}`);
}
console.log(`done at ${at()}, ${bad} error(s)`); clearTimeout(killer); await browser.close(); await server.close(); process.exit(bad ? 2 : 0);
