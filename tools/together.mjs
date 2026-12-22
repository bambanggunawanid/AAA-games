/** Two riders in one room, headless: does everybody see everybody, start together and get the same rivals and cars?
 *    node tools/together.mjs [--server 1] [--seconds 20]     --server 1 plays through server/index.mjs, otherwise between tabs
 *  Runs in real time because the network does; nothing is drawn. */
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.indexOf(`--${n}`); return i < 0 ? d : args[i + 1]; };
const root = resolve(import.meta.dirname, '..'), overlay = opt('overlay', ''), seconds = +opt('seconds', 20), withServer = opt('server', '') !== '', people = +opt('people', 2);
const relay = withServer ? spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, PORT: '8787' }, stdio: ['ignore', 'pipe', 'pipe'] }) : null; relay?.stderr.on('data', d => console.log(`[server] ${d}`.trim()));
const plugins = [{ name: 'stand-ins', enforce: 'pre', configureServer(s) { s.middlewares.use((req, res, next) => {
  const url = decodeURIComponent((req.url ?? '').split('?')[0]), p = url.replace(/^\/assets\//, ''); if (p === url || p.includes('..')) return next();
  const f = [join(root, 'public/assets', p), overlay && join(resolve(overlay), p)].find(x => x && existsSync(x) && statSync(x).isFile()); if (!f) { res.statusCode = 404; return res.end(); } res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res);
}); }, resolveId: id => (id.endsWith('/audio/index.ts') && !existsSync(join(root, 'src/audio/index.ts')) ? '\0silence' : null), load: id => (id === '\0silence' ? 'export const createAudio = () => ({ unlock: async () => {}, update() {}, cue() {}, music() {}, volumes() {}, muted: false, mute() {}, dispose() {} });' : null) }];
const vite = await createServer({ root, server: { port: 5400 + Math.floor(Math.random() * 300), hmr: false, watch: null }, logLevel: 'error', plugins }); await vite.listen(); const base = vite.resolvedUrls.local[0];
const { chromium } = createRequire(import.meta.url)('playwright'), browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--disable-background-timer-throttling', '--disable-renderer-backgrounding'] });
let failed = 0; const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failed++; }, wait = ms => new Promise(r => setTimeout(r, ms));
try {
  const context = await browser.newContext(), pages = [];
  for (let i = 0; i < people; i++) {
    const p = await context.newPage(); p.on('pageerror', e => { failed++; console.log(`[page ${i}] ${(e.stack ?? String(e)).slice(0, 600)}`); });
    await p.goto(`${base}?test&shadow=256${i ? `&room=${await pages[0].evaluate(() => window.duskline.model.lobby.code)}` : ''}`); await p.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: 200000 });
    await p.evaluate(i => {
      const D = window.duskline; D.log = []; D.toasts = []; const toast = D.ui.toast; D.ui.toast = t => { D.toasts.push(t); toast(t); }; let last = performance.now(); const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
      D.timer = setInterval(() => {
        const now = performance.now(), s = D.game.state.ride; if (s) { const r = s.rider, p = D.track.at(r.s + 5 + r.speed * 0.5), d = p.line * 0.75 + (i ? 0.7 : -0.5), e = wrap(Math.atan2(p.x + p.rx * d - r.x, p.z + p.rz * d - r.z) - r.yaw), heat = Math.max(...D.model.hud.roadHeat.slice(0, 26)); D.input.touch({ steer: Math.max(-1, Math.min(1, -e * 3.4)), tuck: r.speed < 5 || (heat < 0.05 && Math.abs(e) < 0.12), brake: false, slide: heat > 0.6 }); }
        D.game.step(now, Math.min(0.1, (now - last) / 1000)); last = now; D.ui.render(D.model);
      }, 16);
      D.see = () => { const st = D.game.state, r = st.ride; return { screen: st.screen, clock: st.clock, phase: st.net.race.phase, host: st.net.isHost, players: [...st.net.players.values()].map(p => p.name), self: st.net.selfId, me: r ? [r.rider.x, r.rider.z, r.rider.s] : null, bots: r ? r.bots.map(b => [b.name, b.state.x, b.state.z]) : [], cars: r ? r.cars.map(c => [c.id, c.x, c.z]) : [], tags: D.model.hud.tags.map(t => t.name), others: D.model.hud.others.map(o => [o.id, o.progress]), at: performance.timeOrigin + performance.now() }; };
    }, i);
    if (!i) { await p.evaluate(() => { window.duskline.game.actions.open('friends'); window.duskline.game.actions.createRoom(); }); }
    await p.waitForFunction(() => window.duskline.model.screen === 'lobby', null, { timeout: 30000 }); pages.push(p); console.log(`rider ${i + 1} is in the lobby`);
  }
  await wait(1500); const lobby = await Promise.all(pages.map(p => p.evaluate(() => window.duskline.see()))); check(lobby.every(l => l.players.length === people), `everybody sees ${people} riders (${lobby.map(l => l.players.join(', ')).join(' | ')})`); check(lobby.filter(l => l.host).length === 1 && lobby[0].host, 'one host, the one who opened the room');
  await pages[1].evaluate(() => window.duskline.game.actions.ready(true)); await wait(500); check(await pages[0].evaluate(() => window.duskline.model.lobby.players.some(p => !p.isSelf && p.status === 'ready')), 'the host sees who is ready');
  await pages[0].evaluate(() => { window.duskline.game.actions.raceSettings({ bots: 4, traffic: 2 }); }); await wait(300); await pages[0].evaluate(() => window.duskline.game.actions.start()); await wait(1500);
  const count = await Promise.all(pages.map(p => p.evaluate(() => window.duskline.see()))); check(count.every(c => c.screen === 'ride' && c.clock < 0), `the countdown runs for everybody (${count.map(c => (c.clock / 1000).toFixed(2)).join(', ')} s)`);
  await wait(4000 + seconds * 1000); const ride = await Promise.all(pages.map(p => p.evaluate(() => window.duskline.see()))); const t = ride.map(r => r.at - r.clock); console.log('clocks', ride.map(r => (r.clock / 1000).toFixed(2)).join(' '), 'positions', ride.map(r => r.me[2].toFixed(0)).join(' '));
  check(Math.max(...t) - Math.min(...t) < 60, `race clocks agree within ${(Math.max(...t) - Math.min(...t)).toFixed(0)} ms`);
  check(ride.every(r => r.bots.length === 4) && ride[0].bots.every((b, i) => b[0] === ride[1].bots[i][0]), 'the same rivals'); const dt = (ride[1].clock - ride[0].clock) / 1000; check(ride[0].bots.every((b, i) => Math.hypot(b[1] - ride[1].bots[i][1], b[2] - ride[1].bots[i][2]) < 1.5 + Math.abs(dt) * 30), 'at the same places');
  check(ride[0].cars.length === ride[1].cars.length || Math.abs(ride[0].cars.length - ride[1].cars.length) === 1, `the same traffic (${ride.map(r => r.cars.length).join(', ')} cars)`);
  const seen = await Promise.all(pages.map(p => p.evaluate(() => { const D = window.duskline, n = D.game.state.net, o = [...n.players.values()].find(x => !x.isSelf), s = n.sample(o.id, performance.now(), {}); return { s: s && s.s, own: D.game.state.ride.rider.s, at: performance.timeOrigin + performance.now() }; }))); console.log('seen', JSON.stringify(seen));
  check(seen.every((x, i) => x.s && Math.abs(x.s - seen[1 - i].own) < 9), 'each sees the other within a few metres of the truth');
  await pages[1].close(); await wait(withServer ? 6500 : 14000); const alone = await pages[0].evaluate(() => ({ n: window.duskline.game.state.net.players.size, toasts: window.duskline.toasts })); check(alone.n === people - 1, `someone who leaves disappears (${alone.toasts.join(' / ')})`);
} catch (e) { failed++; console.log(String(e.stack ?? e).slice(0, 2000)); } finally { await browser.close(); await vite.close(); relay?.kill(); }
console.log(failed ? `${failed} problem(s)` : 'all good'); process.exit(failed ? 1 : 0);
