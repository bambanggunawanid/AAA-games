/** Two riders in one room, headless: does everybody see everybody, start together and get the same rivals and cars?
 *    node tools/together.mjs [--server 1 | --at http://localhost:8787] [--seconds 20] [--fight aliens|rockets] [--fall 1]
 *    --server 1 plays through server/index.mjs, --at in the finished game wherever it is served, otherwise between tabs;
 *    --fight also shoots: at an alien that both have to see struck, or at the other rider; --fall sends the second rider into a car, and his body has to fall alike on both screens
 *  Runs in real time because the network does; nothing is drawn. */
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.indexOf(`--${n}`); return i < 0 ? d : args[i + 1]; };
const root = resolve(import.meta.dirname, '..'), overlay = opt('overlay', ''), seconds = +opt('seconds', 20), withServer = opt('server', '') !== '', people = +opt('people', 2), fight = opt('fight', ''), fall = opt('fall', '') !== '';
const relay = withServer ? spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, PORT: '8787' }, stdio: ['ignore', 'pipe', 'pipe'] }) : null; relay?.stderr.on('data', d => console.log(`[server] ${d}`.trim()));
const plugins = [{ name: 'stand-ins', enforce: 'pre', configureServer(s) { s.middlewares.use((req, res, next) => {
  const url = decodeURIComponent((req.url ?? '').split('?')[0]), p = url.replace(/^\/assets\//, ''); if (p === url || p.includes('..')) return next();
  const f = [join(root, 'public/assets', p), overlay && join(resolve(overlay), p)].find(x => x && existsSync(x) && statSync(x).isFile()); if (!f) { res.statusCode = 404; return res.end(); } res.setHeader('content-length', statSync(f).size); createReadStream(f).pipe(res);
}); }, resolveId: id => (id.endsWith('/audio/index.ts') && !existsSync(join(root, 'src/audio/index.ts')) ? '\0silence' : null), load: id => (id === '\0silence' ? 'export const createAudio = () => ({ unlock: async () => {}, update() {}, cue() {}, music() {}, volumes() {}, muted: false, mute() {}, dispose() {} });' : null) }];
const at = opt('at', ''), vite = at ? null : await createServer({ root, server: { port: 5400 + Math.floor(Math.random() * 300), hmr: false, watch: null }, logLevel: 'error', plugins }); await vite?.listen(); const base = at || vite.resolvedUrls.local[0];
const { chromium } = createRequire(import.meta.url)('playwright'), browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--disable-background-timer-throttling', '--disable-renderer-backgrounding'] });
let failed = 0; const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failed++; }, wait = ms => new Promise(r => setTimeout(r, ms));
try {
  const context = await browser.newContext(), pages = []; await context.addInitScript(() => localStorage.setItem('duskline.1', JSON.stringify({ settings: { quality: 'low' }, light: true, step: 0 })));          // two copies of the whole coast share one software renderer
  for (let i = 0; i < people; i++) {
    const p = await context.newPage(); p.on('pageerror', e => { failed++; console.log(`[page ${i}] ${(e.stack ?? String(e)).slice(0, 600)}`); });
    await p.goto(`${base}?test&shadow=256${i ? `&room=${await pages[0].evaluate(() => window.duskline.model.lobby.code)}` : ''}`); await p.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: 200000 });
    await p.evaluate(i => {
      const D = window.duskline; D.log = []; D.toasts = []; D.events = []; const was = D.stage.happened; D.stage.happened = e => { D.events.push({ ...e, clock: D.game.state.clock }); was(e); }; const toast = D.ui.toast; D.ui.toast = t => { D.toasts.push(t); toast(t); }; let last = performance.now(); const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
      D.timer = setInterval(() => {
        const now = performance.now(), s = D.game.state.ride; if (s) { const r = s.rider, p = D.track.at(r.s + 5 + r.speed * 0.5), d = D.lane ?? p.line * 0.75 + (i ? 0.7 : -0.5), e = wrap(Math.atan2(p.x + p.rx * d - r.x, p.z + p.rz * d - r.z) - r.yaw), heat = Math.max(...D.model.hud.roadHeat.slice(0, 26)); D.input.touch({ steer: Math.max(-1, Math.min(1, -e * 3.4)), tuck: r.speed < 5 || (heat < 0.05 && Math.abs(e) < 0.12), brake: false, slide: heat > 0.6 }); }
        D.game.step(now, Math.min(0.1, (now - last) / 1000)); last = now; D.ui.render(D.model);
        if (s) { const id = i ? 'me' : [...D.game.state.net.players.values()].find(p => !p.isSelf)?.id, b = id && s.fallen(id); if (b) (D.lay ??= []).push([D.game.state.clock, ...b.fall.mid, b.fall.high]); }
      }, 16);
      D.see = () => { const st = D.game.state, r = st.ride; return { screen: st.screen, clock: r && st.net.race.phase !== 'lobby' ? performance.now() - st.net.race.startAt : st.clock, phase: st.net.race.phase, host: st.net.isHost, players: [...st.net.players.values()].map(p => p.name), self: st.net.selfId, me: r ? [r.rider.x, r.rider.z, r.rider.s] : null, bots: r ? r.bots.map(b => [b.name, b.state.x, b.state.z]) : [], cars: r ? r.cars.map(c => [c.id, c.x, c.z]) : [], tags: D.model.hud.tags.map(t => t.name), others: D.model.hud.others.map(o => [o.id, o.progress]), at: performance.timeOrigin + performance.now() }; };
    }, i);
    if (!i) { await p.evaluate(() => { window.duskline.game.actions.open('friends'); window.duskline.game.actions.createRoom(); }); }
    await p.waitForFunction(() => window.duskline.model.screen === 'lobby', null, { timeout: 30000 }); pages.push(p); console.log(`rider ${i + 1} is in the lobby`);
  }
  await wait(1500); const lobby = await Promise.all(pages.map(p => p.evaluate(() => window.duskline.see()))); check(lobby.every(l => l.players.length === people), `everybody sees ${people} riders (${lobby.map(l => l.players.join(', ')).join(' | ')})`); check(lobby.filter(l => l.host).length === 1 && lobby[0].host, 'one host, the one who opened the room');
  await pages[1].evaluate(() => window.duskline.game.actions.ready(true)); await wait(500); check(await pages[0].evaluate(() => window.duskline.model.lobby.players.some(p => !p.isSelf && p.status === 'ready')), 'the host sees who is ready');
  await pages[0].evaluate(() => { window.duskline.game.actions.raceSettings({ bots: 4, traffic: 2 }); }); if (fight) await pages[0].evaluate(f => window.duskline.game.actions.raceSettings(f === 'aliens' ? { mode: 1 } : { rockets: true, skills: true }), fight); await wait(300); await pages[0].evaluate(() => window.duskline.game.actions.start()); await wait(1500);
  const count = await Promise.all(pages.map(p => p.evaluate(() => window.duskline.see()))); check(count.every(c => c.screen === 'ride' && c.clock < 0), `the countdown runs for everybody (${count.map(c => (c.clock / 1000).toFixed(2)).join(', ')} s)`);
  await wait(4000 + seconds * 1000); const ride = await Promise.all(pages.map(p => p.evaluate(() => window.duskline.see()))); const t = ride.map(r => r.at - r.clock); console.log('clocks', ride.map(r => (r.clock / 1000).toFixed(2)).join(' '), 'positions', ride.map(r => r.me[2].toFixed(0)).join(' '));
  check(Math.max(...t) - Math.min(...t) < 60, `race clocks agree within ${(Math.max(...t) - Math.min(...t)).toFixed(0)} ms`);
  check(ride.every(r => r.bots.length === 4) && ride[0].bots.every((b, i) => b[0] === ride[1].bots[i][0]), 'the same rivals'); const dt = (ride[1].clock - ride[0].clock) / 1000; check(ride[0].bots.every((b, i) => Math.hypot(b[1] - ride[1].bots[i][1], b[2] - ride[1].bots[i][2]) < 1.5 + Math.abs(dt) * 30), 'at the same places');
  check(ride[0].cars.length === ride[1].cars.length || Math.abs(ride[0].cars.length - ride[1].cars.length) === 1, `the same traffic (${ride.map(r => r.cars.length).join(', ')} cars)`);
  const seen = await Promise.all(pages.map(p => p.evaluate(() => { const D = window.duskline, n = D.game.state.net, o = [...n.players.values()].find(x => !x.isSelf), s = n.sample(o.id, performance.now(), {}); return { s: s && s.s, own: D.game.state.ride.rider.s, at: performance.timeOrigin + performance.now() }; }))); console.log('seen', JSON.stringify(seen));
  check(seen.every((x, i) => x.s && Math.abs(x.s - seen[1 - i].own) < 9), 'each sees the other within a few metres of the truth');
  if (fall) {
    // the second rider is put into the lane of a car, a second and a half before it comes; from then on everything is the network and the bodies
    const meets = await pages[1].evaluate(() => {
      const D = window.duskline, r = D.game.state.ride, c = {}, now = D.game.state.clock; let best = null;
      for (let k = 0; k < r.traffic.count; k++) for (let ms = now + 3000; ms < now + 25000; ms += 50) { const s = r.traffic.where(k, ms); if (s > r.rider.s + 60 && s < 4100 && (!best || ms < best.ms) && r.traffic.pose(k, ms, c)) best = { k, ms, s, d: c.d, kind: c.kind }; } if (!best) return null;
      const v = 15, go = setInterval(() => { const left = best.ms - D.game.state.clock; if (left > 1500) return; clearInterval(go); D.lay = []; D.lane = best.d; r.put(best.s - 2.6 - v * left / 1000, best.d, v); }, 5); return { ...best, now };
    }); if (!meets) throw new Error('no car comes'); await pages[0].evaluate(() => { window.duskline.lay = []; }); await wait(meets.ms - meets.now + 6500);
    const [there, here] = await Promise.all([pages[1], pages[0]].map(p => p.evaluate(() => ({ lay: window.duskline.lay ?? [], down: !!window.duskline.game.state.ride.rider.crash, events: window.duskline.events.filter(e => e.type === 'thrown' || e.type === 'crash').map(e => `${e.type} ${e.id ?? e.cause}`) }))));
    const top = l => Math.max(0, ...l.map(q => q[4])), far = l => (l.length ? Math.hypot(l.at(-1)[1] - l[0][1], l.at(-1)[3] - l[0][3]) : 0); console.log('a', meets.kind, 'at', (meets.ms / 1000).toFixed(1), 's;', [there, here].map(p => `${p.lay.length} pictures of the fall, ${top(p.lay).toFixed(1)} m high, ${far(p.lay).toFixed(1)} m far, ${p.events.join(', ')}`).join(' | '));
    check(there.lay.length > 20 && top(there.lay) > 1.5, 'the car throws him'); check(here.lay.length > 20, 'the other one sees him fall'); check(here.lay.length > 20 && Math.abs(here.lay[0][0] - there.lay[0][0]) < 450, `within ${here.lay.length ? (here.lay[0][0] - there.lay[0][0]).toFixed(0) : '?'} ms`);
    // where he is at the same moment of the race, on the way and at the end
    const off = here.lay.map(q => { const k = there.lay.findIndex(p => p[0] >= q[0]); if (k < 1) return null; const a = there.lay[k - 1], b = there.lay[k], f = (q[0] - a[0]) / (b[0] - a[0] || 1); return [q[0], Math.hypot(...[1, 2, 3].map(c => a[c] + (b[c] - a[c]) * f - q[c]))]; }).filter(Boolean), late = off.filter(q => q[0] > here.lay[0][0] + 700).map(q => q[1]);
    check(late.length > 5 && Math.max(...late) < 3, `from 0.7 s after that on he is where he says he is, ${late.length ? Math.max(...late).toFixed(2) : '?'} m off at most`); const last = there.lay.at(-1), end = here.lay.at(-1); check(!!last && !!end && Math.hypot(last[1] - end[1], last[3] - end[3]) < 1, `and lies there, ${last && end ? Math.hypot(last[1] - end[1], last[3] - end[3]).toFixed(2) : '?'} m off`);
    await pages[1].evaluate(() => { window.duskline.lane = undefined; });
  }
  if (fight) {
    const ask = f => Promise.all(pages.map(p => p.evaluate(f))), arena = await ask(() => { const D = window.duskline, s = D.game.state.ride, a = s.arena; return { mode: D.game.state.net.race.settings.mode, who: s.bots.map(b => `${b.name} ${b.who} ${b.hp}/${b.maxHp}`), at: s.rider.s, crates: a.crates.map(c => ({ s: c.s, is: `${c.kind} ${c.x.toFixed(1)} ${c.z.toFixed(1)}` })), hud: !!D.model.hud.fight }; });
    console.log('field', arena[0].who.join(', ')); check(JSON.stringify(arena[0].who) === JSON.stringify(arena[1].who), 'the same field with the same strength'); // each sees from 15 m behind to 220 m ahead, except what was taken: what one sees in the stretch in view of both, the other sees at the same place, or it is gone for one of them
    const from = Math.max(arena[0].at, arena[1].at) + 5, to = Math.min(arena[0].at, arena[1].at) + 210, [mine, theirs] = arena.map(a => a.crates.filter(c => c.s > from && c.s < to).map(c => c.is)); check(mine.length === theirs.length && mine.every(c => theirs.includes(c)), `crates lie at the same places (${mine.length} in view of both)`); check(arena.every(a => a.hud), 'both see the fight display');
    if (fight === 'aliens') {
      await pages[1].evaluate(() => { const D = window.duskline, n = D.game.state.net; n.knock({ bot: 1, t: Math.round(D.game.state.clock - 50), hits: 1 }); }); await wait(2500);
      const hp = await ask(() => { const D = window.duskline, b = D.game.state.ride.bots[1]; return { hp: b.hp, x: b.state.x, z: b.state.z, clock: D.game.state.clock, knocks: D.game.state.net.race.knocks.length }; }); console.log('struck', JSON.stringify(hp)); check(hp.every(h => h.hp === 2), 'an alien that one rider hit has lost a point for both'); check(Math.hypot(hp[0].x - hp[1].x, hp[0].z - hp[1].z) < 3 + Math.abs(hp[0].clock - hp[1].clock) / 1000 * 30, 'and tumbles at the same place');
    } else {
      await pages[0].evaluate(() => { const D = window.duskline, n = D.game.state.net, other = [...n.players.values()].find(p => !p.isSelf).id; n.act({ kind: 2, t: Math.round(D.game.state.clock), target: other, a: 900, b: 1 }); }); await wait(2600);
      const felt = await pages[1].evaluate(() => window.duskline.events.filter(e => ['fire', 'hurt', 'blocked', 'crash', 'blast'].includes(e.type)).map(e => e.type)); console.log('the target', felt.join(', ')); check(felt.includes('fire'), 'the other rider sees the rocket coming'); check(felt.includes('hurt') || felt.includes('blocked') || felt.includes('blast'), 'and it arrives');
    }
  }
  await pages[1].close(); await wait(withServer || at ? 6500 : 14000); const alone = await pages[0].evaluate(() => ({ n: window.duskline.game.state.net.players.size, toasts: window.duskline.toasts })); check(alone.n === people - 1, `someone who leaves disappears (${alone.toasts.join(' / ')})`);
} catch (e) { failed++; console.log(String(e.stack ?? e).slice(0, 2000)); } finally { await browser.close(); await vite?.close(); relay?.kill(); }
console.log(failed ? `${failed} problem(s)` : 'all good'); process.exit(failed ? 1 : 0);
