/** Riding together without any server, headless: two phones with the app, and a friend who has nothing but a browser.
 *    npm run build && node tools/nearby.mjs [--seconds 12] [--finish 1] [--out shots --w 800 --h 360] [--draw 1]
 *  What the app does around the page is done by its own Java parts (Bridge and RoomServer in android/), run by the java on this computer. Only Android itself is made up: the web view, and
 *  finding other phones, see tests/net/bridge.ts. The page has the address it has in the app, so the browser forbids it what it would forbid it there.
 *  Goes through the real screens with real taps and checks what everybody sees. Never more than two pages are open at once, a third coast would be too much for a computer without a
 *  graphics card. --out takes pictures, --draw 1 also draws the coast behind them, which takes a while. */
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { WebSocketServer } from 'ws';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.indexOf(`--${n}`); return i < 0 ? d : args[i + 1]; };
const root = resolve(import.meta.dirname, '..'), dist = resolve(opt('dist', join(root, 'dist'))), out = opt('out', ''), width = +opt('w', 800), height = +opt('h', 360), seconds = +opt('seconds', 12), finish = opt('finish', '') === '1', draw = opt('draw', '') === '1', HOME = 'https://appassets.androidplatform.net/';
if (!existsSync(join(dist, 'index.html'))) { console.error('Run "npm run build" first.'); process.exit(1); } if (out) mkdirSync(out, { recursive: true });
process.chdir(root); process.env.JAVA_SERVER = '1'; const { createStandIn } = await import('../tests/net/bridge.ts');
const { chromium } = createRequire(import.meta.url)('playwright'), browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-gpu-watchdog',
  '--proxy-server=direct://', '--host-resolver-rules=MAP appassets.androidplatform.net ~NOTFOUND'] });               // the address of the app belongs to nobody, and nothing may go looking for it outside
let failed = 0, over = false; const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failed++; }, wait = ms => new Promise(r => setTimeout(r, ms));
const TYPES = { html: 'text/html', js: 'text/javascript', css: 'text/css', json: 'application/json', svg: 'image/svg+xml', woff2: 'font/woff2' }, stands = [], relays = [];

/** Somebody with a page: `phone` = in the app, otherwise in a browser at `at`. */
async function person(name, phone, at) {
  const touch = !!phone, context = await browser.newContext({ viewport: { width, height }, isMobile: touch, hasTouch: touch, ...(touch && { userAgent: 'Mozilla/5.0 (Linux; Android 15; Phone; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/143.0.0.0 Mobile Safari/537.36' }) }), page = await context.newPage();
  await context.addInitScript(n => { if (!localStorage.getItem('duskline.1')) localStorage.setItem('duskline.1', JSON.stringify({ name: n, settings: { quality: 'low' }, light: true, step: 0 })); }, name);
  page.on('pageerror', e => { failed++; console.log(`[${name}] ${(e.stack ?? String(e)).slice(0, 600)}`); }); page.on('console', m => { if (m.type() === 'error' && !over && !/404/.test(m.text())) { failed++; console.log(`[${name}] ${m.text().slice(0, 300)}`); } });
  page.on('requestfailed', r => { if (phone && !over) console.log(`     [${name}] ${r.failure()?.errorText} ${r.url()}`); });
  if (phone) {
    await context.route(`${HOME}**`, r => { const f = join(dist, decodeURIComponent(new URL(r.request().url()).pathname).replace(/\/$/, '/index.html')); if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) return r.fulfill({ status: 404, body: 'Not found.' }); return r.fulfill({ status: 200, contentType: TYPES[f.split('.').at(-1)] ?? 'application/octet-stream', body: readFileSync(f) }); });
    // The web view's end of the channel: a line of its own to the stand-in, as quick as the real one. The browser would refuse the page even that, as it refuses it all plain addresses of other
    // phones: without this permission nothing gets through, which is the very reason for the bridge.
    await context.grantPermissions(['local-network-access'], { origin: new URL(HOME).origin });
    const relay = new WebSocketServer({ port: 0, host: '127.0.0.1' }); relays.push(relay); await new Promise(r => relay.once('listening', r)); relay.on('connection', ws => { phone.port.onmessage = e => ws.send(e.data); ws.on('message', d => phone.port.postMessage(String(d))); ws.on('error', () => {}); });
    await page.addInitScript(at => { window.DusklineNearby = { open() { const c = new MessageChannel(), ws = new WebSocket(`ws://127.0.0.1:${at}`), early = []; c.port1.onmessage = e => (ws.readyState === 1 ? ws.send(e.data) : early.push(e.data)); ws.onopen = () => early.splice(0).forEach(t => ws.send(t)); ws.onmessage = e => c.port1.postMessage(e.data); window.postMessage('duskline-nearby', '*', [c.port2]); } }; }, relay.address().port);
  }
  await page.goto(`${at ?? HOME}${/\?/.test(at ?? '') ? '&' : '?'}test&shadow=256`, { waitUntil: 'commit', timeout: 120000 }); await page.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: 300000 }); const broken = await page.evaluate(() => window.dusklineFailed); if (broken) throw new Error(broken);
  await page.evaluate(i => {
    const D = window.duskline; D.toasts = []; const toast = D.ui.toast; D.ui.toast = t => { D.toasts.push(t); toast(t); }; let last = performance.now(); const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
    D.timer = setInterval(() => {
      const now = performance.now(), s = D.game.state.ride; if (s) { const r = s.rider, p = D.track.at(r.s + 5 + r.speed * 0.5), d = p.line * 0.75 + i, e = wrap(Math.atan2(p.x + p.rx * d - r.x, p.z + p.rz * d - r.z) - r.yaw), heat = Math.max(...D.model.hud.roadHeat.slice(0, 26)); D.input.touch({ steer: Math.max(-1, Math.min(1, -e * 3.4)), tuck: r.speed < 5 || (heat < 0.05 && Math.abs(e) < 0.12), brake: false, slide: heat > 0.6 || (r.crash !== null && Math.floor(now / 300) % 2 === 0) }); }
      D.game.step(now, Math.min(0.1, (now - last) / 1000)); last = now; D.ui.render(D.model);
    }, 16);
    D.still = document.createElement('canvas'); D.still.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;z-index:0'; document.getElementById('view').after(D.still);
    D.draw = async () => { D.size(); D.stage.riders?.settle(); for (let k = 0; k < 3; k++) { D.game.paint(); await D.engine.g.queue.onSubmittedWorkDone(); if (!k) await D.engine.settle(); } const c = await D.engine.capture(); D.still.width = c.w; D.still.height = c.h; D.still.getContext('2d').putImageData(new ImageData(c.data, c.w, c.h), 0, 0); };
    D.see = () => { const st = D.game.state, r = st.ride; return { screen: st.screen, clock: performance.now() - st.net.race.startAt, phase: st.net.race.phase, players: [...st.net.players.values()].map(p => p.name), s: r?.rider.s, done: r?.finished ?? null, at: performance.timeOrigin + performance.now(), lobby: D.model.lobby && { link: D.model.lobby.link, code: D.model.lobby.code }, rooms: D.model.nearby?.rooms.map(q => q.host), order: D.model.results?.rows.filter(q => !q.bot).map(q => `${q.name} ${Math.round(q.timeMs)} ms`) }; };
  }, stands.length * 0.7 - 0.7);
  const says = () => page.evaluate(() => { const v = [...document.querySelectorAll('.dk .view')].find(x => !x.hidden && !x.inert); return v?.innerText.replace(/\s+/g, ' ') ?? ''; });
  const button = t => page.locator('.dk .view:not([inert]) button:visible', { hasText: t }).first(), press = t => (touch ? button(t).tap() : button(t).click());
  const snap = async n => { if (!out) return; if (draw) await page.evaluate(() => window.duskline.draw()); await wait(500); const f = join(out, `${n}-${width}x${height}.png`); writeFileSync(f, await page.screenshot({ timeout: 60000 })); console.log(`     ${f}`); };
  return { name, page, says, press, snap, see: () => page.evaluate(() => window.duskline.see()), until: (fn, ms = 20000) => page.waitForFunction(fn, null, { timeout: ms }) };
}
const phone = address => { const p = createStandIn({ addresses: [address], dist }); stands.push(p); return p; };

try {
  const home = phone('192.168.1.23'), mira = await person('Mira', home); await mira.press('Ride with friends'); await wait(300); check(/Looking around|Nobody yet/.test(await mira.says()), 'the friends screen of the app looks around'); await wait(4200); const empty = await mira.says(); check(/Open a room on this phone/.test(empty) && /Nobody yet/.test(empty), 'and says that nobody is there yet'); await mira.snap('1-friends');
  await mira.press('Open a room on this phone'); await mira.until(() => window.duskline.model.screen === 'lobby'); await wait(600); const { lobby } = await mira.see(), announced = home.wishes.findLast(w => w[0] === 'announce'), port = announced[2], lines = await mira.says();
  check(announced[1] === `192.168.1.23:${port} Mira` && port > 0, `the phone opens a server on port ${port} and announces it as "${announced[1]}"`); check(lobby.link === `http://192.168.1.23:${port}/?room=${lobby.code}` && lines.includes(`http://192.168.1.23:${port}`), `the lobby tells the way in: ${lobby.link}`); await mira.snap('2-lobby');

  const other = phone('192.168.1.30'), teo = await person('Teo', other); await teo.press('Ride with friends'); other.found([`127.0.0.1:${port} Mira`]); await teo.until(() => window.duskline.model.nearby.rooms.length > 0); await wait(400); check(/Mira.*At the start.*1 rider, race at sunset/.test(await teo.says()), 'another phone finds the room'); await teo.snap('3-found');
  await teo.press('Mira'); await teo.until(() => window.duskline.model.screen === 'lobby'); check((await teo.see()).lobby.code === lobby.code, 'one tap, and it is in');
  await wait(1500); const all = [mira, teo], seen = await Promise.all(all.map(p => p.see())); check(seen.every(s => s.players.join() === 'Mira,Teo'), `they see each other (${seen.map(s => s.players.join(' ')).join(' | ')})`); await mira.snap('4-together');

  await mira.press('Start'); await Promise.all(all.map(p => p.until(() => window.duskline.game.state.net.race.phase === 'racing'))); await wait(seconds * 1000); const ride = await Promise.all(all.map(p => p.see())), zero = ride.map(r => r.at - r.clock); check(ride.every(r => r.screen === 'ride'), 'both ride'); check(Math.max(...zero) - Math.min(...zero) < 60, `their race clocks agree within ${(Math.max(...zero) - Math.min(...zero)).toFixed(0)} ms, they are at ${ride.map(r => `${r.s.toFixed(0)} m`).join(', ')}`);
  const truth = await Promise.all(all.map(p => p.page.evaluate(() => { const n = window.duskline.game.state.net; return Object.fromEntries([...n.players.values()].filter(x => !x.isSelf).map(x => [x.name, n.sample(x.id, performance.now(), {})?.s])); }))), now = await Promise.all(all.map(p => p.see())); check(all.every((p, i) => all.every((q, k) => i === k || Math.abs(truth[i][q.name] - now[k].s) < 14)), 'everybody sees the others where they are'); await teo.snap('5-ride');
  if (finish) {
    for (const p of all) await p.until(() => window.duskline.game.state.ride?.finished != null || window.duskline.model.screen === 'results', 420000); await Promise.all(all.map(p => p.until(() => window.duskline.model.screen === 'results' && window.duskline.game.state.net.race.phase === 'results', 60000))); await wait(1500);
    const ends = await Promise.all(all.map(p => p.see())); check(ends.every(e => e.order.length === 2 && e.order.join() === ends[0].order.join()), `both reach the beach and read the same list: ${ends[0].order.join(', ')}`); await mira.snap('6-results');
  }
  await teo.page.close(); await other.again(); await mira.until(() => window.duskline.game.state.net.players.size === 1); check(true, 'whoever closes the app is gone at once');

  const kai = await person('Kai', null, `http://127.0.0.1:${port}/?room=${lobby.code}`); await kai.until(() => window.duskline.game.state.net.players.size === 2, 60000); await wait(500); check((await kai.see()).players.join() === 'Mira,Kai', 'a friend without the app gets the game from the phone, and the link leads into the room'); await kai.snap('7-browser');
  // Whoever has opened the room leaves first. It stays on that phone until the last one is gone.
  await mira.page.evaluate(() => window.duskline.game.actions.quit()); await wait(2500); const left = await kai.see(); check(left.players.join() === 'Kai' && !(await kai.page.evaluate(() => window.duskline.toasts)).some(t => /Connection lost/.test(t)), 'he stays in it when the one who opened it leaves');
  over = true;                                                    // from here on his browser may miss the finer parts of the land, which it is still fetching
  await kai.page.evaluate(() => window.duskline.game.actions.quit()); await wait(2500); check(home.wishes.at(-1)[0] === 'announce' ? home.wishes.at(-1)[2] === 0 : home.wishes.some(w => w[0] === 'announce' && w[2] === 0), 'and when the last one leaves, the phone closes its server');
} catch (e) { failed++; console.log(String(e.stack ?? e).slice(0, 2000)); } finally { await browser.close(); await Promise.all(stands.map(s => s.stop())); for (const r of relays) r.close(); }
console.log(failed ? `${failed} problem(s)` : 'all good'); process.exit(failed ? 1 : 0);
