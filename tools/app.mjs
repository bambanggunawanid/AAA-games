/** Plays the packed game the way the Android app does, without a phone: the files of dist-android/assets under the app's own address, handed out by the very rules of Site.java,
 *  a stand-in for App.java that writes down what the page asks of the phone, the user agent of a web view, a touch screen and several fingers.
 *    npm run android:game && node tools/app.mjs [--w 800] [--h 360] [--cut 40] [--out shots/app] [--draw 1 (also pictures of title and ride, slow)]
 *    --browser 1: the same pack as a page in a phone's browser, without the app: the first touch starts the sound, an upright phone gets a sign
 *  Needs a JDK. Every line says what was checked; the exit code is 1 if something is wrong. */
import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i < 0 ? d : args[i + 1]; };
const root = resolve(import.meta.dirname, '..'), assets = join(root, 'dist-android/assets'), w = +opt('w', 800), h = +opt('h', 360), cut = +opt('cut', 40), out = opt('out', 'shots/app'), draw = opt('draw', '') !== '', plain = opt('browser', '') !== '', HOME = 'https://appassets.androidplatform.net/';
if (!existsSync(join(assets, 'www/index.html'))) { console.error('Run "npm run android:game" first.'); process.exit(1); }
mkdirSync(out, { recursive: true }); let failed = 0; const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failed++; return ok; };

/* the rules of the app, asked line by line */
const classes = mkdtempSync(join(tmpdir(), 'duskline-app-')), src = 'java/id/bambanggunawan/duskline'; execFileSync('javac', ['--release', '17', '-encoding', 'UTF-8', '-d', classes, join(root, 'android/app/src/main', src, 'Site.java'), join(root, 'tests/android/SiteTest.java')], { stdio: 'pipe' });
const site = spawn('java', ['-cp', classes, 'id.bambanggunawan.duskline.SiteTest', 'answer'], { stdio: ['pipe', 'pipe', 'ignore'] }), lines = createInterface({ input: site.stdout }), asked = []; lines.on('line', l => asked.shift()(l.split('\t').map(x => (x === 'null' ? null : x)))); const rule = url => new Promise(ok => { asked.push(ok); site.stdin.write(`${url}\n`); });

const { chromium } = createRequire(import.meta.url)('playwright'), browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', `--autoplay-policy=${plain ? 'document-user-activation-required' : 'no-user-gesture-required'}`] });
const context = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1, isMobile: true, hasTouch: true, userAgent: 'Mozilla/5.0 (Linux; Android 14; Pixel 8 Build/UQ1A.240105.004; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/143.0.7499.34 Mobile Safari/537.36' });
const got = new Map(), missing = [], outside = [];
await context.route('**/*', async r => {
  const url = r.request().url(); if (/^(blob|data):/.test(url)) return r.continue(); if (!url.startsWith(HOME)) { outside.push(url); return r.abort(); }
  const [file, type, letters] = r.request().method() === 'GET' ? await rule(url) : [null], at = file && join(assets, file); if (!at || !existsSync(at)) { missing.push(`${r.request().method()} ${url}`); return r.fulfill({ status: 404, contentType: 'text/plain; charset=utf-8', body: 'Not found.\n' }); }
  const body = readFileSync(at); got.set(file, body.length); return r.fulfill({ status: 200, headers: { 'content-type': type + (letters ? `; charset=${letters}` : ''), 'cache-control': 'no-cache' }, body });
});
await context.routeWebSocket(/.*/, s => { outside.push(s.url()); s.close(); });
await context.addInitScript(() => { const A = window.AudioContext; window.AudioContext = class extends A { constructor(...a) { super(...a); window.heard = this; } }; });
if (!plain) await context.addInitScript(cut => {
  const said = [], bytes = []; let clip = null;
  Object.assign(window, { said, bytes, DusklineApp: {
    version: () => '0.1.0 (1)', ready: () => said.push('ready'), edges: () => `${cut}.0,0.0,0.0,0.0`, screen: n => said.push(`screen ${n}`), frames: n => said.push(`frames ${n}`), buzz: (ms, s) => said.push(`buzz ${ms} ${s}`), share: t => said.push(`share ${t}`), store: () => said.push('store'),
    clipOpen: (n, t) => { clip = [n, t]; bytes.length = 0; return true; }, clipPart: b => { for (const c of atob(b)) bytes.push(c.charCodeAt(0)); return true; }, clipDone: () => { said.push(`clip ${clip}`); setTimeout(() => window.dusklineClip(true), 20); },
  } });
}, cut);
const page = await context.newPage(), errors = []; page.on('pageerror', e => errors.push(String(e.stack ?? e))); page.on('console', m => { if (m.type() === 'error' && !/404 \(Not Found\)|ERR_FAILED|WebSocket/.test(m.text())) errors.push(m.text()); });
const said = () => page.evaluate(() => said.splice(0)), view = () => page.evaluate(() => document.querySelector('.dk').dataset.view), wait = ms => page.waitForTimeout(ms), touch = await context.newCDPSession(page), finger = (type, ...points) => touch.send('Input.dispatchTouchEvent', { type, touchPoints: points.map(([id, x, y]) => ({ id, x, y })) });
const tap = async word => { const b = await page.evaluate(t => { const e = [...document.querySelectorAll('.dk button')].find(x => x.offsetParent && !x.closest('[inert]') && x.textContent.trim().startsWith(t)), r = e?.getBoundingClientRect(); return r && [r.x + Math.min(20, r.width / 2), r.y + r.height / 2]; }, word); if (!b) throw new Error(`no button "${word}"`); await finger('touchStart', [1, ...b]); await wait(40); await finger('touchEnd'); await wait(350); };
try {
  const t0 = Date.now(); await page.goto(`${HOME}?test&shadow=256`); await page.waitForFunction(() => window.duskline || window.dusklineFailed, null, { timeout: 240000 }); const bad = await page.evaluate(() => window.dusklineFailed); if (bad) throw new Error(bad); console.log(`loaded in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  await page.evaluate(() => { const D = window.duskline; let now = performance.now(); D.pump = s => { for (let i = 0; i < Math.round(s * 60); i++) { now += 1000 / 60; D.game.step(now, 1 / 60); } D.ui.render(D.model); }; D.pump(0.5); });
  if (plain) {
    check(await page.evaluate(() => !window.heard && !duskline.model.app && !document.querySelector('.dk .turn').offsetParent), 'a page in a browser: silent before the first touch, no sign while it lies on its side');
    await finger('touchStart', [1, w * 0.7, h * 0.2]); await wait(60); await finger('touchEnd'); await wait(1500); check(await page.evaluate(() => window.heard?.state) === 'running', 'the first touch starts the sound');
    await page.evaluate(() => { duskline.game.actions.ride(0, 0); duskline.pump(5); }); await page.setViewportSize({ width: h, height: w }); await wait(300); await page.evaluate(() => { duskline.pump(0.1); duskline.pump(0.1); }); check(await page.evaluate(() => !!document.querySelector('.dk .turn').offsetParent) && await view() === 'paused', 'held upright it asks to be turned, and the ride waits'); writeFileSync(join(out, 'upright.png'), await page.screenshot());
    await tap('Stay upright'); await page.evaluate(() => duskline.pump(0.1)); check(await page.evaluate(() => !document.querySelector('.dk .turn').offsetParent), 'whoever likes it upright keeps it so'); check(errors.length === 0, `no errors ${errors.slice(0, 2).join(' | ').slice(0, 600)}`); throw null;
  }
  const facts = await page.evaluate(() => ({ secure: isSecureContext, lite: duskline.engine.quality.lite, gl: !!duskline.engine.g, app: duskline.model.app, touch: duskline.model.touch, cut: getComputedStyle(document.documentElement).getPropertyValue('--cut-l'), textures: duskline.engine.stats().match(/textures (\d+) MB/)?.[1] }));
  check(facts.secure && facts.app && facts.touch && facts.lite, `a secure page inside the app, drawn the light way, with touch controls (${JSON.stringify(facts)})`); await wait(400); let s = await said();
  check(s.includes('ready') && s.indexOf('screen loading') === 0 && s.at(-1) === 'screen title' && s.includes('frames 60'), `the phone hears about it: ${s.join(', ')}`); check(await page.evaluate(() => document.querySelector('.menu .item').getBoundingClientRect().left) >= cut, 'the menu keeps clear of the camera');

  /* back button */
  check(await page.evaluate(() => dusklineBack()) === false, 'back at the title leaves the app'); await tap('Settings'); check(await view() === 'settings', 'a finger opens the settings'); await page.evaluate(() => duskline.pump(0.1)); check(await page.evaluate(() => dusklineBack()) && await (async () => { await page.evaluate(() => duskline.pump(0.1)); await wait(250); return view(); })() === 'title', 'back returns to the title');
  check(await page.evaluate(() => document.querySelector('.dk').dataset.input) === 'touch', 'and the interface still speaks to fingers, not to keys');

  /* riding with several fingers */
  await tap('Ride'); check(await view() === 'choose', 'Ride asks what to ride'); await tap('Race'); await page.evaluate(() => duskline.pump(6)); check(await view() === 'ride', 'the race runs'); s = await said(); check(s.includes('screen ride'), 'the phone stays awake while riding');
  const ring = await page.evaluate(() => Object.fromEntries([...document.querySelectorAll('.ring')].filter(r => r.offsetParent).map(r => { const b = r.getBoundingClientRect(); return [r.classList[1], [b.x + b.width / 2, b.y + b.height / 2]]; }))), now = () => page.evaluate(() => { duskline.pump(1 / 60); return { ...duskline.input.controls }; }), soon = async test => { let c = await now(); for (let i = 0; i < 40 && !test(c); i++) { await wait(50); c = await now(); } return c; };          // a busy machine hands moves over late
  const left = [w * 0.16, h * 0.72]; await finger('touchStart', [1, ...left]); await finger('touchMove', [1, left[0] + 40, left[1]]); const one = await soon(c => c.steer > 0.4); check(one.steer > 0.4 && !one.tuck, `the left thumb steers (${one.steer.toFixed(2)})`);
  await finger('touchStart', [1, left[0] + 40, left[1]], [2, ...ring.tuck]); const two = await soon(c => c.tuck); check(two.steer > 0.4 && two.tuck, 'and the right one tucks at the same time'); await finger('touchMove', [1, left[0] - 40, left[1]], [2, ...ring.slide]); const roll = await soon(c => c.slide && c.steer < 0); check(roll.steer < -0.4 && roll.slide && !roll.tuck, 'both move on together, tuck rolls over into slide');
  await finger('touchStart', [1, left[0] - 40, left[1]], [2, ...ring.slide], [3, ...ring.brake]); const three = await soon(c => c.brake); check(three.steer < -0.4 && three.slide && three.brake, 'a third finger brakes as well'); await finger('touchEnd'); const none = await soon(c => !c.slide && !c.steer); check(none.steer === 0 && !none.slide && !none.brake, 'letting go lets go of everything');
  check(await page.evaluate(() => visualViewport.scale === 1 && scrollX === 0 && scrollY === 0 && getSelection().isCollapsed), 'nothing has zoomed, scrolled or been selected'); const menu = await page.evaluate(() => { const e = new MouseEvent('contextmenu', { bubbles: true, cancelable: true }); document.elementFromPoint(innerWidth * 0.2, innerHeight * 0.7).dispatchEvent(e); return e.defaultPrevented; }); check(menu, 'a long press shows no menu');
  await finger('touchStart', [1, w * 0.4, h * 0.3], [2, w * 0.6, h * 0.3]); for (let i = 1; i < 9; i++) await finger('touchMove', [1, w * (0.4 - i * 0.03), h * 0.3], [2, w * (0.6 + i * 0.03), h * 0.3]); await finger('touchEnd'); check(await page.evaluate(() => visualViewport.scale) === 1, 'two fingers that move apart do not zoom');

  /* the phone answers */
  await page.evaluate(() => { said.length = 0; duskline.input.touch({ steer: 0.1 }); duskline.pump(0.05); duskline.input.rumble(1, 0.8, 420); duskline.input.rumble(0.35, 0.5, 90); }); s = await said(); check(s.join() === 'buzz 420 255,buzz 90 89', `a crash and a cone are felt (${s.join(', ')})`);
  await page.evaluate(() => { duskline.game.actions.settings({ buzz: false }); said.length = 0; duskline.input.rumble(1, 1, 100); duskline.game.actions.settings({ buzz: true, smooth: 120 }); duskline.pump(0.05); }); s = await said(); check(s.join() === 'frames 120', 'not when vibration is off; and another aim is passed on');
  check(await page.evaluate(() => dusklineBack()) && await (async () => { await page.evaluate(() => duskline.pump(0.1)); return view(); })() === 'paused', 'back pauses the ride'); s = await said(); check(s.includes('screen paused'), 'and the phone may sleep again'); await tap('Ride on'); await page.evaluate(() => duskline.pump(0.1)); check(await view() === 'ride', 'on it goes');
  await page.evaluate(() => { Object.defineProperty(document, 'hidden', { value: true, configurable: true }); document.dispatchEvent(new Event('visibilitychange')); duskline.pump(0.1); delete document.hidden; document.dispatchEvent(new Event('visibilitychange')); }); check(await view() === 'paused', 'a ride alone waits while the app is away');
  const clip = await page.evaluate(async () => { const { host } = duskline, b = new Uint8Array(1e6 + 7); for (let i = 0; i < b.length; i++) b[i] = i * 7919 >> 3; const r = await host.save('duskline-test.mp4', new Blob([b], { type: 'video/mp4;codecs=x' })); return { r, same: bytes.length === b.length && b.every((x, i) => x === bytes[i]), said: said.splice(0).filter(x => /clip/.test(x)) }; }); check(clip.r.ok && clip.same, `a clip arrives whole (${clip.r.text}, ${clip.said})`);
  const sound = await page.evaluate(async () => { for (let i = 0; i < 100 && !duskline.audio.stream(); i++) await new Promise(r => setTimeout(r, 100)); const t = duskline.audio.stream(); return t ? t.getAudioTracks().length : 0; }); check(sound > 0, 'sound runs without a touch');

  /* the rest of the land, the other riders */
  await page.evaluate(() => duskline.engine.enrich()); await page.evaluate(() => { const D = duskline; D.game.actions.quit(); D.pump(0.2); });
  const list = JSON.parse(readFileSync(join(assets, 'www/assets/manifest.json'), 'utf8')), never = Object.keys(list).filter(f => !got.has(`www/assets/${f}`)); check(missing.every(m => /\/times/.test(m)), `nothing is missing (${[...new Set(missing)].join(', ') || 'no 404'})`); check(never.every(f => /worklet\.js|audio\//.test(f)), `nothing is packed for nothing (never asked for: ${never.join(', ') || 'none'})`); check(outside.length === 0, `nothing leaves the app (${[...new Set(outside)].slice(0, 3).join(', ') || 'no request'})`);
  if (draw) for (const name of ['title', 'ride']) { if (name === 'ride') { await page.evaluate(() => { duskline.game.actions.ride(0, 0); duskline.pump(14); }); } const p = await page.evaluate(async () => { const D = duskline; D.size(); for (let i = 0; i < 3; i++) { D.pump(1 / 60); D.game.paint(); await D.engine.g.queue.onSubmittedWorkDone(); if (!i) await D.engine.settle(); } const c = await D.engine.capture(), o = document.createElement('canvas'); document.getElementById('still')?.remove(); o.id = 'still'; o.width = c.w; o.height = c.h; o.style.cssText = 'position:fixed;inset:0;width:100%;height:100%'; o.getContext('2d').putImageData(new ImageData(c.data, c.w, c.h), 0, 0); document.getElementById('view').after(o); return 1; }); await wait(700); writeFileSync(join(out, `${name}.png`), await page.screenshot()); }
  const again = page.waitForNavigation({ waitUntil: 'commit', timeout: 15000 }).then(() => true, () => false); await page.evaluate(() => { const a = duskline.game.actions; a.open('settings'); a.settings({ quality: 'medium' }); a.open('title'); }); check(await again, 'another way of drawing: the game starts again by itself once the title is back');
  check(errors.length === 0, `no errors${errors.length ? `: ${errors.slice(0, 3).join(' | ').slice(0, 900)}` : ''}`);
} catch (e) { if (e) failed++; if (e) console.log(String(e.stack ?? e).slice(0, 2000), errors.slice(0, 3)); } finally { await browser.close(); site.kill(); rmSync(classes, { recursive: true, force: true }); }
console.log(failed ? `${failed} problem(s)` : 'all good'); process.exit(failed ? 1 : 0);
