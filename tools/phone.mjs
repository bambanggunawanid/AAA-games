/** Looks at every screen of the interface the way phones show it: sideways, with fingers, with a camera cut into one edge.
 *    node tools/phone.mjs [part of a name ...] [--out shots/phone] [--port 5810] [--sizes 640x360,800x360,915x412,1280x800] [--cut left,right,none] [--quiet 1]
 *  It measures what a person would trip over (letters below 13 px, things to press below 44 px, words cut off, hidden by the camera or by the thumbs, or on top of each other,
 *  lists that go on without a word about it), prints it and saves a picture of every screen. The screens are those of src/ui/demo.html, over a painted picture.
 *  With a size that is higher than wide the phone is held upright by somebody who has already answered the sign that asks to turn it. */
import { mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const args = process.argv.slice(2), opt = (n, d) => { const i = args.lastIndexOf(`--${n}`); return i < 0 ? d : args.splice(i, 2)[1]; };
const root = resolve(import.meta.dirname, '..'), out = opt('out', 'shots/phone'), port = +opt('port', 5810), quiet = opt('quiet', '') !== '', sizes = opt('sizes', '640x360,800x360,915x412,1280x800').split(',').map(s => s.split('x').map(Number)), cuts = opt('cut', 'left,right').split(',');
const FIGHT = 'touch&still&alien&ammo=4&drone=.5&fuel=.4&lock=.6&hint=Tap%20rocket%20when%20the%20mark%20is%20full';
/** Name, address, and what to do before looking. */
const SCREENS = {
  loading: ['screen=loading&p=.6'], unsupported: ['screen=unsupported'], 'unsupported-app': ['screen=unsupported&app'], title: ['screen=title'], 'title-alone': ['screen=title&note'], 'title-news': ['screen=title', p => says(p, 'The memory was full: a part of the land is missing. Settings, Picture brings it back.')], choose: ['screen=title', p => press(p, 'Ride')], 'choose-alien': ['screen=title&open&who=7', p => press(p, 'Ride')],
  rider: ['screen=rider'], 'rider-end': ['screen=rider', p => down(p)], 'rider-jets': ['screen=rider&who=5&gear=2&open'], 'rider-alien': ['screen=rider&who=6&open'], settings: ['screen=settings&lite&app'], 'settings-end': ['screen=settings&lite&app', p => down(p)], 'settings-full': ['screen=settings'],
  'rider-writing': ['screen=rider', p => write(p)], 'friends-writing': ['screen=friends', p => write(p)], friends: ['screen=friends&rooms=8'], 'friends-none': ['screen=friends&norooms'], 'friends-alone': ['screen=friends&note'], lobby: ['screen=lobby&riders=3'], 'lobby-full': ['screen=lobby&riders=16&everybody'], 'lobby-alien': ['screen=lobby&riders=5&alien&open'], 'lobby-guest': ['screen=lobby&riders=6&guest'], 'lobby-riding': ['screen=lobby&riders=4&riding'],
  // inside the app, with the rooms of phones on the same Wi-Fi
  nearby: ['screen=friends&app&nearby&near=2&rooms=8'], 'nearby-server': ['screen=friends&app&nearby=ride.example.com&near=3&rooms=8'], 'nearby-alone': ['screen=friends&app&nearby&alone&norooms'], 'nearby-nowifi': ['screen=friends&app&nearby&nowifi&alone&norooms'], 'nearby-writing': ['screen=friends&app&nearby', p => write(p)],
  'nearby-lobby': ['screen=lobby&app&nearby&riders=4'], 'nearby-lobby-alone': ['screen=lobby&app&nearby&alone&riders=1'], 'nearby-lobby-nowifi': ['screen=lobby&app&nearby&nowifi&alone&riders=1'], 'nearby-lobby-guest': ['screen=lobby&app&nearby&away&riders=6&guest'], 'settings-webgl': ['screen=settings&lite&plain&app'],
  ride: ['screen=ride&touch&still&fight&hint=Tuck%20on%20the%20straight'], 'ride-plain': ['screen=ride&touch&still&fight&noskill&kmh'], 'ride-night': ['screen=ride&touch&still&fight&night&ammo=2&hint'], fight: [`screen=ride&${FIGHT}`], 'fight-warn': [`screen=ride&${FIGHT}&warn&hurt=.6`], 'fight-flash': [`screen=ride&${FIGHT}`, p => p.evaluate(() => { demo.ui.flash('Past Sun-bleached Sam', '+250', { tone: 'good', ms: 60000 }); demo.ui.toast('Wilhelmina Wolfe is at the beach. The race closes in 2:30'); demo.ui.toast('Mira joined'); })],
  message: ['screen=ride&touch&still&fight', p => p.evaluate(() => demo.ui.flash('Close pass', '+150', { tone: 'good', ms: 60000 }))], news: ['screen=ride&touch&still&fight&rec&stats', p => p.evaluate(() => { for (const t of ['Mira joined', 'Wilhelmina Wolfe is at the beach. The race closes in 2:30', 'Kai got past you']) demo.ui.toast(t); })], count: ['screen=ride&touch&still&fight', p => p.evaluate(() => { demo.ui.count(3); for (const a of document.getAnimations()) a.pause(); })],
  crash: ['screen=ride&touch&still&fight&crash'], paused: ['screen=ride&touch&still&paused&solo'], 'paused-room': ['screen=ride&touch&still&paused&app'], 'paused-news': ['screen=ride&touch&still&paused&solo&app', p => says(p, 'Another app plays its music now. To hear both, turn Music off in the settings.')], results: ['screen=results&solo&best'], 'results-room': ['screen=results&riders=16'], 'results-guest': ['screen=results&riders=6&guest'], 'results-won': ['screen=results&alien&gained&best&solo'], 'results-lost': ['screen=results&alien&lost&dnf'],
  // the speed test: where it begins, while it runs, and what it has found
  'settings-speed': ['screen=settings&lite&app', p => p.evaluate(() => document.querySelector('.speedrow').scrollIntoView({ block: 'center' }))], 'speed-runs': ['screen=ride&touch&still&fight&testing=.4&notags'], 'speed-runs-night': ['screen=ride&touch&still&fight&night&testing=0&notags&says=Fetching%20the%20rest%20of%20the%20land'], speed: ['screen=speed&app'], 'speed-end': ['screen=speed&app', p => down(p, '.tested .board')],
};
const says = (p, t) => p.evaluate(t => demo.ui.toast(t), t);
const press = async (p, word) => { await p.evaluate(w => [...document.querySelectorAll('.dk button')].find(b => b.offsetParent && b.textContent.trim().startsWith(w)).click(), word); await p.waitForTimeout(500); };
const write = async p => { await p.evaluate(() => document.querySelector('.view:not([hidden]) input[type=text]').focus()); await p.waitForTimeout(450); };
const down = async (p, list = '.view:not([hidden]) .scroll') => { await p.evaluate(l => { const s = document.querySelector(l); s.scrollTop = s.scrollHeight; }, list); await p.waitForTimeout(350); };

/** Runs in the page. */
function look({ cut, w, h }) {
  const bad = [], dk = document.querySelector('.dk'), seen = e => { for (let x = e; x && x !== document.body; x = x.parentElement) { const s = getComputedStyle(x); if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity) < 0.08 || s.clipPath === 'inset(50%)' || x.inert && !x.classList.contains('scroll') || x.hidden) return false; } return true; };
  const box = r => [r.left, r.top, r.right, r.bottom].map(v => Math.round(v)).join(' '), scroller = e => { for (let x = e.parentElement; x && x !== dk; x = x.parentElement) { const s = getComputedStyle(x); if (/auto|scroll/.test(s.overflowY) && x.scrollHeight > x.clientHeight + 1) return x; } return null; };
  /** What of it can be seen: lists that scroll hide the rest on purpose, and fade out over their last lines. */
  const clip = (r, s) => { if (!s) return r; const c = s.getBoundingClientRect(), fade = 14; return new DOMRect(r.left, Math.max(r.top, c.top + fade), r.width, Math.min(r.bottom, c.bottom - fade) - Math.max(r.top, c.top + fade)); };
  const words = [], range = document.createRange(), tree = document.createTreeWalker(dk, NodeFilter.SHOW_TEXT);
  for (let n; (n = tree.nextNode());) {
    const e = n.parentElement, t = n.data.trim(); if (!t || !seen(e) || e.closest('.hidden')) continue; range.selectNodeContents(n); const whole = range.getBoundingClientRect(), list = scroller(e), r = clip(whole, list); if (r.width < 1 || r.height < 2) continue;
    let k = 1; for (let x = e; x && x !== dk; x = x.parentElement) { const s = getComputedStyle(x).scale; if (s !== 'none') k *= Number(s.split(' ')[0]); }
    const px = parseFloat(getComputedStyle(e).fontSize) * k; if (px < 12.95) bad.push(`small letters ${px.toFixed(1)} px: "${t.slice(0, 40)}"`);
    let right = r.right; for (let x = e; x && x !== dk; x = x.parentElement) { const s = getComputedStyle(x); if (s.overflowX === 'hidden') right = Math.min(right, x.getBoundingClientRect().right); if (s.position === 'fixed') break; }
    if (r.left < cut[0] - 1 || right > w - cut[2] + 1) bad.push(`under the camera or outside: "${t.slice(0, 40)}" at ${box(r)}`); else if (r.top < 0 || (!list && whole.bottom > h + 1)) bad.push(`outside: "${t.slice(0, 40)}" at ${box(whole)}`);
    for (let x = e; x && x !== dk; x = x.parentElement) { const s = getComputedStyle(x); if (s.overflowX === 'hidden' && x.scrollWidth > x.clientWidth + 1 && !x.classList.contains('scroll')) { const c = x.getBoundingClientRect(); if (whole.right > c.right + 1 && !x.matches('.link, .more span')) bad.push(`cut off: "${t.slice(0, 40)}"${s.textOverflow === 'ellipsis' ? ' (…)' : ''}`); break; } if (s.position === 'fixed') break; }
    words.push({ t, e, r: new DOMRect(r.left, r.top + r.height * 0.14, right - r.left, r.height * 0.72) });
  }
  // what a list hides below its edge is named under it
  for (const x of dk.querySelectorAll('*')) { if (x.closest('.view[inert]') || !seen(x) || !/auto|scroll/.test(getComputedStyle(x).overflowY)) continue; const more = x.scrollHeight - x.clientHeight - x.scrollTop, sign = x.nextElementSibling, says = !!sign?.matches('.more') && seen(sign) && sign.textContent.trim() !== ''; if (more > 6 && !says) bad.push(`goes on for ${Math.round(more)} px and nothing says so: ${x.className}`); if (more < 1 && says) bad.push(`says that there is more where nothing is: ${x.className}`); }
  // while somebody writes, one line lies over everything else on purpose
  const top = h <= 480 && document.activeElement?.matches('input[type=text]') ? document.activeElement.closest('.field') : null; if (top) for (let i = words.length; i--;) if (!top.contains(words[i].e)) words.splice(i, 1);
  const meet = (a, b, m = 1) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > m && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > m;
  for (let i = 0; i < words.length; i++) for (let j = i + 1; j < words.length; j++) { const a = words[i], b = words[j]; if (a.e !== b.e && !a.e.contains(b.e) && !b.e.contains(a.e) && !(a.e.closest('.tags, .lock') && b.e.closest('.tags, .lock, .messages, .hint, .touch')) && !(b.e.closest('.tags, .lock') && a.e.closest('.messages, .hint, .touch')) && meet(a.r, b.r, 2)) bad.push(`on top of each other: "${a.t.slice(0, 30)}" and "${b.t.slice(0, 30)}"`); }
  // the keyboard of a phone held sideways leaves less than the upper half
  const pen = document.activeElement; if (h <= 480 && pen?.matches('input[type=text]')) { const r = pen.getBoundingClientRect(); if (r.bottom > h * 0.4 || r.top < 0) bad.push(`the keyboard would hide what one writes: ${box(r)}`); const over = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2); if (over !== pen) bad.push(`something lies over the line one writes on: ${over?.className}`); }
  // things to press
  const keys = []; for (const e of dk.querySelectorAll('button, label, .track, input[type=text], .ring')) {
    if (e.closest('.view[inert]') || !seen(e) || e.disabled || (top && !top.contains(e)) || (e.matches('label') && !e.querySelector('input') && !e.htmlFor)) continue; if (e.matches('label[for]')) continue;
    const list = scroller(e), c = list?.getBoundingClientRect(), whole = e.getBoundingClientRect(), r = whole; if (whole.width < 1 || (c && (whole.top < c.top - 1 || whole.bottom > c.bottom + 1))) continue; const what = e.getAttribute('aria-label') || e.title || e.textContent.trim().slice(0, 30) || e.querySelector('input')?.getAttribute('aria-label') || e.className;
    if (whole.height < 43.5 || whole.width < 43.5) bad.push(`hard to hit ${Math.round(whole.width)}x${Math.round(whole.height)}: ${what}`);
    if (r.left < cut[0] - 1 || r.right > w - cut[2] + 1 || r.top < -1 || (!list && r.bottom > h + 1)) bad.push(`cannot be reached: ${what} at ${box(r)}`); keys.push({ what, e, r });
  }
  for (let i = 0; i < keys.length; i++) for (let j = i + 1; j < keys.length; j++) { const a = keys[i], b = keys[j]; if (a.e.contains(b.e) || b.e.contains(a.e)) continue; if (a.e.matches('.ring') && b.e.matches('.ring')) { const d = Math.hypot(a.r.x + a.r.width / 2 - b.r.x - b.r.width / 2, a.r.y + a.r.height / 2 - b.r.y - b.r.height / 2) - (a.r.width + b.r.width) / 2; if (d < -1) bad.push(`rings touch by ${Math.round(-d)} px: ${a.what} and ${b.what}`); } else if (meet(a.r, b.r, 3)) bad.push(`two things to press share a place: ${a.what} and ${b.what}`); }
  // what the thumbs hide: the rings and the place where the left one rests
  const thumbs = keys.filter(k => k.e.matches('.ring')).map(k => k.r), line = dk.querySelector('.touch .line'); if (line && seen(line)) { const r = line.getBoundingClientRect(); thumbs.push(new DOMRect(r.left + r.width / 2 - 38, r.top - 38, 76, 76)); }
  if (thumbs.length) for (const x of words) if (!x.e.closest('.touch, .tags, .lock')) for (const t of thumbs) if (meet(x.r, t, 3)) { bad.push(`under a thumb: "${x.t.slice(0, 40)}" at ${box(x.r)}`); break; }
  return [...new Set(bad)];
}

mkdirSync(out, { recursive: true });
const server = await createServer({ root, server: { port, strictPort: false, hmr: false, watch: null }, logLevel: 'error' }); await server.listen(); const base = server.resolvedUrls.local[0];
const { chromium } = createRequire(import.meta.url)('playwright'), browser = await chromium.launch(); let total = 0; const names = Object.keys(SCREENS).filter(n => !args.length || args.some(a => n.includes(a)));
for (const [w, h] of sizes) {
  const context = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1.5, isMobile: true, hasTouch: true, userAgent: 'Mozilla/5.0 (Linux; Android 14; Pixel 8; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/143.0.0.0 Mobile Safari/537.36' }), page = await context.newPage(); page.on('pageerror', e => { total++; console.log('[page]', e.stack ?? e); });
  for (const side of cuts) for (const name of names) {
    const [where, act] = SCREENS[name], cut = side === 'left' ? [40, 0, 0, 0] : side === 'right' ? [0, 0, 40, 0] : [0, 0, 0, 0];
    await page.goto(`${base}src/ui/demo.html?${where}&cut=${cut}`); await page.waitForFunction(() => window.demo && document.fonts.status === 'loaded'); await page.waitForTimeout(650); if (h > w) { await page.evaluate(paused => { document.querySelector('.turn .quiet').click(); demo.m.paused = paused; }, /paused/.test(where)); await page.waitForTimeout(400); }                    // the sign has stopped the ride
    await act?.(page); await page.waitForTimeout(100);
    const bad = await page.evaluate(look, { cut, w, h }); total += bad.length; const id = `${name}-${w}x${h}-${side}`; if (bad.length || !quiet) console.log(`${id}: ${bad.length ? `\n   ${bad.join('\n   ')}` : 'fine'}`);
    writeFileSync(join(out, `${id}.png`), await page.screenshot());
  }
  await context.close();
}
console.log(total ? `${total} things to look at` : 'everything fits'); await browser.close(); await server.close(); process.exit(total ? 1 : 0);
