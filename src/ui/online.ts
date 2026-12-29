/** Friends, lobby and results. */
import type { OpenRoom, PlayerView, RaceSettings } from '../net/types.ts';
import { amount, choice, field, item, row, view, type View } from './controls.ts';
import { keyed, watch } from './diff.ts';
import { flag, h, shown, svg, text } from './dom.ts';
import { alienSign } from './faces.ts';
import { codeChars, gap, hex, inviteWords, phaseWords, pingText, placeWords, planWords, points, raceTime, rideWords, roomCode, roomWords, serverTitle, serverWords, speedIn, unitName, wonWords } from './format.ts';
import type { NearbyRoom, ResultRow, UiActions, UiModel } from './types.ts';

const LOOK_AGAIN = 6000;                        // ms between two looks at the open rooms while the screen is up

export function friends(act: UiActions): View {
  const note = h('p', { class: 'say', role: 'status' }), say = text(note);
  let mine = '', busy = false, able = false, mode: 0 | 1 = 0, time: 0 | 1 = 0, asked = 0;
  const quick = item('Quick match', () => { mine = ''; act.quickMatch(); }, { kind: 'lead' });
  const create = item('Create a room', () => { mine = ''; act.createRoom(mode, false, time); });
  const join = () => {
    const c = roomCode(code.input.value);
    if (c) { mine = ''; act.joinRoom(c); } else { mine = 'Type the code your friend sent you.'; code.input.focus(); }
  };
  const go = h('button', { type: 'submit', class: 'quiet' }, 'Join');
  // a pasted link stays whole until Join, only then the code is taken out of it
  const code = field('Join with a code', { max: 300, hint: 'Room code', kind: 'code', clean: t => /[:/?#=]/.test(t) ? t : codeChars(t), done: join }, go);
  const list = h('div', { class: 'roomlist' }), none = h('p'), setNone = text(none), empty = shown(none);
  const look = () => { asked = performance.now(); act.findRooms(); };
  const open = h('section', { class: 'open' }, h('header', null, h('h2', null, 'Open rooms'), row('entry small', h('button', { type: 'button', class: 'quiet', click: look }, 'Look again'))), none, list), openShown = shown(open);
  const back = () => act.open('title');
  const el = view('friends', h('header', null, h('h1', null, 'Ride with friends'), note), h('div', { class: 'menu' }, quick.el, create.el, code.el), open, item('Back', back, { back: true }).el);
  const can = watch((on: boolean) => { quick.show(on); create.show(on); code.show(on); openShown(on); });
  const wait = watch((on: boolean) => { quick.off(on); create.off(on); go.disabled = on; list.toggleAttribute('inert', on); });
  const rooms = keyed<OpenRoom, ReturnType<typeof roomLine>>(r => r.code, () => roomLine(c => { mine = ''; act.joinRoom(c); }), r => r.el.remove());
  const each = (l: ReturnType<typeof roomLine>, r: OpenRoom, i: number) => { if (list.children[i] !== l.el) list.insertBefore(l.el, list.children[i] ?? null); l.update(r); };
  return {
    el, back, entered: () => { if (able) look(); },
    update(m) {
      busy = m.lobby?.status === 'connecting'; able = m.canPlayOnline; mode = m.mode; time = m.time;
      can(able); wait(busy);
      say(busy ? 'Connecting.' : m.rooms.matching ? 'Looking for an open room.' : mine || m.onlineNote || m.lobby?.notice || (able ? 'Send friends the link to your room, or ride with anybody.' : ''));
      if (!able) return;
      if (!busy && performance.now() - asked > LOOK_AGAIN) look();
      rooms(m.rooms.list, each); empty(!m.rooms.list.length);
      setNone(m.rooms.busy ? 'Looking for rooms.' : 'None right now. A quick match opens one that everybody can join.');
    },
  };
}

/** The same screen inside the Android app, where any phone can be the server: first a room on this one, then the rooms on phones nearby, and only then a server on the internet. */
export function nearby(act: UiActions): View {
  const note = h('p', { class: 'say', role: 'status' }), say = text(note); let mode: 0 | 1 = 0, time: 0 | 1 = 0, asked = 0, mine = '', server = '';
  const open = item('Open a room on this phone', () => { mine = ''; act.openHere(mode, time); }, { kind: 'lead' });
  const address = field('Server on the internet', { max: 400, hint: 'ride.example.com', kind: 'code address', clean: t => t, done: () => { mine = ''; address.input.blur(); act.server(address.input.value); address.input.value ||= server; } }, h('button', { type: 'submit', class: 'quiet' }, 'Connect'));
  for (const [k, v] of [['autocapitalize', 'none'], ['inputmode', 'url']]) address.input.setAttribute(k, v);
  const quiet = (word: string, go: () => void) => h('button', { type: 'button', class: 'quiet', click: () => { mine = ''; go(); } }, word);
  const there = row('entry small there', quiet('Quick match', () => act.quickMatch()), quiet('New room there', () => act.createRoom(mode, false, time)));
  const join = () => { const c = roomCode(code.input.value); if (c) { mine = ''; act.joinRoom(c); } else { mine = 'Type the code your friend sent you.'; code.input.focus(); } };
  const code = field('Join with a code', { max: 300, hint: 'Room code', kind: 'code', clean: t => /[:/?#=]/.test(t) ? t : codeChars(t), done: join }, h('button', { type: 'submit', class: 'quiet' }, 'Join'));
  const look = () => { asked = performance.now(); if (server) act.findRooms(); };
  const none = h('p'), setNone = text(none), list = h('div'), far = h('h2'), setFar = text(far), silent = h('p'), setSilent = text(silent), away = h('div'), isEmpty = shown(none), isSilent = shown(silent), rest = h('div', { class: 'roomlist' }, none, list, far, silent, away);
  const rooms = h('section', { class: 'open' }, h('header', null, h('h2', null, 'Rooms nearby'), row('entry small', h('button', { type: 'button', class: 'quiet', click: () => { act.lookAround(); look(); } }, 'Look again'))), rest);
  const back = () => act.open('title');
  const el = view('friends nearby', h('header', null, h('h1', null, 'Ride with friends'), note), h('div', { class: 'menu' }, open.el, address.el, there, code.el), rooms, item('Back', back, { back: true }).el);
  const put = (into: HTMLElement) => (l: ReturnType<typeof roomLine>, r: OpenRoom, i: number) => { if (into.children[i] !== l.el) into.insertBefore(l.el, into.children[i] ?? null); l.update(r); };
  const near = keyed<NearbyRoom, ReturnType<typeof roomLine>>(r => `${r.at} ${r.code}`, r => roomLine(c => { mine = ''; act.joinNearby(r.at, c); }), l => l.el.remove()), distant = keyed<OpenRoom, ReturnType<typeof roomLine>>(r => r.code, () => roomLine(c => { mine = ''; act.joinRoom(c); }), l => l.el.remove()), eachNear = put(list), eachFar = put(away);
  const withServer = watch((at: string) => { server = at; address.input.value = at; for (const e of [there, far, away]) e.hidden = !at; code.show(!!at); setFar(serverTitle(at)); if (at) look(); });
  const wait = watch((on: boolean) => { open.off(on); for (const b of el.querySelectorAll<HTMLButtonElement>('.menu .quiet')) b.disabled = on; rest.toggleAttribute('inert', on); });
  return {
    el, back, first: () => open.el, entered() { mine = ''; look(); },
    update(m) {
      const n = m.nearby; if (!n) return; mode = m.mode; time = m.time; const busy = m.lobby?.status === 'connecting'; withServer(n.server); wait(busy);
      say(busy ? 'Connecting.' : m.rooms.matching ? 'Looking for an open room.' : mine || m.lobby?.notice || n.note || 'Phones on the same Wi-Fi find each other.');
      if (!busy && server && performance.now() - asked > LOOK_AGAIN) look();
      near(n.rooms, eachNear); isEmpty(n.wifi && !n.rooms.length); setNone(n.looking ? 'Looking around.' : 'Nobody yet. Is a room missing here? Type the address from its lobby as the server.');
      distant(n.server ? m.rooms.list : [], eachFar); isSilent(!!n.server && !m.rooms.list.length); setSilent(serverWords(n.answers, n.server));
    },
  };
}

function roomLine(join: (code: string) => void) {
  const host = h('strong', { class: 'name' }), what = h('span'), state = h('span', { class: 'state' }), btn = h('button', { type: 'button', class: 'room', click: () => join(code) }, host, state, what), el = row('entry', btn);
  const setHost = text(host), setWhat = text(what), setState = text(state), open = flag(el, 'waiting');
  let code = '';
  return { el, update(r: OpenRoom) { code = r.code; setHost(r.host); setWhat(roomWords(r)); setState(phaseWords(r.phase)); open(r.phase === 'lobby'); } };
}

/** What `emote(id)` stands for, in the order of the number keys. */
const GREETINGS = [[0, 'Wave'], [1, 'Cheer'], [2, 'Point'], [3, 'Laugh']] as const;

export function lobby(act: UiActions): View {
  const code = h('span', { class: 'code' }), setCode = text(code), link = h('span', { class: 'link' }), setLink = text(link);
  let url = '', later = 0, on = false, host = false, waits = false, leaving = false, foes = 0, /** The room had rockets on: whoever takes it over can switch them off, and on again. */ had = false;
  const copy = item('Copy link', async () => {
    const ok = await copyText(url);
    if (!ok) { getSelection()?.selectAllChildren(link); }
    copy.label(ok ? 'Link copied' : 'Copy it by hand'); copy.mark(ok);
    clearTimeout(later); later = window.setTimeout(() => { copy.label('Copy link'); copy.mark(false); }, 2200);
  });
  const share = h('button', { type: 'button', class: 'quiet', click: () => act.share(invite) }, 'Share'), shares = shown(share); let invite = '';
  copy.el.append(share, link);
  copy.btn.setAttribute('aria-live', 'polite');
  const list = h('ol', { class: 'riders' });
  const status = h('p', { class: 'say', role: 'status' }), say = text(status), way = h('p', { class: 'way' }), setWay = text(way), wayShown = shown(way);
  const rules = (s: Partial<RaceSettings>) => act.raceSettings(s);
  // a fight needs somebody to fight: with nobody set yet it starts with four
  const mode = choice<0 | 1>('Ride', [[0, 'Race'], [1, 'Against the aliens']], v => rules(v && !foes ? { mode: v, bots: 4 } : { mode: v }));
  const bots = amount('Rivals', [0, 1, 2, 3, 4, 5, 6, 7], n => rules({ bots: n })), aliens = amount('Aliens', [1, 2, 3, 4, 5, 6, 7], n => rules({ bots: n }));
  const traffic = choice<0 | 1 | 2>('Traffic', [[0, 'None'], [1, 'Some'], [2, 'Busy']], n => rules({ traffic: n }));
  const time = choice<0 | 1>('Time', [[0, 'Sunset'], [1, 'Night']], v => rules({ time: v }));
  const skills = choice<boolean>('Skills', [[true, 'On'], [false, 'Off']], v => rules({ skills: v }));
  const rockets = choice<boolean>('Rockets', [[false, 'Off'], [true, 'On the road']], v => rules({ rockets: v }));
  const open = choice<boolean>('Who joins', [[false, 'With the link'], [true, 'Everybody']], v => rules({ open: v }));
  const set = h('div', { class: 'scroll rules' }, mode.el, bots.el, aliens.el, traffic.el, time.el, skills.el, rockets.el, open.el), setShown = shown(set);
  const plan = h('p', { class: 'plan' }), setPlan = text(plan), planShown = shown(plan);
  const start = item('Start', () => act.start(), { kind: 'lead' }), ready = item('I am ready', () => act.ready(!on)), leave = item('Leave', () => act.leaveRoom(), { back: true });
  // the word lights up for a moment, everybody else reads "Mira waves"
  const greet = row('entry small greet', ...GREETINGS.map(([id, word]) => {
    const b = h('button', { type: 'button', class: 'quiet', click: () => { act.emote(id); b.classList.add('on'); setTimeout(() => b.classList.remove('on'), 900); } }, word);
    return b;
  })), company = shown(greet);
  const el = view('lobby',
    h('header', null, h('h1', null, h('small', null, 'Room'), code), copy.el),
    h('div', { class: 'menu' }, set, plan, start.el, ready.el, leave.el), h('div', { class: 'who' }, list, status, way, greet));
  const people = keyed<PlayerView, ReturnType<typeof riderLine>>(p => p.id, () => { const r = riderLine(); list.append(r.el); return r; }, r => r.el.remove());
  const each = (r: ReturnType<typeof riderLine>, p: PlayerView) => r.update(p);
  const pressed = watch((v: boolean) => { ready.btn.setAttribute('aria-pressed', String(v)); ready.mark(v); });
  return {
    el, first: () => host && !start.btn.disabled ? start.el : host || waits ? copy.el : ready.el,
    // leaving a room by accident costs the others their race: the first press only goes to the word
    back() { if (document.activeElement === leave.btn && leaving) act.leaveRoom(); else { leave.btn.focus(); leaving = true; } },
    update(m) {
      const l = m.lobby;
      if (document.activeElement !== leave.btn) leaving = false; leave.mark(leaving);          // yellow: once more, and you are out
      if (!l) { say('Connecting.'); return; }
      url = l.link; on = l.selfReady; host = l.isHost;
      if (setCode(l.code)) { had = false; code.style.setProperty('--n', String(Math.max(8, l.code.length))); } had ||= l.settings.rockets; setLink(l.link.replace(/^https?:\/\/(www\.)?/, '')); copy.show(!!l.link); shares(!!m.nearby); if (m.nearby) invite = inviteWords(l);
      wayShown(!!l.phone); if (l.phone) setWay(l.phone.address ? `Friends without the app: join the same Wi-Fi and open ${l.phone.address} in a browser.` : 'This phone is on no Wi-Fi any more. Nobody can reach the room until it is back, or until you switch on the hotspot.');
      people(l.players, each); company(l.players.length > 1 && l.status === 'online');
      const r = l.settings, riding = l.phase === 'racing' || l.phase === 'countdown'; foes = r.bots; waits = l.phase !== 'lobby';
      setShown(host); planShown(!host); set.toggleAttribute('inert', riding); set.classList.toggle('off', riding);
      if (host) {
        bots.show(!r.mode); aliens.show(!!r.mode); rockets.show((m.unlocks.rockets || had) && !r.mode);        // against the aliens there are always rockets
        mode.update(r.mode); bots.update(r.bots); aliens.update(r.bots); traffic.update(r.traffic); time.update(r.time); skills.update(r.skills); rockets.update(r.rockets); open.update(r.open);
      } else setPlan(planWords(r));
      start.show(host); start.off(!l.canStart); start.note(l.canStart ? '' : riding ? 'After the race that is going on' : 'Waiting for everyone');
      ready.show(!waits); pressed(on); ready.label(on ? 'Ready' : 'I am ready'); ready.note(on && !host ? 'Waiting for the host' : '');
      say(l.status === 'connecting' ? 'Connecting.' : l.status === 'reconnecting' ? 'Connection lost. Trying again.' : l.status === 'offline' ? l.notice || 'Not connected.'
        : l.notice || (riding ? 'They are on the road. You ride in the next race.' : l.phase === 'results' ? host ? 'The race is over. Start the next one when you like.' : 'The race is over. The host starts the next one.' : l.players.length < 2 ? l.phone && r.open ? 'Nobody else is here yet. Phones on the same Wi-Fi see this room when they choose \u201cRide with friends\u201d.' : r.open ? 'Nobody else is here yet. Your room is on the list for everybody.' : 'Nobody else is here yet. Send the link.' : ''));
    },
  };
}

function riderLine() {
  const name = h('span', { class: 'name' }), tag = h('small'), kit = h('span', { class: 'kit' }), state = h('span', { class: 'state' }), ping = h('span', { class: 'ping' }), dot = h('i', { class: 'dot' });
  const el = h('li', null, dot, h('span', { class: 'is' }, name, tag), kit, state, ping);
  const setName = text(name), setTag = text(tag), setKit = text(kit), setState = text(state.appendChild(h('span'))), setPing = text(ping), good = flag(el, 'ready'), me = flag(el, 'self');
  const color = watch((c: number) => { dot.style.setProperty('--c', hex(c)); }), delay = watch((ms: number) => { setPing(pingText(ms)); });
  return {
    el,
    update(p: PlayerView) {
      setName(p.name); setTag(p.isHost ? 'Host' : ''); setKit(rideWords(p.look.who, p.look.gear)); color(p.look.shirt); me(p.isSelf); good(p.status === 'ready');
      setState(p.status === 'ready' ? 'Ready' : p.status === 'riding' ? 'Riding' : p.status === 'finished' ? 'Finished' : p.status === 'watching' ? 'Watching' : '');
      delay(p.isSelf ? -1 : Math.round(p.ping / 5) * 5);
    },
  };
}

/** The clipboard may be closed to pages inside a frame, the old way through a selection often still works there. */
export async function copyText(t: string): Promise<boolean> {
  try { await navigator.clipboard.writeText(t); return true; } catch { /* go on */ }
  const was = document.activeElement as HTMLElement | null, box = h('textarea', { class: 'hidden', readonly: true, 'aria-hidden': 'true' });
  box.value = t; document.body.append(box); box.select();
  let ok = false;
  try { ok = document.execCommand('copy'); } catch { /* say so */ }
  box.remove(); was?.focus({ preventScroll: true });
  return ok;
}

export function results(act: UiActions): View {
  const heading = h('h1'), say = text(heading), time = h('p', { class: 'time' }), clock = h('span'), setTime = text(clock), best = h('small', null, 'New best'), isBest = shown(best);
  time.append(clock, best);
  const facts = h('p', { class: 'facts' }), setFacts = text(facts), side = h('p', { class: 'side' }), setSide = text(side), sideShown = shown(side), gained = h('ul', { class: 'gained' }), gains = shown(gained), body = h('tbody');
  const again = item('Again', () => act.again(), { kind: 'lead' }), wait = h('p', { class: 'say' }), setWait = text(wait), waiting = shown(wait), room = item('Back to the room', () => act.room());
  const leave = item('Leave', () => act.quit(), { back: true }); let online = false, sure = false;
  const best5 = h('tbody'), record = h('section', { class: 'record' }, h('h2', null, 'Fastest on this coast'), h('table', { class: 'order' }, best5)), known = shown(record);
  const el = view('results', h('header', null, heading, side, time, facts, gained), h('div', { class: 'board' }, h('table', { class: 'order' }, h('caption', { class: 'hidden' }, 'Finishing order'), body), record),
    h('nav', { class: 'menu' }, again.el, room.el, wait, leave.el));
  const won = watch((what: string) => { gained.replaceChildren(...what.split('\n').filter(Boolean).map(t => h('li', null, t))); }), fought = flag(el, 'fought');
  let first: number | null = null;
  const lines = keyed<ResultRow, ReturnType<typeof orderLine>>(r => r.id, () => orderLine(), l => l.el.remove());
  const each = (l: ReturnType<typeof orderLine>, r: ResultRow, i: number) => { if (body.children[i] !== l.el) body.insertBefore(l.el, body.children[i] ?? null); l.update(r, first); };
  const fast: UiModel['fastest'][number][] = [], records = keyed<UiModel['fastest'][number], ReturnType<typeof recordLine>>(r => r.id, () => { const l = recordLine(); best5.append(l.el); return l; }, l => l.el.remove());
  const eachRecord = (l: ReturnType<typeof recordLine>, r: UiModel['fastest'][number], i: number) => { if (best5.children[i] !== l.el) best5.insertBefore(l.el, best5.children[i] ?? null); l.update(r); };
  return {
    el, entered() { sure = false; },
    // online the first press only goes to the word: the results come up by themselves, maybe under a thumb that wanted something else
    back() { if (!online || (sure && document.activeElement === leave.btn)) act.quit(); else { leave.btn.focus(); sure = true; } },
    // where the list is longer than its place, your own line is in sight
    first() { body.querySelector('.self')?.scrollIntoView({ block: 'nearest' }); return again.el; },
    update(m) {
      const r = m.results;
      if (!r) return; online = r.online; if (document.activeElement !== leave.btn) sure = false; leave.mark(sure);
      first = null; let place = 0;
      for (const x of r.rows) { if (x.timeMs != null && (first == null || x.timeMs < first)) first = x.timeMs; if (x.self) place = x.place; }
      const own = r.timeMs == null ? 'Not finished' : place && r.rows.length > 1 ? placeWords(place) : 'At the beach', fight = r.mode === 1;
      say(fight && r.won ? wonWords(r.won) : own); fought(fight && !!r.won);
      sideShown(fight); if (fight) setSide(`${r.won ? `${own}, riding` : 'You ride'} for ${r.team === 'humans' ? 'Earth' : 'the aliens'}`);
      won(r.unlocked.join('\n')); gains(r.unlocked.length > 0);
      setTime(raceTime(r.timeMs)); isBest(r.best);
      setFacts(`Top speed ${speedIn(r.topSpeed, m.settings.units)} ${unitName(m.settings.units)}, ${points(r.score)} points`);
      lines(r.rows, each);
      const mayStart = !r.online || r.isHost;
      again.label(r.online ? 'Rematch' : 'Again'); again.show(mayStart); room.show(r.online && r.isHost); waiting(!mayStart); setWait(m.lobby?.status === 'reconnecting' ? 'Connection lost. Trying again.' : 'Waiting for the host.');
      // the five fastest and your own line, wherever it stands
      known(m.fastest.length > 1); fast.length = 0; m.fastest.forEach((x, i) => { if (i < 5 || x.self) fast.push(x); }); records(fast, eachRecord);
    },
  };
}

function recordLine() {
  const dot = h('i', { class: 'dot' }), name = h('span', { class: 'name' }), time = h('td', { class: 'num at' }), el = h('tr', null, h('td', { class: 'who' }, dot, name), time);
  const setName = text(name), setTime = text(time), me = flag(el, 'self'), color = watch((c: number) => { dot.style.setProperty('--c', hex(c)); });
  return { el, update(r: UiModel['fastest'][number]) { setName(r.name); setTime(raceTime(r.ms)); color(r.color); me(r.self); } };
}

function orderLine() {
  const place = h('td', { class: 'rank' }), dot = h('i', { class: 'dot' }), name = h('span', { class: 'name' }), note = h('small'), sign = svg(alienSign), time = h('td', { class: 'num at' }), late = h('td', { class: 'num gap' }), score = h('td', { class: 'num pts' });
  const el = h('tr', null, place, h('td', { class: 'who' }, dot, sign, name, note), time, late, score);
  const setPlace = text(place), setName = text(name), setNote = text(note), setTime = text(time), setGap = text(late), setScore = text(score), me = flag(el, 'self'), far = flag(el, 'far');
  const color = watch((c: number) => { el.style.setProperty('--c', hex(c)); });
  return {
    el,
    update(r: ResultRow, first: number | null) {
      setPlace(r.timeMs == null ? '' : String(r.place)); setName(r.name); color(r.color); me(r.self); far(!!r.alien);
      setTime(r.timeMs == null ? r.note || 'Still riding' : raceTime(r.timeMs)); setNote(r.timeMs == null ? '' : r.note);
      setGap(gap(r.timeMs, first)); setScore(r.bot && !r.score ? '' : points(r.score));       // rivals do not collect points
    },
  };
}
