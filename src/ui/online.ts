/** Friends, lobby and results. */
import type { PlayerView, RaceSettings } from '../net/types.ts';
import { choice, field, item, row, view, type View } from './controls.ts';
import { keyed, watch } from './diff.ts';
import { flag, h, shown, text } from './dom.ts';
import { codeChars, gap, hex, pingText, placeWords, points, raceTime, roomCode, speedIn, unitName } from './format.ts';
import type { ResultRow, UiActions, UiModel } from './types.ts';

export function friends(act: UiActions): View {
  const lead = h('p', { class: 'say' }, 'Create a room and send the link. Whoever opens it meets you at the start.');
  const note = h('p', { class: 'say', role: 'status' }), say = text(note);
  const create = item('Create a room', () => { mine = ''; act.createRoom(); });
  let mine = '', busy = false;
  const join = () => {
    const c = roomCode(code.input.value);
    if (c) { mine = ''; act.joinRoom(c); } else { mine = 'Type the code your friend sent you.'; code.input.focus(); }
  };
  const go = h('button', { type: 'submit', class: 'quiet' }, 'Join');
  // a pasted link stays whole until Join, only then the code is taken out of it
  const code = field('Join with a code', { max: 300, hint: 'Room code', kind: 'code', clean: t => /[:/?#=]/.test(t) ? t : codeChars(t), done: join }, go);
  const back = () => act.open('title');
  const el = view('friends', h('h1', null, 'Ride with friends'), lead, note, h('div', { class: 'menu' }, create.el, code.el), item('Back', back, { back: true }).el);
  const able = watch((on: boolean) => { create.show(on); code.show(on); lead.hidden = !on; });
  const wait = watch((on: boolean) => { create.off(on); go.disabled = on; });
  return {
    el, back,
    update(m) {
      busy = m.screen === 'friends' && m.lobby?.status === 'connecting';
      able(m.canPlayOnline); wait(busy);
      say(busy ? 'Connecting.' : mine || m.onlineNote || m.lobby?.notice || '');
    },
  };
}

/** What `emote(id)` stands for, in the order of the number keys. */
const GREETINGS = [[0, 'Wave'], [1, 'Cheer'], [2, 'Point'], [3, 'Laugh']] as const;

export function lobby(act: UiActions): View {
  const code = h('span', { class: 'code' }), setCode = text(code), link = h('span', { class: 'link' }), setLink = text(link);
  let url = '', later = 0, on = false, host = false, leaving = false;
  const copy = item('Copy link', async () => {
    const ok = await copyText(url);
    if (!ok) { getSelection()?.selectAllChildren(link); }
    copy.label(ok ? 'Link copied' : 'Copy it by hand'); copy.mark(ok);
    clearTimeout(later); later = window.setTimeout(() => { copy.label('Copy link'); copy.mark(false); }, 2200);
  });
  copy.el.append(link);
  copy.btn.setAttribute('aria-live', 'polite');
  const list = h('ol', { class: 'riders' });
  const status = h('p', { class: 'say', role: 'status' }), say = text(status);
  const rules = (s: Partial<RaceSettings>) => act.raceSettings(s);
  const bots = choice('Rivals', [0, 1, 2, 3, 4, 5, 6, 7].map(n => [n, String(n)] as const), n => rules({ bots: n }));
  const traffic = choice<0 | 1 | 2>('Traffic', [[0, 'None'], [1, 'Some'], [2, 'Busy']], n => rules({ traffic: n }));
  const plan = h('p', { class: 'plan' }), setPlan = text(plan), planShown = shown(plan);
  const start = item('Start', () => act.start(), { kind: 'lead' }), ready = item('I am ready', () => act.ready(!on)), leave = item('Leave', () => act.leaveRoom(), { back: true });
  // the word lights up for a moment, everybody else reads "Mira waves"
  const greet = row('entry small greet', ...GREETINGS.map(([id, word]) => {
    const b = h('button', { type: 'button', class: 'quiet', click: () => { act.emote(id); b.classList.add('on'); setTimeout(() => b.classList.remove('on'), 900); } }, word);
    return b;
  })), company = shown(greet);
  const el = view('lobby',
    h('header', null, h('h1', null, h('small', null, 'Room'), code), copy.el),
    h('div', { class: 'menu' }, bots.el, traffic.el, plan, start.el, ready.el, leave.el), h('div', { class: 'who' }, list, status, greet));
  const people = keyed<PlayerView, ReturnType<typeof riderLine>>(p => p.id, () => { const r = riderLine(); list.append(r.el); return r; }, r => r.el.remove());
  const each = (r: ReturnType<typeof riderLine>, p: PlayerView) => r.update(p);
  const pressed = watch((v: boolean) => { ready.btn.setAttribute('aria-pressed', String(v)); ready.mark(v); });
  const planText = watch((k: number) => { setPlan(`${k >> 2 || 'No'} ${k >> 2 === 1 ? 'rival' : 'rivals'}, ${['no', 'some', 'busy'][k & 3]} traffic. The host decides.`); });
  return {
    el, first: () => host ? start.btn.disabled ? copy.el : start.el : ready.el,
    // leaving a room by accident costs the others their race: the first press only goes to the word
    back() { if (document.activeElement === leave.btn && leaving) act.leaveRoom(); else { leave.btn.focus(); leaving = true; } },
    update(m) {
      const l = m.lobby;
      if (document.activeElement !== leave.btn) leaving = false;
      if (!l) { say('Connecting.'); return; }
      url = l.link; on = l.selfReady; host = l.isHost;
      if (setCode(l.code)) code.style.setProperty('--n', String(Math.max(8, l.code.length))); setLink(l.link.replace(/^https?:\/\/(www\.)?/, '')); copy.show(!!l.link);
      people(l.players, each); company(l.players.length > 1 && l.status === 'online');
      bots.show(host); traffic.show(host); planShown(!host);
      bots.update(l.settings.bots); traffic.update(l.settings.traffic); planText(l.settings.bots << 2 | l.settings.traffic);
      start.show(host); start.off(!l.canStart); start.note(l.canStart ? '' : 'Waiting for everyone');
      pressed(on); ready.label(on ? 'Ready' : 'I am ready'); ready.note(on && !host ? 'Waiting for the host' : '');
      say(l.status === 'connecting' ? 'Connecting.' : l.status === 'reconnecting' ? 'Connection lost. Trying again.' : l.status === 'offline' ? l.notice || 'Not connected.'
        : l.notice || (l.players.length < 2 ? 'Nobody else is here yet. Send the link.' : ''));
    },
  };
}

function riderLine() {
  const name = h('span', { class: 'name' }), tag = h('small'), state = h('span', { class: 'state' }), ping = h('span', { class: 'ping' }), dot = h('i', { class: 'dot' });
  const el = h('li', null, dot, h('span', { class: 'is' }, name, tag), state, ping);
  const setName = text(name), setTag = text(tag), setState = text(state), setPing = text(ping), good = flag(el, 'ready'), me = flag(el, 'self');
  const color = watch((c: number) => { dot.style.setProperty('--c', hex(c)); }), delay = watch((ms: number) => { setPing(pingText(ms)); });
  return {
    el,
    update(p: PlayerView) {
      setName(p.name); setTag(p.isHost ? 'Host' : ''); color(p.look.shirt); me(p.isSelf); good(p.status === 'ready');
      setState(p.status === 'ready' ? 'Ready' : p.status === 'riding' ? 'Riding' : p.status === 'finished' ? 'Finished' : p.status === 'watching' ? 'Watching' : 'Not ready');
      delay(p.isSelf ? -1 : Math.round(p.ping / 5) * 5);
    },
  };
}

/** The clipboard may be closed to pages inside a frame, the old way through a selection often still works there. */
async function copyText(t: string): Promise<boolean> {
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
  const facts = h('p', { class: 'facts' }), setFacts = text(facts), body = h('tbody');
  const again = item('Again', () => act.again(), { kind: 'lead' }), wait = h('p', { class: 'say' }, 'Waiting for the host.'), waiting = shown(wait), room = item('Back to the room', () => act.room());
  const best5 = h('tbody'), record = h('section', { class: 'record' }, h('h2', null, 'Fastest on this coast'), h('table', { class: 'order' }, best5)), known = shown(record);
  const el = view('results', h('header', null, heading, time, facts), h('div', { class: 'board' }, h('table', { class: 'order' }, h('caption', { class: 'hidden' }, 'Finishing order'), body), record),
    h('nav', { class: 'menu' }, again.el, room.el, wait, item('Leave', () => act.quit(), { back: true }).el));
  let first: number | null = null;
  const lines = keyed<ResultRow, ReturnType<typeof orderLine>>(r => r.id, () => orderLine(), l => l.el.remove());
  const each = (l: ReturnType<typeof orderLine>, r: ResultRow, i: number) => { if (body.children[i] !== l.el) body.insertBefore(l.el, body.children[i] ?? null); l.update(r, first); };
  const fast: UiModel['fastest'][number][] = [], records = keyed<UiModel['fastest'][number], ReturnType<typeof recordLine>>(r => r.id, () => { const l = recordLine(); best5.append(l.el); return l; }, l => l.el.remove());
  const eachRecord = (l: ReturnType<typeof recordLine>, r: UiModel['fastest'][number], i: number) => { if (best5.children[i] !== l.el) best5.insertBefore(l.el, best5.children[i] ?? null); l.update(r); };
  return {
    el, back: () => act.quit(),
    // where the list is longer than its place, your own line is in sight
    first() { body.querySelector('.self')?.scrollIntoView({ block: 'nearest' }); return again.el; },
    update(m) {
      const r = m.results;
      if (!r) return;
      first = null; let place = 0;
      for (const x of r.rows) { if (x.timeMs != null && (first == null || x.timeMs < first)) first = x.timeMs; if (x.self) place = x.place; }
      say(r.timeMs == null ? 'Not finished' : place && r.rows.length > 1 ? placeWords(place) : 'At the beach');
      setTime(raceTime(r.timeMs)); isBest(r.best);
      setFacts(`Top speed ${speedIn(r.topSpeed, m.settings.units)} ${unitName(m.settings.units)}, ${points(r.score)} points`);
      lines(r.rows, each);
      const mayStart = !r.online || r.isHost;
      again.label(r.online ? 'Rematch' : 'Again'); again.show(mayStart); room.show(r.online && r.isHost); waiting(!mayStart);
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
  const place = h('td', { class: 'rank' }), dot = h('i', { class: 'dot' }), name = h('span', { class: 'name' }), note = h('small'), time = h('td', { class: 'num at' }), late = h('td', { class: 'num gap' }), score = h('td', { class: 'num pts' });
  const el = h('tr', null, place, h('td', { class: 'who' }, dot, name, note), time, late, score);
  const setPlace = text(place), setName = text(name), setNote = text(note), setTime = text(time), setGap = text(late), setScore = text(score), me = flag(el, 'self');
  const color = watch((c: number) => { dot.style.setProperty('--c', hex(c)); });
  return {
    el,
    update(r: ResultRow, first: number | null) {
      setPlace(r.timeMs == null ? '' : String(r.place)); setName(r.name); color(r.color); me(r.self);
      setTime(r.timeMs == null ? r.note || 'Still riding' : raceTime(r.timeMs)); setNote(r.timeMs == null ? '' : r.note);
      setGap(gap(r.timeMs, first)); setScore(r.bot && !r.score ? '' : points(r.score));       // rivals do not collect points
    },
  };
}
