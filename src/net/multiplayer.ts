/** The room logic.  There are no messages and no referee, only what every client says about itself right now, so each
 *  shared fact is a rule that gives the same answer on every machine:
 *
 *  Host    Join numbers count up (highest one seen + 1), a clock that needs no agreement on time.  The host says so in
 *          its presence, with a term.  Of several claims the highest term wins, then one with a race going on, then the
 *          lowest join number, then the lowest id.  Without a claim the longest present client takes over with the next
 *          term, the others wait their turn behind it.  A host that comes back late finds a higher term and steps down,
 *          so the role never flaps.
 *  Race    Lives in the host's presence.  Everybody else copies it and maps its start to the own clock.  A new host
 *          goes on with the copy it has.  Countdown turns into racing by the clock, not by a message.
 *  Riders  Finish times, ready flags and states are only ever said by the rider they belong to.
 *  Actions The latest ones stay in the presence with a running number, so whoever missed some updates finds them there.
 *  Hits    What struck the rivals is one list, which only grows, in the host's presence.  Whoever knows of a hit that is
 *          not in it says so until it is.  That covers own reports as well as what an earlier host had already taken in. */
import { approach, createPeerClock, type PeerClock } from './clock.ts';
import { cleanRoomCode } from './codes.ts';
import { browserEnv, type NetEnv } from './env.ts';
import { randomId, type NetLink, type NetTransport, type PeerChange } from './link.ts';
import { createPlayback, type Playback } from './playback.ts';
import {
  ACTION_BYTES, ACTION_RING, EMOTE_RING, MAX_KNOCKS, MAX_PLAYERS, MAX_TERM, NAMELESS, PROTOCOL, cleanAction, cleanKnock, cleanName, cleanOpenRooms, cleanSettings,
  decodeLook, decodePresence, encodeLook, encodeRace, encodeRider, foreignVersion, hasKnock, int, isId, mergeKnocks, packAction, packKnocks, packRider, round1,
  unpackAction, unpackKnocks, type PeerPresence, type RaceWire, USUAL,
} from './protocol.ts';
import type {
  Appearance, Knock, Multiplayer, MultiplayerEvents, PlayerStatus, PlayerView, Profile, RaceSettings, RaceView, RiderNetState, Transport,
} from './types.ts';

export interface MultiplayerOptions {
  transport?: Transport;                                 // skips the search for the best one
  server?: string;                                       // a room server elsewhere, e.g. wss://ride.example.com/ws
  settings?: Partial<RaceSettings>;                      // what a new room starts with
  countdownMs?: number;                                  // from the start button to the signal, default 5000
  stragglersMs?: number;                                 // the race closes this long after the first finish, default 90000
  lead?: boolean;                                        // draw others where they are now, predicted, instead of a moment ago
  env?: NetEnv;                                          // clock and timers, for tests
}

const TICK = 33;
const RIDE_GAP = 48;                                     // ms between rider states: every third frame at 60 Hz
const MIN_GAP = 34;                                      // whatever happens, never more than 30 updates a second
const BEAT = 1000, SYNC_BEAT = 150, SYNC_TIME = 3000;    // heartbeat, and a quick one while clocks are being compared
const QUIET = 4500;                                      // nothing heard for this long: not counted on any more
const GONE_RIDING = 12000, GONE = 90000;                 // and for this long: not in the room (hidden tabs beat slowly)
const TURN = 700;                                        // each client waits this much longer to take over than the one before it
const REUNION = 4000;                                    // after a reconnect others may still be on their way back
const RACE_LIMIT = 20 * 60000;
const RACE_GAP = 800;                                    // no host can throw the others into another race more often than this
const PEER_CAP = MAX_PLAYERS + 8;
const ECHOES = 5, ECHO_GAP = 240;
const ACTS = 20, ACTS_RATE = 6;                          // actions one player gets out: at once, and a second
const HEARD = ACTS + 4, HEARD_RATE = ACTS_RATE + 2;      // the others listen to a little more, because updates bunch up on the way and clocks differ
const KNOCKS = 12, KNOCKS_RATE = 3, REPORTS = 24;        // the same for what one player reports about rivals, and how many reports one update carries
const OFFER_GAP = 1000;

interface Peer {
  id: string;
  said: PeerPresence | null;                             // its latest valid presence
  heard: number;                                         // when that last changed, my clock
  gone: number;                                          // when the link dropped it, 0 while it is there
  echoed: number;                                        // when I last sent my echo for it
  finishMs: number | null;                               // first time it gave for the current race
  emotes: number;                                        // its emote counter, -1 before the first presence
  tokens: number; tokensAt: number;                      // how many emotes it may still show
  acted: number;                                         // number of its last action I dealt with, -1 before the first presence
  acts: Bucket; knocks: Bucket;
  reported: string;                                      // its list of hits as far as all of it is taken in
  clock: PeerClock; ride: Playback;
}
interface Bucket { left: number; at: number }
/** Takes one from a bucket that holds `most` and gets `rate` a second. False when it is empty. */
function take(b: Bucket, now: number, most: number, rate: number): boolean {
  b.left = Math.min(most, b.left + (now - b.at) * rate / 1000); b.at = now;
  return b.left >= 1 && b.left-- > 0;
}
type Race = Omit<RaceWire, 'at'>;

const sameLook = (a: Appearance, b: Appearance) => (Object.keys(a) as (keyof Appearance)[]).every((k) => a[k] === b[k]);
const sameRace = (a: Race, b: Race) => a.phase === b.phase && a.id === b.id && a.seed === b.seed
  && (Object.keys(a.settings) as (keyof RaceSettings)[]).every((k) => a.settings[k] === b.settings[k])
  && a.entrants.length === b.entrants.length && a.entrants.every((id, i) => id === b.entrants[i]);

const sameKnocks = (a: readonly Knock[], b: readonly Knock[]) => a === b || (a.length === b.length && a.every((k, i) => k.bot === b[i].bot && k.t === b[i].t && k.hits === b[i].hits));

export function createMultiplayer(opts: MultiplayerOptions, find: () => Promise<Transport>): Multiplayer {
  const env = opts.env ?? browserEnv;
  const countdownMs = int(opts.countdownMs, 1000, 15000, 5000), stragglersMs = int(opts.stragglersMs, 0, 600000, 90000);
  const idle = (settings: RaceSettings): Race => ({ phase: 'lobby', id: '', seed: 0, settings, entrants: [] });

  /* ---------- events: collected while the state changes, told when it is consistent again ---------- */

  const listeners: { [K in keyof MultiplayerEvents]: Set<MultiplayerEvents[K]> } = {
    status: new Set(), players: new Set(), joined: new Set(), left: new Set(), race: new Set(), finish: new Set(), emote: new Set(), action: new Set(), notice: new Set(),
  };
  const news: (() => void)[] = [];
  let telling = false;
  function tell<K extends keyof MultiplayerEvents>(ev: K, ...args: Parameters<MultiplayerEvents[K]>): void {
    news.push(() => {
      for (const fn of [...listeners[ev]]) {
        try { (fn as (...a: Parameters<MultiplayerEvents[K]>) => void)(...args); } catch (e) { console.error(e); }
      }
    });
  }
  function flush(): void {
    if (telling) return;
    telling = true;
    for (let i = 0; i < 1000 && news.length; i++) news.shift()!();
    telling = false;
  }

  /* ---------- state ---------- */

  let link: NetLink | null = null, visit = 0, stops: (() => void)[] = [];
  let giveUp: (() => void) | null = null;                // ends a join() that is still waiting
  let status: Multiplayer['status'] = 'offline', kind: Multiplayer['kind'] = 'local', room = '', selfId = '';
  let me: Profile = { name: NAMELESS, look: decodeLook(null) };
  let join = 1, ready = false, finishMs: number | null = null;
  let term = 0, topTerm = 0, hostId = '', vacant = 0;    // my own claim, highest claim seen, who I follow, since when nobody claims
  let race = idle(cleanSettings(opts.settings, USUAL));
  let startAt = 0, started = false, firstFinish = 0, allDone = 0, idleSince = 0, raceSince = -Infinity;
  let timed = false;                                     // startAt rests on a round trip to a host, not on a guess
  let raceView: RaceView = { ...race, startAt: 0, knocks: [] };
  let players: ReadonlyMap<string, PlayerView> = new Map();
  const peers = new Map<string, Peer>();
  let greeted = false;                                   // false until the people already here are listed
  let touched = true, dirty = true, warned = false;
  let ticked = 0, published = -Infinity, syncUntil = -Infinity, reunionUntil = -Infinity, viewsAt = -Infinity;
  let cancelGo: (() => void) | null = null;
  let rodeAt = -Infinity, lostAt = -Infinity, sentRider: number[] | null = null, packed: number[] | null = null, saidStatus = '';
  let emoteCount = 0, emoteRing: number[] = [], emoteTokens = 4, emoteAt = 0;
  let echoes: unknown[] = [], echoesAt = -Infinity;
  let actions = 0, ring: unknown[][] = [];               // how many I did, and the latest of them for the others, newest first
  let acts: Bucket = { left: ACTS, at: -Infinity };
  let knocks: readonly Knock[] = [], seen: readonly Knock[] = [];        // hits a host has taken in, and those I reported
  let lack: readonly Knock[] = [], lackFrom: unknown[] = [];             // what the host's list lacks, and what that was worked out from
  let offeredAt = -Infinity;

  const setStatus = (s: Multiplayer['status']) => { if (s !== status) { status = s; tell('status', s); } };
  const isHost = () => term > 0 && hostId === selfId;
  const here = (p: Peer, now: number) => p.said !== null && !p.gone && now - p.heard < QUIET;
  const older = (a: { join: number; id: string }, b: { join: number; id: string }) => a.join - b.join || (a.id < b.id ? -1 : 1);
  const self = () => ({ join, id: selfId, term, busy: race.phase !== 'lobby' });

  function myStatus(now: number): PlayerStatus {
    if (race.phase === 'lobby') return ready ? 'ready' : 'lobby';
    if (finishMs !== null) return 'finished';
    const due = race.phase !== 'results' && race.entrants.includes(selfId) && now < startAt + 10000;
    return due || now - rodeAt < 2500 ? 'riding' : 'watching';
  }

  /* ---------- hearing ---------- */

  function hear(id: string, raw: unknown, now: number): void {
    let peer = peers.get(id);
    if (!peer) {
      if (peers.size >= PEER_CAP || !isId(id) || id === selfId) return;
      peer = {
        id, said: null, heard: now, gone: 0, echoed: -Infinity, finishMs: null, emotes: -1, tokens: 5, tokensAt: now,
        acted: -1, acts: { left: HEARD, at: now }, knocks: { left: KNOCKS, at: now }, reported: '',
        clock: createPeerClock(), ride: createPlayback(),
      };
      peers.set(id, peer);
      syncUntil = now + SYNC_TIME;
    }
    if (peer.gone) { peer.gone = 0; syncUntil = now + SYNC_TIME; }
    const said = decodePresence(raw, selfId), was = peer.said;
    if (!said) {
      if (foreignVersion(raw) && !warned) { warned = true; tell('notice', 'Someone here runs another version of the game. Reload the page to ride together.'); }
      return;
    }
    peer.said = said;
    if (said.t !== was?.t) { peer.heard = now; peer.clock.heard(now, said.t); }
    if (!Number.isNaN(said.echo)) peer.clock.echoed(said.echo);
    peer.ride.push(said.states, now);
    if (!was || was.status !== said.status || was.name !== said.name || was.term !== said.term || was.join !== said.join
      || was.finish?.ms !== said.finish?.ms || was.finish?.race !== said.finish?.race || !sameLook(was.look, said.look)) touched = true;

    const { count, ids } = said.emotes, fresh = peer.emotes < 0 ? 0 : count - peer.emotes;
    peer.emotes = count;
    peer.tokens = Math.min(5, peer.tokens + (now - peer.tokensAt) / 300); peer.tokensAt = now;
    const view = players.get(id);
    for (let i = Math.min(fresh, ids.length) - 1; i >= 0 && view && peer.tokens >= 1; i--, peer.tokens--) tell('emote', view, ids[i]);
    if (peer.acted < 0) peer.acted = said.actions?.count ?? 0;           // what happened before we met is over
    hearActions(peer, now);
  }

  /** Tells what this peer did since the last time. Those of a race I have not heard of yet wait until I have. */
  function hearActions(peer: Peer, now: number): void {
    const a = peer.said?.actions, view = players.get(peer.id);
    if (!a || a.count <= peer.acted || a.race !== race.id || !view) return;
    for (let i = Math.min(a.count - peer.acted, a.ring.length) - 1; i >= 0; i--) {
      const act = unpackAction(a.ring[i], a.count - i);
      if (act && take(peer.acts, now, HEARD, HEARD_RATE)) tell('action', view, act);
    }
    peer.acted = a.count;
  }

  function onPeers(change: PeerChange): void {
    if (!link) return;
    const now = env.now(), all = link.peers();
    for (const id of change.left) { const p = peers.get(id); if (p && !p.gone) { p.gone = now; touched = true; } }
    for (const id of change.joined) hear(id, all.get(id), now);
    for (const id of change.updated) hear(id, all.get(id), now);
    // In a hidden tab messages still arrive when timers hardly run.
    if (now - ticked > 3 * TICK) tick();
  }

  /* ---------- host ---------- */

  function findHost(now: number): void {
    if (!link?.connected()) return;                      // cut off: nobody to compare with, keep what we know
    // Someone who found an empty looking room and claimed it must not wipe out the race of a host who shows up a moment later.
    const leads = (a: ReturnType<typeof self>, b: typeof a) => (b.term - a.term || Number(b.busy) - Number(a.busy) || older(a, b)) < 0;
    let claim = term > 0 ? self() : null, rank = 0, strangers = 0;
    for (const p of peers.values()) {
      if (!p.said && !p.gone && now - p.heard < 1500) strangers++;       // just arrived and has not spoken yet
      if (!here(p, now)) continue;
      const other = { join: p.said!.join, id: p.id, term: p.said!.term, busy: (p.said!.race?.phase ?? 'lobby') !== 'lobby' };
      if (other.term > 0 && (!claim || leads(other, claim))) claim = other;
      if (older(other, self()) < 0) rank++;
    }
    if (claim) {
      topTerm = Math.max(topTerm, claim.term);
      vacant = 0;
      if (claim.id !== selfId && term) { term = 0; dirty = true; }
      if (claim.id !== hostId) { hostId = claim.id; touched = true; }
      return;
    }
    vacant ||= now;
    const company = strangers > 0 || [...peers.values()].some((p) => here(p, now));
    const patience = now < reunionUntil ? REUNION : company ? 400 : 0;
    if (now - vacant < patience + (rank + strangers) * TURN) return;
    const follows = hostId !== '';
    term = topTerm = Math.min(MAX_TERM, topTerm + 1);
    hostId = selfId; vacant = 0; touched = dirty = true;
    if (started && race.phase === 'countdown') race = { ...race, phase: 'racing' };
    if (follows && players.size > 1) tell('notice', 'You are the host now.');
  }

  /* ---------- race ---------- */

  function setRace(next: Race): void {
    if (next.id !== race.id) {
      ready = started = false; finishMs = null; firstFinish = allDone = idleSince = 0; rodeAt = lostAt = -Infinity; ring = []; knocks = seen = [];
      for (const p of peers.values()) { p.finishMs = null; p.reported = ''; }
      raceSince = env.now();
      if (next.id) syncUntil = raceSince + SYNC_TIME;
    }
    race = next; touched = dirty = true;
  }

  function followRace(now: number, dt: number): void {
    const host = hostId === selfId ? undefined : peers.get(hostId), told = host?.said?.race;
    if (!host || !told || host.gone || (told.id !== race.id && now - raceSince < RACE_GAP)) return;
    // Bounded, so that no host can hold the others in an endless countdown or hand them an absurd race clock.
    const at = told.phase === 'lobby' ? 0 : Math.max(now - 3600000, Math.min(now + 20000, told.at - host.clock.offset(now)));
    const other = told.id !== race.id, off = at - startAt;
    if (other || !sameRace(told, race)) setRace({ phase: told.phase, id: told.id, seed: told.seed, settings: told.settings, entrants: told.entrants });
    // Better estimates move the start by hair's breadths: quickly before it, at 1 % afterwards.  In one step only while
    // it is a guess, which lasts a moment for somebody who just came in, and when nobody can tell.
    if (other || !timed || Math.abs(off) > 1000 || (Math.abs(off) > 30 && myStatus(now) !== 'riding')) startAt = at;
    else startAt = approach(startAt, at, dt * (now < startAt - 300 ? 0.25 : 0.01));
    timed ||= host.clock.roundTrip(now) >= 0;
    // Its list first: where there is no more room, the host decides what is in. What only I know is reported in publish().
    const list = host.said!.knocks;
    if (list?.race === race.id && list.list !== host.reported) { host.reported = list.list; knocks = Object.freeze(mergeKnocks(unpackKnocks(list.list, race.settings.bots), knocks)); }
  }

  /** The host takes in what the others and it itself have seen. */
  function collectKnocks(now: number): void {
    let list = mergeKnocks(knocks, seen);
    for (const p of peers.values()) {
      const said = p.said?.knocks;
      if (!said || said.race !== race.id || said.list === p.reported) continue;
      let all = true;
      for (const k of unpackKnocks(said.list, race.settings.bots)) {
        if (hasKnock(list, k)) continue;
        // Too many at once or not yet happened: looked at again on the next tick, the report stays until it is in the list.
        if (k.t > now - startAt + 1000 || !take(p.knocks, now, KNOCKS, KNOCKS_RATE)) { all = false; continue; }
        list = mergeKnocks(list, [k]);
      }
      if (all) p.reported = said.list;
    }
    if (list !== knocks) { knocks = Object.freeze(list); dirty = true; }
  }

  /** Hits the host does not list yet, as far as it has room for them. */
  function missing(): readonly Knock[] {
    const said = peers.get(hostId)?.said?.knocks, from = [said?.race === race.id ? said.list : '', knocks, seen];
    if (from.some((v, i) => v !== lackFrom[i])) { lackFrom = from; lack = compare(said); }
    return lack;
  }
  function compare(said: PeerPresence['knocks'] | undefined): readonly Knock[] {
    const known = mergeKnocks(knocks, seen);
    if (!known.length) return known;
    const told = said?.race === race.id ? unpackKnocks(said.list, race.settings.bots) : [];
    return mergeKnocks(told, known).filter((k) => !hasKnock(told, k)).slice(0, REPORTS);
  }

  function runRace(now: number): void {
    if (race.phase !== 'lobby' && !started) {
      if (race.phase === 'results' || now >= startAt) started = touched = true;
      else if (startAt - now < 2 * TICK) { cancelGo?.(); cancelGo = env.after(startAt - now, tick); }    // on the dot, not a tick late
    }
    if (race.phase !== 'lobby') for (const p of peers.values()) {
      const f = p.said?.finish;
      if (p.finishMs === null && f && f.race === race.id && started && f.ms <= now - startAt + 3000) { p.finishMs = f.ms; touched = true; firstFinish ||= now; }
    }
    if (!isHost()) return;
    if (started && race.phase !== 'lobby') collectKnocks(now);
    if (race.phase === 'countdown' && started) setRace({ ...race, phase: 'racing' });
    if (race.phase !== 'racing') return;
    const riding = myStatus(now) === 'riding' || [...peers.values()].some((p) => !p.gone && p.said?.status === 'riding' && p.finishMs === null && now - p.heard < GONE_RIDING);
    allDone = firstFinish && !riding ? allDone || now : 0;
    // Nobody rides and nobody has finished: the riders left, or all sit in hidden tabs. Whoever waits for the next race gets it soon.
    idleSince = riding ? 0 : idleSince || now;
    const staying = now - lostAt < 60000 || race.entrants.includes(selfId) || race.entrants.some((id) => { const p = peers.get(id); return !!p?.said && !p.gone; });
    if ((allDone && now - allDone > 1500) || (idleSince && now - idleSince > (staying ? 120000 : 15000)) || (firstFinish && now - firstFinish > stragglersMs) || now - startAt > RACE_LIMIT) setRace({ ...race, phase: 'results' });
  }

  function showRace(): void {
    const phase = race.phase === 'countdown' || race.phase === 'racing' ? (started ? 'racing' : 'countdown') : race.phase;
    const same = sameRace({ ...race, phase }, raceView);
    const grown = !sameKnocks(knocks, raceView.knocks);
    if (same && !grown && Math.abs(startAt - raceView.startAt) < 0.05) return;
    raceView = { ...race, phase, startAt, settings: { ...race.settings }, entrants: [...race.entrants], knocks: grown ? knocks : raceView.knocks };
    if (!same || grown) tell('race', raceView);
  }

  /* ---------- players ---------- */

  function showPlayers(now: number): void {
    viewsAt = now; touched = false;
    const list: { join: number; id: string; view: PlayerView }[] = [];
    let changed = false;
    const put = (at: number, v: PlayerView) => {
      const old = players.get(v.id);
      const same = old && old.name === v.name && old.status === v.status && old.isHost === v.isHost && old.finishMs === v.finishMs
        && sameLook(old.look, v.look) && (old.ping === v.ping || (Math.min(old.ping, v.ping) >= 0 && Math.abs(old.ping - v.ping) < Math.max(8, old.ping * 0.15)));
      if (same) old.lastSeen = v.lastSeen; else changed = true;
      list.push({ join: at, id: v.id, view: same ? old : v });
      if (!old && !v.isSelf && greeted) tell('joined', v);
      if (v.finishMs !== null && v.finishMs !== old?.finishMs && (old || greeted)) tell('finish', v);
    };
    put(join, {
      id: selfId, name: me.name, look: me.look, status: myStatus(now), isSelf: true, isHost: isHost(), finishMs,
      ping: Math.max(0, Math.round(link?.latency?.() ?? 0)), lastSeen: now,
    });
    for (const p of peers.values()) {
      if (!p.said) continue;
      let s = p.said.status;
      if (race.phase === 'lobby') { if (s !== 'ready') s = 'lobby'; }
      else if (p.finishMs !== null) s = 'finished';
      else if (s === 'lobby' || s === 'ready') s = race.entrants.includes(p.id) && !started ? 'riding' : 'watching';
      put(p.said.join, {
        id: p.id, name: p.said.name, look: p.said.look, status: s, isSelf: false, isHost: p.id === hostId, finishMs: p.finishMs,
        ping: Math.round(p.clock.roundTrip(now)), lastSeen: p.heard,
      });
    }
    list.sort(older);
    const next = new Map(list.map((e) => [e.id, e.view]));
    for (const [id, view] of players) if (!next.has(id) && !view.isSelf) { changed = true; tell('left', view); }
    if (!changed && next.size === players.size) return;
    players = next;
    tell('players', players);
  }

  function dropSilent(now: number): void {
    for (const p of peers.values()) {
      const silent = now - p.heard > (p.said?.status === 'riding' ? GONE_RIDING : GONE);
      if (p.gone ? now >= Math.min(reunionUntil, p.gone + REUNION) : silent) {
        // Silent but still listed by the link: keep the entry, a sign of life brings the player back.
        // a rider whose line broke, not one who left: the race waits a while for him
        if (p.said?.status === 'riding' && race.entrants.includes(p.id) && (!p.gone || p.gone - p.heard > 3000)) lostAt = now;
        if (p.gone) peers.delete(p.id); else p.said = null;
        touched = true;
      }
    }
  }

  /* ---------- saying ---------- */

  /** My transit figures for a few peers at a time, longest waiting first, so that a full room stays a small message. */
  function nextEchoes(now: number): unknown[] {
    if (now - echoesAt < ECHO_GAP && now >= syncUntil) return echoes;
    echoesAt = now;
    const due = [...peers.values()].filter((p) => !p.gone && !Number.isNaN(p.clock.transit(now))).sort((a, b) => a.echoed - b.echoed).slice(0, ECHOES);
    for (const p of due) p.echoed = now;
    return echoes = due.flatMap((p) => [p.id, round1(p.clock.transit(now))]);
  }

  function publish(now: number): void {
    if (!link) return;
    published = now; dirty = false; saidStatus = myStatus(now);
    const out: Record<string, unknown> = { v: PROTOCOL, t: round1(now), j: join, n: me.name, l: encodeLook(me.look), s: saidStatus };
    if (isHost()) { out.h = term; out.r = encodeRace({ ...race, at: startAt }); }
    if (finishMs !== null) out.f = [race.id, finishMs];
    if (ring.length) out.a = [race.id, actions, ...ring];
    const hits = race.phase === 'lobby' ? [] : isHost() ? knocks : missing();
    if (hits.length) out.k = [race.id, packKnocks(hits)];
    if (emoteCount) out.m = [emoteCount, ...emoteRing];
    const e = nextEchoes(now);
    if (e.length) out.e = e;
    if (packed && now - rodeAt < 2500) out.p = packed;
    link.set(out);
  }

  /** Keeps an open room on the list for as long as I am its host. */
  function offer(now: number): void {
    const open = isHost() && race.settings.open && link!.connected();
    if (open ? now - offeredAt < OFFER_GAP : offeredAt === -Infinity) return;
    offeredAt = open ? now : -Infinity;
    link!.announce?.(open ? { v: PROTOCOL, code: room, host: me.name, riders: players.size, mode: race.settings.mode, time: race.settings.time, phase: raceView.phase } : null);
  }

  function tick(): void {
    if (!link) return;
    const now = env.now(), slept = now - ticked;
    if (slept > 2500) {                                  // the page was frozen: everybody looks silent, but it was me
      for (const p of peers.values()) p.heard = Math.max(p.heard, now - QUIET + 1500);
      syncUntil = now + SYNC_TIME;
    }
    ticked = now;
    dropSilent(now);
    findHost(now);
    followRace(now, Math.min(slept, 250));
    runRace(now);
    for (const p of peers.values()) hearActions(p, now);
    if (myStatus(now) !== saidStatus) touched = dirty = true;
    if (touched || now - viewsAt > 1000) showPlayers(now);
    showRace(); offer(now);
    if (dirty ? now - published >= MIN_GAP : now - published >= (now < syncUntil ? SYNC_BEAT : BEAT)) publish(now);
    flush();
  }

  /* ---------- coming and going ---------- */

  function begin(l: NetLink, code: string): void {
    const now = env.now();
    link = l; room = code; selfId = l.selfId;
    for (const [id, raw] of l.peers()) hear(id, raw, now);
    join = Math.min(1e9, 1 + Math.max(0, ...[...peers.values()].map((p) => p.said?.join ?? 0)));
    ticked = now; syncUntil = now + SYNC_TIME; touched = dirty = true;
    setStatus(l.connected() ? 'online' : 'reconnecting');
    stops = [
      l.onPeers(onPeers),
      l.onConnection((up) => {
        const t = env.now();
        if (up) {
          if (l.selfId !== selfId) selfId = l.selfId;
          for (const p of peers.values()) p.heard = t;
          reunionUntil = t + REUNION; syncUntil = t + SYNC_TIME; dirty = touched = true; vacant = 0;
          tell('notice', 'Back in the room.');
        } else tell('notice', 'Connection lost. Trying to get back in.');
        setStatus(up ? 'online' : 'reconnecting');
        tick();
      }),
      l.onEnd?.((why) => { void end(); tell('notice', why); flush(); }) ?? (() => {}),
      env.every(TICK, tick),
    ];
    tick();
    greeted = true;
  }

  async function end(): Promise<void> {
    visit++;
    giveUp?.(); giveUp = null;
    const old = link;
    link = null;
    for (const stop of stops) stop();
    stops = []; peers.clear(); players = new Map(); news.length = 0;
    room = selfId = hostId = saidStatus = ''; join = 1; term = topTerm = vacant = 0;
    greeted = warned = started = timed = ready = false; touched = dirty = true;
    published = echoesAt = reunionUntil = -Infinity; echoes = [];
    cancelGo?.(); cancelGo = null;
    sentRider = packed = null; emoteCount = 0; emoteRing = []; actions = 0; offeredAt = -Infinity;
    setRace(idle(race.settings)); startAt = 0; raceSince = syncUntil = -Infinity; raceView = { ...race, startAt: 0, knocks: [] };
    setStatus('offline');
    flush();
    await old?.close();
  }

  function setProfile(p: Profile): void {
    me = { name: cleanName(p?.name), look: decodeLook(encodeLook(p?.look)) };
    touched = dirty = true;
  }

  const cancelled = () => Object.assign(new Error('Left before the room opened.'), { name: 'AbortError' });

  return {
    get status() { return status; },
    get kind() { return kind; },
    get room() { return room; },
    get selfId() { return selfId; },
    get isHost() { return isHost(); },
    get players() { return players; },
    get race() { return raceView; },

    async join(code, profile) {
      const clean = cleanRoomCode(code);
      if (!clean) throw new Error('That does not look like a room code.');
      const left = end(), turn = visit;
      setProfile(profile);
      setStatus('connecting'); flush();
      const enter = async () => {
        await left;
        const transport = opts.transport ?? await find();
        if (turn !== visit) return;
        kind = transport.kind;
        const l = await transport.open(clean);
        if (turn !== visit) return void l.close();
        if (l.peers().size >= MAX_PLAYERS) { void l.close(); throw new Error('This room is full.'); }
        begin(l, clean);
      };
      try {
        // Whoever changes their mind is free at once, however long the room takes to open.
        await Promise.race([new Promise<never>((_, fail) => { giveUp = () => fail(cancelled()); }), enter()]);
      } catch (e) {
        if (turn === visit) { setStatus('offline'); flush(); }
        throw e;
      }
    },
    leave: end,

    setProfile,
    setReady(on) { if (race.phase === 'lobby' && ready !== !!on) { ready = !!on; touched = dirty = true; } },
    setSettings(s) {
      if (!isHost() || race.phase === 'countdown' || race.phase === 'racing') return;
      const settings = cleanSettings(s, race.settings);
      if ((Object.keys(settings) as (keyof RaceSettings)[]).some((k) => settings[k] !== race.settings[k])) { setRace({ ...race, settings }); tick(); }
    },
    startRace() {
      if (!isHost() || race.phase === 'countdown' || race.phase === 'racing') return;
      const now = env.now(), entrants = [selfId, ...[...peers.values()].filter((p) => here(p, now)).map((p) => p.id)].slice(0, MAX_PLAYERS);
      for (let i = entrants.length - 1; i > 0; i--) { const k = Math.floor(env.random() * (i + 1)); [entrants[i], entrants[k]] = [entrants[k], entrants[i]]; }
      startAt = now + countdownMs;
      setRace({ phase: 'countdown', id: randomId(env, 6), seed: Math.floor(env.random() * 0x100000000), settings: race.settings, entrants });
      tick();
    },
    backToLobby() {
      if (!isHost() || race.phase === 'lobby') return;
      startAt = 0; setRace(idle(race.settings)); tick();
    },

    sendState(s) {
      if (!link) return;
      const now = env.now();
      rodeAt = now;
      if (now - published < RIDE_GAP) return;
      const q = encodeRider(s);
      if (sentRider && q[0] === sentRider[0]) return;    // the race clock stands still
      packed = packRider(q, sentRider && Math.abs(q[0] - sentRider[0]) < 5000 ? sentRider : null);
      sentRider = q;
      publish(now);
    },
    finish(timeMs) {
      if (!link || !started || finishMs !== null || !Number.isFinite(timeMs) || timeMs <= 0) return;
      finishMs = Math.round(timeMs); firstFinish ||= env.now(); touched = dirty = true;
      tick();
    },
    emote(id) {
      if (!link) return;
      const now = env.now();
      emoteTokens = Math.min(4, emoteTokens + (now - emoteAt) / 400); emoteAt = now;
      const view = players.get(selfId);
      if (emoteTokens < 1 || !view) return;
      emoteTokens--; emoteCount++; dirty = true;
      emoteRing = [int(id, 0, 63), ...emoteRing].slice(0, EMOTE_RING);
      tell('emote', view, emoteRing[0]);
      tick();
    },
    act(a) {
      const now = env.now(), clean = link && cleanAction(actions + 1, a?.kind, a?.t, a?.target, a?.a, a?.b);
      // The others would not listen to more than this, so it is not said either.
      if (!clean || !take(acts, now, ACTS, ACTS_RATE)) return;
      actions++; dirty = true;
      ring = [packAction(clean), ...ring].slice(0, ACTION_RING);
      while (ring.length > 1 && JSON.stringify(ring).length > ACTION_BYTES) ring.pop();
    },
    knock(k) {
      const clean = link && race.phase !== 'lobby' && cleanKnock(k, race.settings.bots);
      if (!clean || seen.length >= MAX_KNOCKS || hasKnock(seen, clean)) return;
      seen = [...seen, clean]; dirty = true;
    },
    async openRooms() {
      try { return cleanOpenRooms(await ((opts.transport ?? await find()) as NetTransport).rooms?.()); } catch { return []; }
    },
    sample(id, now, out: RiderNetState) {
      return peers.get(id)?.ride.sample(now, out, opts.lead && started ? startAt : undefined) ?? null;
    },
    heard: id => peers.get(id)?.ride.last ?? null,
    on(ev, fn) {
      const own = ((...args: unknown[]) => (fn as (...a: unknown[]) => void)(...args)) as typeof fn;
      listeners[ev].add(own);
      return () => { listeners[ev].delete(own); };
    },
  };
}
