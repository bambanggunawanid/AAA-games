/** The game around the simulation: title film, rider screen, lobby, countdown, ride and results, alone or with friends.
 *  `step` moves everything on by one frame and `paint` draws it; the page calls both, tests may call the first much more often. */
import type { AudioFrame, GameAudio } from '../audio/types.ts';
import type { Engine } from '../engine/engine.ts';
import type { RiderView } from '../engine/riders.ts';
import { type V3, clamp, mix, smooth } from '../engine/math.ts';
import { qualityFor } from '../engine/quality.ts';
import { createRoadView, type RoadView } from '../game/ahead.ts';
import { gridSpot, newNetState } from '../game/bots.ts';
import { createChaseCamera, type ChaseCamera } from '../game/camera.ts';
import { exactly, reshape, type Passing } from '../game/manners.ts';
import { rehearse } from '../game/fallen.ts';
import { createHazards, type Hazards } from '../game/obstacles.ts';
import { createFilm, type Film } from '../game/film.ts';
import type { Command, Input } from '../game/input.ts';
import { createWatch, type Watch } from '../game/others.ts';
import { blankRider } from '../game/rider.ts';
import { createSession, type SessionPlus } from '../game/session.ts';
import { asRoad } from '../game/track.ts';
import type { CameraPose, CarView, Controls, GameEvent, Obstacle, OtherRider, RiderState, Track } from '../game/types.ts';
import { TrackFlag } from '../game/types.ts';
import { Gear, characterOf, isAlien, usualLook } from '../game/roster.ts';
import { USUAL } from '../net/protocol.ts';
import { cleanName, cleanRoomCode, createMultiplayer, makeRoomCode, onlineAvailability } from '../net/index.ts';
import { RiderFlags, type Appearance, type Multiplayer, type RaceSettings, type RiderNetState } from '../net/types.ts';
import { edges } from '../ui/edges.ts';
import type { GameUi, ResultRow, Settings, UiActions, UiModel } from '../ui/types.ts';
import { cleanAddress, type Nearby } from './nearby.ts';
import { createClip, type Clip } from './clip.ts';
import { createCoach } from './coach.ts';
import { type Team, createEar, fightHud, teamOf, tell } from './fight.ts';
import { host } from './host.ts';
import { rivalLook } from './looks.ts';
import { createRattle } from './rattle.ts';
import type { Stage } from './stage.ts';
import type { Saved } from './store.ts';
import { createTimes, served } from './times.ts';
import { type Choice, COURSE, choose, judge, letter, roomOn, words } from './bench.ts';
import { type Trial, createTrial, phoneFacts } from './trial.ts';
import { version } from '../../package.json';

export interface World { engine: Engine; stage: Stage; track: Track; /** Longer once the later part of the land is in the picture. */ readonly obstacles: Obstacle[] }
export interface Parts { canvas: HTMLCanvasElement; ui: GameUi; audio: GameAudio & { stream?(): MediaStream | null }; input: Input; model: UiModel; store: { data: Saved; save(): void }; mobile: boolean; /** Inside the Android app: rooms on phones. */ nearby?: Nearby | null }
export interface Game {
  actions: UiActions;
  /** The world is loaded: open the title, or the room the link leads to. */
  enter(w: World, invited: string): void;
  step(now: number, dt: number): void; paint(): void; hidden(): void;
  readonly state: { screen: string; ride: SessionPlus | null; net: Multiplayer; clock: number; film: Film | null };
}

interface Ride {
  id: string; online: boolean; seed: number; mode: 0 | 1; time: 0 | 1; skills: boolean; rockets: boolean; won: Team | null; unlocked: string[]; session: SessionPlus; camera: ChaseCamera; road: RoadView; bots: number;
  clock: number; count: number; intro: number; over: number; shown: boolean; /** The race ended before this rider did: rolling on over the line counts no more. */ closed: boolean; best: boolean; slow: number; crash: UiModel['crash'];
  /** What this ride takes for solid. */ firm: Hazards; /** Who is or was in it, also after leaving. */ who: Map<string, number>; people: Map<string, OtherRider>; /** Finishers, kept in the results also when they have left. */ done: Map<string, ResultRow>; list: OtherRider[]; rows: ResultRow[]; rowsAt: number;
}
/** The window, and how often it has changed. It is asked when the browser says so and once a second, for some phones tell the new size late after they were turned, but not in every picture: before a browser answers it lays out the page. */
const view = { w: 16, h: 9, n: 0 }, measure = () => { const w = globalThis.innerWidth || 16, h = globalThis.innerHeight || 9; if (w !== view.w || h !== view.h) { view.w = w; view.h = h; view.n++; } }; measure(); globalThis.addEventListener?.('resize', measure);
/** Its width / its height. */
const shape = () => view.w / view.h;
const FEET = 3.2808, IDLE: Controls = { steer: 0, tuck: false, brake: false, slide: false }, EMOTES = ['waves', 'cheers', 'points down the road', 'laughs'];
const RIVALS = 3, LATE = 60000, LAST_CALL = 150000, FULL = 16;
/** The sound is told what happens at most forty times a second, s. It eases over from one word to the next by itself. */
const HEAR = 0.024;
/** So long the picture of a ride goes on being drawn after it has been paused, s. */
const REST = 0.8;

export function createGame(p: Parts): Game {
  const { ui, audio, input, model: m, store, nearby } = p, saved = store.data, net = createMultiplayer({ lead: true, stragglersMs: LAST_CALL, transport: nearby?.transport }), coach = createCoach(saved.learned, store.save), times = createTimes(() => { m.fastest = times.top; }, nearby ? c => served(c, nearby.times, true) : undefined), calm = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)');
  let w: World, film: Film | null = null, ride: Ride | null = null, spectator: { camera: ChaseCamera; state: RiderState; id: string } | null = null, seat: { id: string; race: Watch } | null = null;
  let time = 30, now = performance.now(), last = 0, told = 0, pictures = 0, hudOn = true, held = false, stood = 0, skipped = '', notice = '', joining = false, inRoom = false, soundT = 0, fade = 0, cut = true, sea = 0.3, trees = 0, mood = '', stands = 0, stoodAs = '';
  const pose: CameraPose = { x: 0, y: 0, z: 0, tx: 0, ty: 0, tz: 1, roll: 0, fov: 1, focus: 6, aperture: 0 }, views: RiderView[] = [], hero: V3 = [0, 0, 0]; let cars: readonly CarView[] = [], pace = 0, frameDt = 0;
  const clip: Clip = createClip(p.canvas, 30, r => ui.toast(r.text)), page = document.querySelector<HTMLMetaElement>('meta[name="duskline-page"]')?.content;

  /* ---------- small helpers ---------- */
  const roadUp = (s: number, x: number, z: number): V3 => { const at = w.track.project(x, z, s), r = w.track.at(at.s), over = Math.abs(at.d) - (at.d < 0 ? r.hwl : r.hwr), k = 1 - smooth(1, 6, over); return [r.nx * k, 1 + (r.ny - 1) * k, r.nz * k]; };
  const isIn = (...s: string[]) => s.includes(m.screen);
  const sound = (c: Parameters<GameAudio['cue']>[0], o?: Parameters<GameAudio['cue']>[1]) => audio.cue(c, o);
  const music = (s: 'off' | 'title' | 'ride' | 'results') => { if (s !== mood) { mood = s; audio.music(s); } };
  const open = (s: UiModel['screen']) => { m.screen = s; m.paused = false; input.active = s === 'ride'; if (s !== 'ride') input.release(); };
  /** What stands beside the road. It grows once, when the rest of the land has arrived, also in the middle of a ride. */
  let solid: Hazards | null = null, solidOf: Obstacle[] | null = null; const firm = (): Hazards => { const o = w.obstacles; if (o !== solidOf) { solidOf = o; solid = createHazards(o); } return solid!; };
  const beside: Hazards = { near: (x, z) => solid!.near(x, z), under: (x, z) => solid!.under(x, z), hit: (x, y, z, r) => solid!.hit(x, y, z, r) };
  /** A camera behind a rider that knows about it, and about the cars that come. */
  let dry: Iterator<void, unknown> | null | undefined;
  /** Goes on with the falls that nobody sees (rehearse), for `ms` milliseconds; false once they are over. */
  function practise(ms: number): boolean {
    if (dry === null) return false; if (!dry) { firm(); dry = rehearse(asRoad(w.track), w.engine.shared.land, beside, w.engine.shapes); }
    for (const until = performance.now() + ms; performance.now() < until;) if (dry.next().done) { dry = null; return false; } return true;
  }
  const follow = (cars?: Passing) => { firm(); return createChaseCamera(w.track, w.engine.shared.land, beside, cars); };
  /** What the rivals of this ride wear: chosen once, so that nobody changes clothes when a player comes or goes. */
  const dressed = new Map<string, Appearance>();
  const lookOf = (id: string): Appearance => {
    const pl = net.players.get(id); if (pl) return pl.look; if (!id.startsWith('bot')) return saved.look; let l = dressed.get(id); if (l) return l;
    const i = Number(id.slice(3)) || 0, worn = [saved.look, ...[...net.players.values()].map(p => p.look)], b = ride?.session.bots[i], own = rivalLook(i, worn.map(x => x.shirt));
    if (!b) return own; const usual = usualLook(b.who), twin = worn.some(x => x.who === b.who && x.shirt === usual.shirt);
    // the first two are dressed from the big wardrobe, the others are known by their own clothes unless somebody already wears them
    l = { ...(b.who < 2 ? own : twin && !isAlien(b.who) ? { ...usual, shirt: own.shirt, pants: own.pants, helmet: own.helmet } : usual), who: b.who, gear: b.gear }; dressed.set(id, l); return l;
  };
  const nameOf = (id: string) => (id === 'me' || id === net.selfId ? saved.name : net.players.get(id)?.name ?? ride?.session.bots.find(b => b.id === id)?.name ?? 'Somebody');
  const spotOf = (id: string): { x: number; y: number; z: number } | null => { if (!ride) return null; if (id === 'me' || id === net.selfId) return ride.session.rider; if (id === 'ufo') return ride.session.arena.ufo; const st = ride.session.bots.find(b => b.id === id)?.state ?? ride.people.get(id)?.state; return st ? { x: st.x, y: st.y + 1, z: st.z } : null; };
  const ear = createEar(sound), rattle = createRattle(); let lamp = true, night = false, guarded = false, idle = 0;
  /** Day or night, whatever is on the screen: the ride decides, then the room, then what was ridden last. Clothes are chosen by daylight. */
  function sky(): void { const n = ride ? ride.time === 1 : m.screen === 'lobby' ? net.race.settings.time === 1 : m.screen === 'rider' ? false : m.time === 1; if (n === night) return; night = n; w.engine.night = n; cut = true; fade = 0; }
  const shining = (st: RiderNetState, on = true): RiderNetState => { if (night && on && !(st.flags & RiderFlags.Gone)) st.flags |= RiderFlags.Lamp; return st; };
  const distance = (metres: number) => (saved.settings.units === 'mph' ? `${Math.round(metres * FEET)} ft` : `${Math.round(metres)} m`);

  /** Some pictures only come with a fresh start. An app, or a page on the home screen, has no button to load it again, so it does that by itself the next time the title comes up, as soon as the choice is saved. */
  let stale = false; const fresh = () => { setTimeout(() => location.reload(), 300); }, anew = (text: string) => { stale = host.app || !!globalThis.matchMedia?.('(display-mode: fullscreen), (display-mode: standalone)').matches; ui.toast(stale ? 'The game starts again with this picture when you are back at the title' : text); };

  /* ---------- modes ---------- */
  function toTitle(): void { if (stale) return fresh(); ride = null; spectator = null; music('title'); cut = true; fade = 0; w.stage.clear(); film ??= createFilm(w.track, w.engine.shared.land, 5, w.engine.shared.land.info.shots); film.skip(); open('title'); m.results = null; m.crash = null; m.hud.recording = false; }

  function begin(o: { id: string; online: boolean; seed: number; mode: 0 | 1; time: 0 | 1; skills: boolean; rockets: boolean; bots: number; traffic: 0 | 1 | 2; grid: number; clock: number; intro: number; late?: number; order?: readonly string[] }): void {
    if (!o.online) m.lobby = null;                               // what an earlier attempt to join left behind
    dressed.clear(); ear.clear(); rattle.clear(); w.stage.clear(); m.mode = o.mode; m.time = o.time; lamp = true; if (o.mode) for (const f of ['ufo', 'alien_a', 'alien_b', 'hover', 'gear']) w.engine.shared.need(f);
    const who = new Map([...net.players.values()].map(pl => [pl.id, pl.look.who])), solids = firm(), session = createSession(w.track, w.engine.shared.land, solids, {
      seed: o.seed, bots: o.bots, traffic: o.traffic, gridIndex: o.grid, assist: saved.settings.assist, solo: !o.online, lateMs: o.late, mode: o.mode, who: saved.look.who, gear: saved.look.gear, skills: o.skills, rockets: o.rockets,
      self: o.online ? net.selfId : 'me', order: o.order ?? ['me'], whoOf: id => net.players.get(id)?.look.who ?? who.get(id) ?? 0,
      gearOf: id => lookOf(id).gear, shapes: w.engine.shapes, figure: id => w.stage.riders?.figure(id) ?? null,
    });
    ride = { id: o.id, online: o.online, seed: o.seed, mode: o.mode, time: o.time, skills: o.skills, rockets: o.rockets, won: null, unlocked: [], session, camera: follow(session.traffic), road: createRoadView(w.track), bots: o.bots, clock: o.clock, count: 9, intro: o.intro, over: 0, shown: false, closed: false, best: false, slow: 1, crash: null, firm: solids, who, people: new Map(), done: new Map(), list: [], rows: [], rowsAt: 0 };
    spectator = seat = null; coach.reset(); m.results = null; m.crash = null; m.hud.section = ''; cut = true; fade = 0; music('ride'); open('ride');
    if (saved.rides++ === 0 || saved.rides % 10 === 0) store.save();
  }
  const solo = (again = false, mode: 0 | 1 = m.mode, light: 0 | 1 = m.time): void => {
    const plain = { id: 'solo', online: false, mode, time: light, skills: true, rockets: mode === 1 || saved.unlocks.rockets, bots: mode ? saved.duel : RIVALS, traffic: 1, grid: 0 } as const;
    // the same road, rivals and cars after a restart, so that a line can be practised
    if (again && ride && !ride.online) begin({ ...plain, mode: ride.mode, time: ride.time, rockets: ride.rockets, bots: ride.bots, seed: ride.seed, clock: -1400, intro: 0 });
    else begin({ ...plain, seed: Math.floor(Math.random() * 2 ** 32), clock: -4200, intro: 2900 });
  };

  /* ---------- rooms ---------- */
  function lobbyModel(): void {
    const link = nearby ? nearby.link(net.room) : page && net.kind === 'artifact' ? `${page}#${net.room}` : `${location.origin}${location.pathname}?room=${net.room}`, me = net.players.get(net.selfId);
    m.lobby = { code: net.room, link, phone: nearby?.phone, status: net.status, kind: net.kind, players: [...net.players.values()], isHost: net.isHost, selfReady: me?.status === 'ready', settings: net.race.settings, phase: net.race.phase, canStart: net.status === 'online' && (net.race.phase === 'lobby' || net.race.phase === 'results'), notice: notice || (net.kind === 'local' ? 'No game server answered, so this room only connects tabs of this browser.' : '') };
  }
  const address = (room: string) => { if (nearby) { nearby.keep(room); if (!room) nearby.leave(); return; } if (net.kind === 'artifact') return; try { const u = new URL(location.href); if (room) u.searchParams.set('room', room); else u.searchParams.delete('room'); history.replaceState(null, '', u); } catch { /* embedded pages keep their address */ } };
  /** `mine`: how the room is set when nobody else is in it. Without that it would go on with the settings of the last one. `at`: in the app, on which phone it is, null = on this one. */
  async function enterRoom(code: string, mine: RaceSettings, at: string | null = ''): Promise<void> {
    if (joining) return; joining = true; notice = ''; m.lobby = { code, link: '', status: 'connecting', kind: 'server', players: [], isHost: false, selfReady: false, settings: { ...USUAL }, phase: 'lobby', canStart: false, notice: '' }; if (!isIn('friends')) open('friends');
    try { if (nearby) { await nearby.to(at, saved.name); if (!isIn('friends')) throw Object.assign(new Error('Somewhere else by now.'), { name: 'AbortError' }); } await net.join(code, { name: saved.name, look: saved.look }); inRoom = true; skipped = ''; address(net.room); if (net.isHost) net.setSettings(mine); lobbyModel(); toLobby(); sound('join'); }
    catch (e) { m.lobby = null; m.onlineNote = ''; if ((e as Error).name !== 'AbortError') { ui.toast((e as Error).message || 'The room did not open'); if (isIn('friends')) m.lobby = { code: '', link: '', status: 'offline', kind: 'server', players: [], isHost: false, selfReady: false, settings: { ...USUAL }, phase: 'lobby', canStart: false, notice: (e as Error).message }; } nearby?.leave(); }
    joining = false;
  }
  /** The search that is going on. Whoever asks meanwhile gets the same answer. */
  let looking: Promise<void> | null = null, matching = 0, wish = 0, kept = 0;
  const findRooms = (): Promise<void> => looking ??= (async () => { m.rooms = { ...m.rooms, busy: true }; const list = await net.openRooms().catch(() => []); m.rooms = { ...m.rooms, list, busy: false }; if (m.onlineNote) await online(); })().finally(() => { looking = null; });          // a server that was too slow at the start may answer now
  async function quickMatch(): Promise<void> {
    if (joining || !w || (matching && matching === wish)) return; const mine = matching = ++wish; m.rooms = { ...m.rooms, matching: true }; await findRooms(); if (mine === matching) { matching = 0; m.rooms = { ...m.rooms, matching: false }; }
    if (mine !== wish || joining || inRoom || m.screen !== 'friends') return;                       // the player has thought better of it meanwhile
    const room = m.rooms.list.find(x => x.riders < FULL), open = { ...USUAL, open: true, time: m.time };
    if (room) void enterRoom(room.code, open); else { ui.toast('No open room right now. This is a new one that others can find.'); void enterRoom(makeRoomCode(), open); }
  }
  function toLobby(): void { ride = null; m.results = null; m.crash = null; music('title'); cut = true; fade = 0; w.stage.clear(); open('lobby'); }
  function leaveRoom(): void { inRoom = false; m.lobby = null; address(''); void net.leave(); }

  net.on('joined', pl => { ui.toast(`${pl.name} joined`); sound('join'); });
  net.on('left', pl => { ui.toast(`${pl.name} left`); sound('leave'); ride?.people.delete(pl.id); });
  net.on('finish', pl => {
    if (pl.isSelf || !ride?.online || net.race.id !== ride.id) return; const first = ride.done.size === 0 && ride.session.finished === null;
    ride.done.set(pl.id, { id: pl.id, name: pl.name, timeMs: pl.finishMs, place: 0, score: ride.people.get(pl.id)?.state.score ?? 0, self: false, bot: false, color: pl.look.shirt, note: '' });
    ui.toast(first ? `${pl.name} is at the beach. The race closes in ${Math.floor(LAST_CALL / 60000)}:${String(LAST_CALL / 1000 % 60).padStart(2, '0')}` : `${pl.name} is at the beach`);
  });
  net.on('action', (pl, a) => { if (ride?.online && !pl.isSelf) ride.session.receive(pl.id, a); });
  net.on('emote', (pl, i) => { if (!pl.isSelf) ui.toast(`${pl.name} ${EMOTES[i] ?? 'waves'}`); });
  net.on('notice', t => { ui.toast(t); });
  net.on('status', s => {
    if (s !== 'offline' || !inRoom) return; inRoom = false; m.lobby = null; address('');
    // thrown out in the middle of a race: the ride goes on, only without the others
    if (ride?.online) { ride.online = false; ride.people.clear(); if (m.results) m.results.online = false; else ui.toast('You ride on alone'); } else if (isIn('lobby', 'results')) toTitle();
  });

  /** Follows what the host started, wherever this player is right now. */
  function followRace(): void {
    const r = net.race; lobbyModel();
    if ((r.phase === 'countdown' || r.phase === 'racing') && r.id !== ride?.id && r.id !== skipped) {
      const late = now - r.startAt, mine = r.entrants.indexOf(net.selfId);
      if (late < LATE) begin({ id: r.id, online: true, seed: r.seed, mode: r.settings.mode, time: r.settings.time, skills: r.settings.skills, rockets: r.settings.rockets || r.settings.mode === 1, order: [...r.entrants], bots: r.settings.bots, traffic: r.settings.traffic, grid: mine >= 0 ? mine : r.entrants.length + [...net.players.keys()].indexOf(net.selfId), clock: late, intro: late < -4000 ? 3400 : 0, late: late > 0 ? late + 400 : undefined });
      else { skipped = r.id; notice = 'They are on the road. You ride in the next race.'; if (ride?.online) toLobby(); }
    }
    if (r.phase === 'lobby') { if (skipped) { skipped = ''; notice = ''; } if (ride?.online) toLobby(); }
    if (r.phase === 'results') { notice = ''; if (ride?.online && !ride.shown) showResults(); }
  }

  /* ---------- the ride ---------- */
  function rows(r: Ride): ResultRow[] {
    const s = r.session, out: ResultRow[] = [], waiting = r.online && net.race.phase !== 'results';
    const add = (id: string, name: string, timeMs: number | null, score: number, bot: boolean, me: boolean, gone = false) => { const l = lookOf(id); out.push({ id, name, timeMs, place: 0, score, self: me, bot, color: isAlien(l.who) ? l.helmet : l.shirt, note: gone ? 'Blown off the road' : timeMs === null && !waiting ? 'Not finished' : '', alien: isAlien(l.who) }); };
    add(net.selfId || 'me', saved.name, r.closed ? null : s.finished, s.rider.score, false, true);
    s.bots.forEach((b, i) => { const gone = b.maxHp > 0 && b.hp <= 0; add(b.id, b.name, gone ? null : waiting ? b.finishMs : s.expectedFinish(i), 0, true, false, gone); });
    if (r.online) for (const pl of net.players.values()) if (!pl.isSelf && (pl.finishMs !== null || r.people.has(pl.id))) add(pl.id, pl.name, pl.finishMs, r.people.get(pl.id)?.state.score ?? 0, false, false);
    for (const row of r.done.values()) if (!out.some(x => x.id === row.id)) out.push(row);
    out.sort((a, b) => (a.timeMs ?? 1e12) - (b.timeMs ?? 1e12)); out.forEach((x, i) => { x.place = i + 1; }); return out;
  }
  function showResults(): void {
    const r = ride!; r.shown = true; r.closed = r.session.finished === null; r.rows = rows(r); m.results = { rows: r.rows, timeMs: r.session.finished, best: r.best, topSpeed: r.session.topSpeed, score: r.session.rider.score, online: r.online, isHost: net.isHost, mode: r.mode, won: r.won, team: teamOf(saved.look.who), unlocked: r.unlocked };
    music('results'); m.crash = null; open('results'); if (r.session.finished === null) void times.open();
  }

  /** Whether he is the first is said at once when he rides alone. With others it waits until their times have arrived, or two who cross the line together would both be told so. */
  const HEARD = 0.6;
  function arrived(r: Ride): void { const first = rows(r)[0]?.self; sound(first ? 'win' : 'finish'); w.stage.fireworks(first ? 14 : 7); ui.flash(first ? 'First to the beach' : 'You made it to the beach', '', { tone: 'good', ms: 2600 }); }
  function happened(e: GameEvent, r: Ride): void {
    const rider = r.session.rider; w.stage.happened(e); if (tell(e, { ui, cue: sound, rumble: (a, b, ms) => input.rumble(a, b, ms), name: nameOf, where: spotOf, droneLost: () => guarded && r.session.arena.drone === 0, alien: id => isAlien(lookOf(id).who) })) return;
    for (const n of rattle.of(e, r.clock, e.type === 'thrown' && isAlien(lookOf(e.id).who))) sound(n.cue, n);
    switch (e.type) {
      case 'thud': if (e.id === 'me' && !e.board) input.rumble(smooth(1, 9, e.hard), 0.6 * smooth(1, 6, e.hard), 130); break;
      case 'push': sound('push'); break;
      case 'glove': sound('glove', e); input.rumble(0.1, 0.35, 90); break;
      case 'slide_end': if (e.points > 0) ui.flash(distance(e.metres), `+${e.points}`, { ms: 1300 }); break;
      case 'close_pass': ui.flash(`+${e.points}`, 'Close pass', { tone: 'good' }); sound('close_pass'); break;
      case 'overtake': ui.flash(`Past ${e.name}`, e.points ? `+${e.points}` : '', { tone: 'good', ms: 1400 }); sound('overtake'); break;
      case 'overtaken': ui.toast(`${e.name} got past you`); sound('overtaken'); break;
      case 'draft': ui.flash('Slipstream', `+${e.points}`, { ms: 1200 }); break;
      case 'air': if (e.points) ui.flash('Air', `+${e.points}`, { ms: 1100 }); sound('bump', { gain: clamp(e.seconds, 0.2, 1) }); break;
      case 'section': m.hud.section = e.name; break;
      case 'bump': sound('bump', { gain: e.strength }); input.rumble(e.strength * 0.7, e.strength * 0.4, 110); break;
      case 'knock': sound(e.what === 'bush' || e.what === 'bale' ? 'bush' : 'cone', e); input.rumble(0.35, 0.5, 90); break;
      case 'won': {
        r.won = e.team; if (m.results) m.results.won = e.team; const mine = e.team === teamOf(saved.look.who); sound(mine ? 'win' : 'defeat'); ui.flash(mine ? (e.why === 'wiped' ? 'The road is yours' : 'You beat them to the beach') : 'They win this one', e.team === 'humans' ? 'The aliens go home' : 'The beach belongs to the aliens', { tone: mine ? 'good' : 'bad', ms: 3000 });
        if (!r.online && !isAlien(saved.look.who)) { saved.duel = clamp(saved.duel + (mine ? 1 : -1), 3, 7); store.save(); }
        if (mine) { if (!saved.unlocks.rockets) { saved.unlocks.rockets = true; r.unlocked.push('Rocket launcher in every race'); } if (!saved.unlocks.aliens) { saved.unlocks.aliens = true; r.unlocked.push('Zix and Brugg as riders'); } if (r.unlocked.length) { sound('unlock'); store.save(); m.unlocks = { ...saved.unlocks }; } w.stage.fireworks(10); } break;
      }
      case 'rail': sound('rail', { gain: e.strength, x: e.x, y: e.y, z: e.z }); input.rumble(e.strength, 0.5, 160); break;
      case 'horn': { const c = r.session.cars.find(x => x.id === e.carId); if (c) sound('horn', { x: c.x, y: c.y + 0.8, z: c.z }); break; }
      case 'crash': r.crash = { title: e.title, hint: e.hint }; sound('bump', { gain: 0.9 }); input.rumble(1, 0.8, 420); r.slow = r.online || calm?.matches ? 1 : 0.28; break;
      case 'reset': r.crash = null; w.stage.riders?.jump('me'); cut = true; fade = Math.min(fade, 0.25); break;
      case 'finish': {
        const old = saved.best.timeMs; r.best = old === null || e.timeMs < old; if (r.best) saved.best.timeMs = Math.round(e.timeMs); saved.best.score = Math.max(saved.best.score, rider.score); store.save(); m.best = { ...saved.best };
        void times.submit(saved.name, saved.look.shirt, e.timeMs); if (r.online) net.finish(e.timeMs); r.over = 0.001; sound('cheer', { gain: 0.6 }); if (!r.online) arrived(r); break;
      }
    }
  }

  function rideStep(r: Ride, dt: number, controls: Controls, commands: readonly Command[]): void {
    const s = r.session, stop = m.paused && !r.online; if (!stop) r.slow += (1 - r.slow) * (1 - Math.exp(-dt / (r.slow < 0.5 ? 0.75 : 0.35))); const sdt = stop ? 0 : dt * (r.online ? 1 : r.slow);
    // the start may turn out to lie later than thought (the host's phone slept, a line was late): the ride goes a tenth slower until both agree, for a session takes a clock that jumps back for a new start. A new race always is a new ride
    if (r.online) { const c = now - net.race.startAt; r.clock = r.clock > 0 && c < r.clock ? Math.max(c, r.clock + sdt * 900) : c; } else r.clock += sdt * 1000;
    time += sdt; frameDt = sdt;
    const n = Math.ceil(-r.clock / 1000); if (n !== r.count && n >= 0 && n <= 3 && !stop) { if (n < r.count) { ui.count(n); sound(n ? 'count' : 'go'); } r.count = n; }

    // the rest of the land may have arrived
    const now1 = firm(); if (now1 !== r.firm && s.solids(now1)) r.firm = now1;
    // other people, where the network says they are now
    r.list.length = 0;
    if (r.online) for (const row of r.done.values()) if (row.timeMs !== null) s.finishes(row.id, row.timeMs);
    if (r.online) for (const pl of net.players.values()) {
      if (pl.isSelf) continue; r.who.set(pl.id, pl.look.who); if (pl.finishMs !== null) s.finishes(pl.id, pl.finishMs); let o = r.people.get(pl.id); const state = net.sample(pl.id, now, o?.state ?? newNetState());
      if (!state) { r.people.delete(pl.id); continue; } if (!o) r.people.set(pl.id, o = { id: pl.id, name: pl.name, state, bot: false }); o.state = state; o.name = pl.name; o.news = net.heard(pl.id); r.list.push(o);
    }
    const act = m.paused || r.shown ? IDLE : controls;
    // a new press puts him back: whoever fell out of a slide still holds that key
    if (s.rider.crash && ((act.slide && !held) || commands.includes('confirm'))) s.respawn(); held = act.slide;
    if (!stop) for (const e of s.update(r.clock, act, r.list)) if (!r.shown || e.type === 'reset' || e.type === 'won') happened(e, r);
    const rider = s.rider, a = s.arena, done = s.takeActions(), hits = s.takeKnocks(); shining(rider, lamp); for (const b of s.bots) shining(b.state);
    if (r.online) { for (const x of done) net.act(x); for (const x of hits) net.knock(x); if (net.race.id === r.id) s.setKnocks(net.race.knocks); } guarded = a.drone > 0; w.stage.aim('me', a.ammo > 0 && a.lock !== null && !rider.crash); if (!stop) ear.listen(a, rider); for (const p of w.stage.heard.bursts) sound('firework', { x: p[0], y: p[1], z: p[2] });
    if (!rider.crash) r.crash = null; m.crash = r.shown ? null : r.crash; r.road.update(rider);
    if (r.online) net.sendState(rider);

    /* camera: around the rider during the countdown, then behind him */
    if (!stop || cut) {
      const c = r.camera.update(Math.max(sdt, 1e-4), rider, { fovScale: saved.settings.fov / 60, shake: saved.settings.shake, reduced: calm?.matches ?? false, aspect: shape() }); Object.assign(pose, c); cut ||= r.camera.cut;
      if (r.intro > 0 && r.clock < -900) {
        const u = smooth(-900 - r.intro, -900, r.clock), k = 1 - u, dx = c.x - rider.x, dz = c.z - rider.z, a = Math.atan2(dx, dz) + k * 2.5, d = Math.hypot(dx, dz) * (1 + 0.35 * k), h = c.y - rider.y - 0.45 * k;
        pose.x = rider.x + Math.sin(a) * d; pose.z = rider.z + Math.cos(a) * d; pose.y = Math.max(rider.y + h, w.engine.shared.land.height(pose.x, pose.z) + 0.35); pose.tx = mix(rider.x, c.tx, u * u * u); pose.ty = mix(rider.y + 1.0, c.ty, u * u * u); pose.tz = mix(rider.z, c.tz, u * u * u); pose.focus = d; pose.aperture = 0.5 * k; pose.fov = mix(0.72, c.fov, u);
      }
    }

    /* who is in the picture */
    views.length = 0; views.push({ id: 'me', look: saved.look, state: rider, up: [rider.nx, rider.ny, rider.nz], hero: true, body: s.fallen('me') });
    const others: OtherRider[] = [...s.bots, ...r.list.map(o => ({ ...o, state: s.beside(o, lookOf(o.id).gear) }))].filter(o => !(o.state.flags & RiderFlags.Gone)); for (const o of others) if (!r.camera.blocked(o.state)) views.push({ id: o.id, look: lookOf(o.id), state: o.state, up: roadUp(o.state.s, o.state.x, o.state.z), body: s.fallen(o.id) });
    cars = s.cars; hero[0] = rider.x; hero[1] = rider.y; hero[2] = rider.z; pace = rider.speed;

    /* display */
    const h = m.hud, field = s.place(r.list), t = w.track, span = Math.max(1, t.finish - t.start), along = (x: number) => clamp((x - t.start) / span, 0, 1);
    h.visible = hudOn && !r.shown; h.speed = rider.speed; h.clockMs = s.finished ?? r.clock; h.score = rider.score; h.place = field.place; h.of = field.of; h.road = r.road.road; h.roadHeat = r.road.heat; h.progress = along(rider.s); h.slide = rider.slide; h.tuck = rider.crouch; h.draft = rider.draft; h.recording = clip.on;
    h.others.length = 0; h.tags.length = 0;
    for (const o of others) { const l = lookOf(o.id), alien = isAlien(l.who), color = alien ? l.helmet : l.shirt; h.others.push({ id: o.id, name: o.name, progress: along(o.state.s), color, self: false }); const d = Math.hypot(o.state.x - pose.x, o.state.z - pose.z); if (d < 150 && !r.shown) { const q = w.engine.project([o.state.x, o.state.y + 2.15 - 0.45 * o.state.crouch, o.state.z]); if (q.visible) h.tags.push({ id: o.id, name: o.name, x: q.x, y: q.y, dist: d, color, alien }); } }
    h.others.push({ id: 'me', name: saved.name, progress: h.progress, color: saved.look.shirt, self: true });
    h.lamp = r.time ? { on: lamp } : null;
    const shoving = r.skills || r.mode === 1, alien1 = isAlien(saved.look.who);
    h.fight = r.mode || r.skills || r.rockets || saved.look.gear === Gear.Jet ? fightHud(a, s.bots, saved.look.who, { skill: r.skills, shove: shoving }, rider.s, id => lookOf(id).helmet, id => { const q = spotOf(id), at = q && w.engine.project([q.x, q.y, q.z]); return at && at.visible ? at : null; }, nameOf) : null;
    h.hint = coach.update(sdt, { clock: r.clock, speed: rider.speed, controls: act, worst: r.road.worst, bend: Math.abs(t.at(rider.s + 12).kappa), lying: rider.crash !== null, done: s.finished !== null || m.paused, device: input.device,
      fight: h.fight && { energy: a.energy, ammo: a.ammo, locked: (a.lock?.hold ?? 0) >= 1, crate: a.crates.some(c => c.kind === 'rocket' && c.s > rider.s && c.s < rider.s + 90), beside: shoving && others.some(o => (!r.mode || isAlien(lookOf(o.id).who) !== alien1) && Math.abs(o.state.s - rider.s) < 2.2 && Math.hypot(o.state.x - rider.x, o.state.z - rider.z) < 2.4), bolt: a.shots.some(q => q.kind === 'plasma' && q.to === 'me'), fuel: a.fuel } });

    if (r.over > 0 && !r.shown) { const was = r.over; r.over += dt; if (r.online && was < HEARD && r.over >= HEARD) arrived(r); if (r.over > 3.4) showResults(); }
    if (r.shown && now - r.rowsAt > 250) { r.rowsAt = now; r.rows = rows(r); if (m.results) { m.results.rows = r.rows; m.results.isHost = net.isHost; m.results.score = rider.score; } }
  }

  /* ---------- the speed test: a piece of road again and again, each time without another part of the picture (bench.ts) ---------- */
  let trial: Trial | null = null, facts: ReturnType<typeof phoneFacts> | null = null, chosen: Pick<UiModel, 'mode' | 'time'> = { mode: 0, time: 0 };
  /** What the test has found goes over to the controller here and nowhere else, and is kept for the next start (main.ts). */
  function keep(c: Choice): void { const at = { fps: Math.round(c.rate) || 30, pixels: Math.round(c.pixels / 1e3) / 1e3, step: c.step }; w.engine.begin(at); saved.pace[w.engine.g.gl ? 'gl' : 'gpu'] = at; saved.step = at.step; store.save(); const smooth = ([120, 60, 30] as const).find(a => a <= c.rate * 1.1) ?? 30; if (smooth < saved.settings.smooth) settle({ smooth }); }
  function speedTest(on: boolean): void {
    if (!on) { const was = trial; endTest(); m.speed = null; if (was) { toTitle(); open('settings'); } else if (m.screen === 'speed') open('title'); return; }
    if (!w || ride || trial || inRoom) return; if (stale) { ui.toast('The game starts again with the new picture first. Then it can be measured.'); setTimeout(() => location.reload(), 2500); return; }
    wish++; if (joining) void net.leave(); chosen = { mode: m.mode, time: m.time }; saved.rides--;                                       // nobody has ridden, and what was chosen last stays chosen
    facts = phoneFacts(w.engine, host.version || version); m.speed = { at: 0, says: '', bare: false, done: null };
    begin({ id: 'test', online: false, seed: COURSE.seed, mode: 0, time: 0, skills: true, rockets: false, bots: RIVALS, traffic: 1, grid: 0, clock: COURSE.clock, intro: 0 }); sky(); trial = createTrial(w.engine, w.stage);
  }
  function endTest(): void { if (!trial) return; trial.end(); trial = null; Object.assign(m, chosen); }
  function testStep(commands: readonly Command[]): void {
    const t = trial!, r = ride!; if (commands.includes('pause')) return speedTest(false); const go = t.turn(); if (t.over) return tested(t);
    if (!go) return; m.speed = { at: t.progress, says: t.waits ? 'Fetching the land' : t.stage.says, bare: t.stage.bare, done: null };                       // while only the card works not even the line moves: painting it would cost the card time
    if (go.fresh) { r.clock = COURSE.clock; r.session.update(r.clock, IDLE, []); r.session.put(COURSE.s, COURSE.d, COURSE.v); r.camera.reset(); w.stage.riders?.jump('me'); cut = true; }
    rideStep(r, go.dt, IDLE, []); m.hud.hint = ''; fade = 1; hear(go.dt);
  }
  function tested(t: Trial): void {
    const { engine } = w, { drawn } = engine, r = judge(t.taken), c = engine.quality.lite ? choose(r, { pixels: roomOn(p.canvas.width * p.canvas.height), least: engine.quality.minScale, top: engine.quality.whole ? 3 : 1, aim: saved.settings.smooth }) : null;
    endTest(); if (c) keep(c); toTitle(); void facts!.then(f => { m.speed = { at: 1, says: '', bare: false, done: { ...words(r, c, p.mobile), text: letter(r, { ...f, drawn }, c) } }; open('speed'); });
  }

  /* ---------- standing around: rider screen and lobby ---------- */
  function person(id: string, look: Appearance, at: { s: number; d: number }): RiderView {
    const r = w.track.at(at.s), st = newNetState(); st.x = r.x + r.rx * at.d; st.y = r.y + r.ry * at.d; st.z = r.z + r.rz * at.d; st.s = at.s; st.yaw = Math.atan2(r.tx, r.tz); shining(st); return { id, look, state: st, up: [r.nx, r.ny, r.nz] };
  }
  function studio(dt: number): void {
    // light from the side: the camera stands sixty degrees off the sun and lets the rider fill the right half
    const v = person('me', saved.look, { s: w.track.start + 26, d: 1.6 }), sun = Math.atan2(-0.932, 0.303), a = sun + 1.05 + 0.32 * Math.sin(stood * 0.22), d = 3.5; stood += dt;
    v.state.yaw = a + 0.55; const x = v.state.x, y = v.state.y, z = v.state.z, ex = x + Math.sin(a) * d, ez = z + Math.cos(a) * d, side = shape() > 1 ? 0.95 : 0, rx = Math.cos(a) * side, rz = -Math.sin(a) * side;
    views.length = 0; views.push({ ...v, hero: true }); cars = []; set(ex, Math.max(y + 1.25, w.engine.shared.land.height(ex, ez) + 0.4), ez, x - rx, y + 0.92, z - rz, 0.62, d, 0.55); place(x, y, z);
  }
  function waiting(dt: number): void {
    const list = [...net.players.values()], asRd = asRoad(w.track); stood += dt; views.length = 0; cars = [];
    if (net.race.phase === 'racing' && watch(dt, list.map(q => q.id))) return;
    spectator = seat = null; list.slice(0, 12).forEach((q, i) => { const g = gridSpot(asRd, i); views.push(person(q.id, q.look, { s: g.s, d: g.d * (0.62 + 0.25 * (i >> 1) / 4) })); });
    const r = w.track.at(w.track.start + 5.2), f = w.track.at(w.track.start - 3 - Math.min(5, list.length)), sway = 0.9 * Math.sin(stood * 0.17); set(r.x + r.rx * sway, r.y + 1.15 + 0.12 * Math.sin(stood * 0.23), r.z + r.rz * sway, f.x + f.rx * 0.3, f.y + 0.95, f.z + f.rz * 0.3, 0.86, 6.5, 0.3); place(f.x, f.y, f.z);
  }
  /** Latecomers see the race that is going on: everybody who rides, the cars, and whoever is thrown by one of them. */
  function watch(dt: number, ids: string[]): boolean {
    const { race } = net, clock = now - race.startAt, people: OtherRider[] = []; let lead: OtherRider | null = null;
    for (const id of ids) { const state = net.sample(id, now, newNetState()); if (!state) continue; const o = { id, name: '', bot: false, state, news: net.heard(id) }; people.push(o); if (!(state.flags & RiderFlags.Finished) && state.s > (lead?.state.s ?? -1)) lead = o; }
    if (!lead) return false; const { id } = lead; firm();
    if (seat?.id !== race.id) { seat = { id: race.id, race: createWatch(w.track, w.engine.shared.land, beside, { seed: race.seed, traffic: race.settings.traffic, whoOf: id => lookOf(id).who, gearOf: id => lookOf(id).gear, shapes: w.engine.shapes, figure: id => w.stage.riders?.figure(id) ?? null }) }; spectator = null; }
    for (const e of seat.race.update(clock, people)) { w.stage.happened(e); for (const n of rattle.of(e, clock, e.type === 'thrown' && isAlien(lookOf(e.id).who))) sound(n.cue, n); }
    if (spectator?.id !== id) { spectator = { id, camera: follow(seat.race.traffic), state: blankRider() }; cut = true; } cars = seat.race.cars; const o = spectator.state;
    for (const q of people) { const st = seat.race.drawn(q, lookOf(q.id).gear), body = seat.race.fallen(q.id); views.push({ id: q.id, look: lookOf(q.id), state: st, up: roadUp(st.s, st.x, st.z), body }); if (q === lead) { Object.assign(o, st); o.crash = body ? { cause: 'bend', time: 1, speed: 0, x: st.x, y: st.y, z: st.z, high: body.fall.high } : null; } }
    o.t = clock; o.speed = Math.hypot(o.vx, o.vy, o.vz); o.d = w.track.project(o.x, o.z, o.s).d;
    Object.assign(pose, spectator.camera.update(dt, o, { fovScale: 1, shake: 0.3, reduced: false, aspect: shape() })); cut ||= spectator.camera.cut; place(o.x, o.y, o.z); pace = o.speed; return true;
  }
  const set = (x: number, y: number, z: number, tx: number, ty: number, tz: number, fov: number, focus: number, aperture: number) => { pose.x = x; pose.y = y; pose.z = z; pose.tx = tx; pose.ty = ty; pose.tz = tz; pose.roll = 0; pose.fov = fov; pose.focus = focus; pose.aperture = aperture; };
  const place = (x: number, y: number, z: number) => { hero[0] = x; hero[1] = y; hero[2] = z; pace = 0; };
  function filmStep(dt: number): void {
    film ??= createFilm(w.track, w.engine.shared.land, 5, w.engine.shared.land.info.shots); Object.assign(pose, film.update(dt)); cut ||= film.cut; cars = film.cars;
    views.length = 0; film.riders.forEach((b, i) => views.push({ id: b.id, look: i === film!.star ? saved.look : rivalLook(i, [saved.look.shirt]), state: shining(b.state), up: roadUp(b.state.s, b.state.x, b.state.z), hero: i === film!.star })); const st = film.riders[film.star].state; hero[0] = st.x; hero[1] = st.y; hero[2] = st.z; pace = Math.hypot(st.vx, st.vy, st.vz);
  }

  /* ---------- sound ---------- */
  const frame: AudioFrame = { dt: 0, speed: 0, surface: 'asphalt', roughness: 0.3, slide: 0, slideAngle: 0, lean: 0, crouch: 0, grounded: true, crashed: false, draft: 0, sea: 0, trees: 0, cars: [], riders: [], listener: { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, fx: 0, fy: 0, fz: 1 }, slowmo: 1, inRide: false };
  const groups = () => w.engine.late.flatMap(f => f.clusters ?? []); let fans: ReturnType<typeof groups> | null = null;
  function hear(dt: number): void {
    const l = frame.listener, riding = ride && !m.paused ? ride.session.rider : null, me = riding ?? (views.find(v => v.hero)?.state as RiderState | undefined), dx = pose.tx - pose.x, dy = pose.ty - pose.y, dz = pose.tz - pose.z, k = 1 / (Math.hypot(dx, dy, dz) || 1);
    const near = w.track.project(pose.x, pose.z, me?.s ?? w.track.start), r = w.track.at(near.s), open = r.flags & (TrackFlag.SeaLeft | TrackFlag.SeaRight) ? 0.55 : 0.18, low = Math.exp(-Math.max(0, pose.y - 4) / 45); sea += (clamp(open + low * 0.8, 0, 1) - sea) * (1 - Math.exp(-dt / 1.5)); trees += ((r.flags & TrackFlag.Canopy ? 1 : 0) - trees) * (1 - Math.exp(-dt / 0.7));
    l.x = pose.x; l.y = pose.y; l.z = pose.z; l.fx = dx * k; l.fy = dy * k; l.fz = dz * k; l.vx = me?.vx ?? 0; l.vy = me?.vy ?? 0; l.vz = me?.vz ?? 0;
    frame.dt = dt; frame.speed = pace; frame.slide = me?.slide ?? 0; frame.slideAngle = me?.board ?? 0; frame.lean = me?.lean ?? 0; frame.crouch = me?.crouch ?? 0; frame.surface = riding?.surface ?? 'asphalt'; frame.grounded = riding?.grounded ?? true; frame.crashed = !!riding?.crash; frame.draft = riding?.draft ?? 0;
    frame.roughness = frame.surface === 'asphalt' ? 0.32 : frame.surface === 'concrete' ? 0.22 : 0.9; frame.sea = sea; frame.trees = trees; frame.slowmo = ride && !ride.online ? ride.slow : 1; frame.inRide = m.screen === 'ride' && !m.paused;
    frame.gear = saved.look.gear; frame.jet = riding && riding.flags & RiderFlags.Jet ? 1 : 0; frame.night = night ? 1 : 0; const sky = w.stage.heard; frame.drones = sky.drones; frame.planes = sky.planes; frame.burners = sky.burners; frame.ufo = sky.ufo; if (w.engine.enriched) fans ??= groups(); frame.crowds = (fans ?? []).filter(c => Math.abs(c.x - pose.x) < 150 && Math.abs(c.z - pose.z) < 150);
    frame.cars.length = 0; for (const c of cars) { const g = Math.sin(c.yaw), e = Math.cos(c.yaw); frame.cars.push({ id: `c${c.id}`, kind: c.kind, x: c.x, y: c.y + 0.6, z: c.z, vx: g * c.speed, vy: 0, vz: e * c.speed }); }
    frame.riders.length = 0; for (const v of views) if (v.state !== me) { const q = v.state, d = Math.hypot(q.x - pose.x, q.z - pose.z); if (d < 80) frame.riders.push({ id: v.id, x: q.x, y: q.y, z: q.z, vx: q.vx, vy: q.vy, vz: q.vz, slide: q.slide, speed: Math.hypot(q.vx, q.vz), gear: v.look.gear }); }
    if (m.paused) { frame.speed = 0; frame.slide = 0; } audio.update(frame);
  }

  /* ---------- the dark edges behind the numbers ---------- */
  const rim = new Float32Array(16); let dark = 0, rimmed = [-1, 0, 0, 0];
  /** They come and go in a third of a second. A film has none: it shows no numbers either. */
  function edging(dt: number): void {
    m.drawn = w.engine.quality.lite && !clip.on; const riding = m.drawn && m.screen === 'ride' && !m.paused, hurt = riding ? m.hud.fight?.hurt ?? 0 : 0; dark = clip.on ? 0 : clamp(dark + (riding ? dt : -dt) / 0.3, 0, 1);
    if (rimmed[0] !== dark || rimmed[1] !== hurt || rimmed[2] !== view.w || rimmed[3] !== view.h) { rimmed = [dark, hurt, view.w, view.h]; w.engine.edges(edges(view.w, view.h, dark * (2 - dark), hurt, rim)); }
  }

  /* ---------- what the interface asks for ---------- */
  const look = (n: string, l: Appearance) => { saved.name = cleanName(n); saved.look = { ...l }; m.name = saved.name; m.look = saved.look; store.save(); if (inRoom) net.setProfile({ name: saved.name, look: saved.look }); };
  function settle(s: Partial<Settings>): void {
    stands = 0; Object.assign(saved.settings, s); m.settings = { ...saved.settings }; store.save(); const v = saved.settings; audio.volumes({ master: v.master, effects: v.effects, music: v.music }); w?.engine.tune(v);
    if (s.quality && w) { const q = qualityFor(w.engine.g.gl && v.quality !== 'least' ? 'low' : v.quality, w.engine.g.adapter, p.mobile), was = w.engine.loaded; stale = false; w.engine.setQuality(q); saved.light = false; store.save(); if (q.lite !== was.lite || q.whole !== was.whole) anew('This picture comes after a reload'); else if (Math.min(q.maxTexture, 2048) > Math.min(was.maxTexture, 2048) || q.terrain > was.terrain + 0.15) anew('Finer textures and terrain come after a reload'); }
    // another share of the pixels or another aim is a new trial: Auto starts from its first guess again
    else if ((s.upscaling || s.smooth) && v.quality === 'auto' && w && !w.engine.quality.lite) { const q = qualityFor('auto', w.engine.g.adapter, p.mobile); if (q.name !== w.engine.quality.name) w.engine.setQuality(q); }
  }
  const quit = () => { if (ride?.online || inRoom) leaveRoom(); toTitle(); }, mute = () => { audio.mute(!audio.muted); ui.toast(audio.muted ? 'Sound off' : 'Sound on'); };
  const torch = () => { if (ride?.time && !ride.shown) { lamp = !lamp; sound('lamp'); } };
  const film1 = () => { if (clip.on) clip.stop(); else if (!clip.start(audio.stream?.())) ui.toast('The picture cannot be filmed here'); };
  const actions: UiActions = {
    ride: (mode = m.mode, light = m.time) => {
      if (!w) return; wish++; if (mode === 1 && isAlien(saved.look.who)) { ui.toast(`${characterOf(saved.look.who).name} rides for the other side. Choose a human rider to defend the beach`); actions.open('rider'); return; }
      if (joining) void net.leave(); if (inRoom) leaveRoom(); solo(false, mode, light);
    },
    open(s) {
      wish++; m.unlocks = { ...saved.unlocks };                  // another tab may have won something
      if (s === 'title' && inRoom) return; if (s === 'title' && stale) return fresh(); if (s !== 'friends') { if (joining) void net.leave(); if (!inRoom) m.lobby = null; }                  // going elsewhere calls off a room that is still opening
      if (s === 'friends') void online(); if (s === 'rider') { cut = true; fade = 0; w.stage.clear(); } else if (m.screen === 'rider') { cut = true; fade = 0; w.stage.clear(); film?.skip(); } open(s);
    },
    findRooms: () => void findRooms(), quickMatch: () => void quickMatch(),
    openHere: (mode = m.mode, light = m.time) => { wish++; if (nearby) void enterRoom(nearby.code(), { ...USUAL, mode, open: true, time: light, bots: mode ? 4 : USUAL.bots }, null); },
    joinNearby: (at, code) => { wish++; void enterRoom(code, { ...USUAL, open: true }, at); }, lookAround: () => nearby?.look(), share: t => nearby?.share(t),
    server(text) {
      const a = cleanAddress(text); if (!a && text.trim()) { ui.toast('That does not look like an address'); return; }
      saved.server = nearby?.server(a?.at ?? '') ?? ''; store.save(); m.rooms = { list: [], busy: false }; void (looking ?? Promise.resolve()).then(findRooms); if (a?.room) actions.joinRoom(a.room);
    },
    createRoom: (mode = m.mode, open = false, light = m.time) => { wish++; void enterRoom(makeRoomCode(), { ...USUAL, mode, open, time: light, bots: mode ? 4 : USUAL.bots }); }, joinRoom: code => { const c = cleanRoomCode(code); wish++; if (c) void enterRoom(c, { ...USUAL }); else ui.toast('That does not look like a room code'); }, leaveRoom() { leaveRoom(); toTitle(); open('friends'); },
    ready: on => net.setReady(on), start: () => net.startRace(), raceSettings: s => net.setSettings(s),
    again() { if (!ride?.online) solo(true); else if (!net.isHost) return; else if (net.race.phase === 'results') net.startRace(); else ui.toast('Wait until everybody is down'); },
    room() { if (!net.isHost) return; if (net.race.phase === 'results') net.backToLobby(); else ui.toast('Wait until everybody is down'); },
    quit, resume() { m.paused = false; input.active = true; }, restart() { if (ride?.online) { ride.session.respawn(); m.paused = false; input.active = true; } else solo(true); },
    speedTest, send: t => host.share(t),
    profile: look, settings: settle, emote: i => net.emote(i), clip: film1, mute, lamp: torch,
    fullscreen() { try { if (document.fullscreenElement) void document.exitFullscreen(); else void document.documentElement.requestFullscreen({ navigationUI: 'hide' }).catch(() => ui.toast('Full screen is not available here')); } catch { ui.toast('Full screen is not available here'); } },
    move: () => sound('ui_move'), confirm: () => sound('ui_ok'), back: () => sound('ui_back'), touch: c => input.touch(c),
  };
  async function online(): Promise<void> { if (nearby) { nearby.server(saved.server ?? ''); m.nearby = nearby.model; m.canPlayOnline = true; m.onlineNote = ''; return; } const a = await onlineAvailability(); m.canPlayOnline = a.canPlayOnline; m.onlineNote = a.reach === 'friends' ? '' : a.onlineNote; }

  const game: Game = {
    actions, state: { get screen() { return m.screen; }, get ride() { return ride?.session ?? null; }, net, get clock() { return ride?.clock ?? 0; }, get film() { return film; } },
    enter(world, invited) {
      w = world; reshape(exactly(w.engine.shapes)); m.lite = w.engine.quality.lite; m.plain = !!w.engine.g.gl; for (const f of [characterOf(saved.look.who).model, isAlien(saved.look.who) ? 'hover' : 'gear']) w.engine.shared.need(f);          // the own rider comes before everything else that is still missing
      settle({}); void online(); void times.open(); toTitle(); sky(); const lost = invited ? null : nearby?.back(); if (invited) void enterRoom(invited, { ...USUAL }); else if (lost) void enterRoom(lost.room, { ...USUAL, open: true }, lost.at); void w.engine.enrich(); },
    hidden() { stands = 0; if (trial) { speedTest(false); ui.toast('The speed test was stopped'); }
      if (ride && !ride.online && !ride.shown && m.screen === 'ride') { m.paused = true; input.active = false; } input.release(); },
    step(at, dt) {
      now = at; if (++pictures % 60 === 0) measure(); nearby?.step(m.screen, at); dt = clamp(dt, 0, 0.1); frameDt = dt; const commands = input.update(dt);
      if (trial) return testStep(commands);
      for (const c of commands) {
        if (c === 'mute') mute(); else if (c === 'clip') { if (clip.on || (ride && !ride.shown)) film1(); }
        else if (!ride || ride.shown) continue; else if (c === 'lamp') torch();
        else if (c === 'pause') { m.paused = !m.paused; input.active = !m.paused; } else if (c === 'hud') hudOn = !hudOn; else if (c === 'restart' && !m.paused) { if (ride.online) ride.session.respawn(); else solo(true); }
      }
      if (inRoom) { followRace(); if (nearby && at - kept > 5000) { kept = at; nearby.keep(net.room); } } sky();
      // a share of the pixels that the player chose is no proof against the quality, nor is an aim above sixty against this way of drawing
      if (saved.settings.quality === 'auto' && w.engine.struggling && (w.engine.quality.lite || saved.settings.upscaling === 'auto' || saved.settings.upscaling === 'performance')) { const now_ = w.engine.quality, next = ({ ultra: 'high', high: 'medium', medium: 'low' } as const)[now_.name as 'high'], q = next && qualityFor(next, '', p.mobile);
        if (q && q.lite === now_.lite) w.engine.setQuality(q); else if (q && !saved.light && saved.settings.smooth <= 60) { saved.light = true; store.save(); anew('Reload the page for a lighter, smoother picture'); } }
      const rests = !ride || m.paused, { chores } = w.engine, busy = chores.also(rests ? 8 : 2, ms => w.stage.riders?.prepare(ms, rests) || ((rests || !chores.waiting) && practise(ms)));                    // characters that have just arrived are measured in small pieces; during a ride the land comes before the falls
      if (ride) rideStep(ride, dt, input.controls, commands); else { time += dt; if (!busy && (idle += dt) > 1.2) { idle = 0; firm(); } if (m.screen === 'rider') studio(dt); else if (m.screen === 'lobby') waiting(dt); else filmStep(dt); }
      fade = Math.min(1, fade + dt / (cut ? 0.6 : 0.45)); if ((soundT += dt) > HEAR) { hear(soundT); soundT = 0; }
      // while somebody pauses alone the road stands still. A phone that goes on drawing it only gets warm, so it stops once shades and sharpness have settled, until something changes
      if (ride && m.paused && !ride.online && !ride.shown && !cut && !clip.on) { const as = `${view.n} ${w.engine.quality.name} ${w.engine.step}`; stands = as === stoodAs ? stands + dt : 0; stoodAs = as; } else stands = 0;
      edging(dt); m.touch = input.device === 'touch' || (p.mobile && input.device !== 'pad');
      if (dt) last = last ? last * 0.95 + dt * 0.05 : dt; if (!m.settings.showStats) m.stats = ''; else if (!m.stats || at - told > 400 || at < told) { told = at; m.stats = `${last ? Math.round(1 / last) : 0} fps, ${w.engine.stats()}`; }          // nobody reads faster
    },
    /** The blur of motion goes by the time that passes on the road. Slow motion is a slower camera, not a longer shutter, and whoever falls over a car is meant to be seen and not to melt into it. */
    paint() {
      if (stands > REST) return; const eye: V3 = [pose.x, pose.y, pose.z]; if (cut) w.stage.cut(); const l = Math.hypot(pose.tx - pose.x, pose.ty - pose.y, pose.tz - pose.z) || 1, ahead: V3 = [(pose.tx - pose.x) / l, (pose.ty - pose.y) / l, (pose.tz - pose.z) / l]; w.stage.draw({ riders: views, cars, dt: frameDt, time, eye, ahead, wide: w.engine.quality.lite ? Math.tan(pose.fov / 2) * Math.hypot(1, shape()) * 1.05 : 0, arena: ride?.session.arena ?? null });
      const light = !ride && film && m.screen !== 'rider' && m.screen !== 'lobby' ? film.light : 1, eased = fade * fade * (3 - 2 * fade);
      w.engine.render({ time, dt: Math.max(frameDt, 1e-3), camera: pose, speed: clamp(pace / 30, 0, 1), hero, fade: eased * light, cut, motionBlur: frameDt > 0 ? saved.settings.motionBlur * (ride ? (ride.online ? 1 : ride.slow) * (ride.session.rider.crash ? 0.35 : 1) : 1) : 0 }); cut = false;
    },
  };
  return game;
}
