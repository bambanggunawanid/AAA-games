/** Skills, elbows, crates, rockets and the aliens. Who fires decides about rivals (a knock with a time, see struck.ts); who is hit decides about himself.
 *  Everything the aliens do follows from seed, race clock, the riders on the grid and the list of knocks, so all clients see the same fight. */
import { ActionKind, RiderFlags, type Knock, type RiderAction, type RiderNetState } from '../net/types.ts';
import type { ArenaView, BotView, CrateKind, CrateView, GameEvent, Ground, OtherRider, SessionOptions, ShotView, StrikeView } from './types.ts';
import { characterOf, isAlien, SKILL_IDS, SKILLS } from './roster.ts';
import { clamp, clamp01, hash, lerp, wrap } from './math.ts';
import { createShip, placeCrates, SPOT, strikeOf, type Spot } from './pattern.ts';
import type { Rider } from './rider.ts';
import { fateOf, newReel, SPARED, type Fate } from './struck.ts';
import type { Road } from './track.ts';
import { DT, STEP_MS } from './tuning.ts';

/** Every number of the fight. Lengths in m, times in s unless they end in _MS. */
export const FIGHT = {
  perPoint: 1 / 900, crate: 0.22,                              // energy from a style point and from a crate
  rockets: 3, most: 6, drone: 20,
  lockNear: 12, lockFar: 150, lockIn: Math.tan(12 * Math.PI / 180), lockKeep: Math.tan(16 * Math.PI / 180), lockTime: 0.45,
  aside: 2.2, asideTime: 0.4,                                  // a swerve like that shakes a rocket off
  zapFirst: 2, zapEvery: 6, zapFar: 60,
  volley_MS: 13_000, volleyJitter_MS: 6500, volleyFrom_MS: 9000, boltNear: 10, boltFar: 75, boltHit: 0.9,
  again: 3, spared: 0.5,                                       // a second hit within `again` throws him, one within `spared` belongs to the first
  quake: 10, wellNear: 2, wellFar: 70, well: 3.5,
  sure_MS: 500, word_MS: 3000,                                 // how long a result waits for news from the others, and for a finish time that is missing
} as const;
/** What a room keeps of hits per rival, and of those that take nothing (src/net/protocol.ts). Above that a hit of ours never happened for the others. */
const ROOM = 10, ROOM_LIGHT = 5, SAME_MS = 5;

export interface Presses { skill: boolean; shove: boolean; fire: boolean }
interface Mine extends Knock { sent: boolean; how: 'rocket' | 'zap' | 'shove' | 'quake' | 'well'; by: string; own: boolean }
interface Shot { id: string; kind: 'rocket' | 'plasma' | 'zap'; from: string; to: string; t0: number; ms: number; n: number; hits: number; x: number; y: number; z: number; ex: number; ey: number; ez: number; done: number; blocked: boolean }
/** What is known about a player's way over the line: last upright sample, race clock of the crossing, a guess that waits until then for the player's own word, when he was last seen,
 *  and race clock and place of the newest state that really came from him. */
interface Crossing { s: number; t: number; at: number; guess: number; until: number; seen: number; newsT: number; newsS: number }
interface Pose { x: number; y: number; z: number; vx: number; vy: number; vz: number; s: number; flags: number; yaw: number }

export interface ArenaHelp {
  track: Road; ground: Ground; opt: SessionOptions; rider: Rider;
  bots: readonly BotView[]; near: readonly RiderNetState[];
  /** Own clock at which rival i crosses the line. */
  /** Rival i's own clock at the line, or Infinity when it has not crossed it by `own`. */
  lineBy(i: number, own: number): number;
  /** What solo play has added to the clock of rival i. */
  lean(i: number): number;
  emit(e: GameEvent): void; score(points: number): void;
  /** No car comes within `seconds` of somebody at (s, d) who rides at v. */
  clear(s: number, d: number, v: number, now: number, seconds: number): boolean;
}

export function createArena({ track, ground, opt, rider, bots, near, lineBy, lean, emit, score, clear }: ArenaHelp) {
  const q = rider.q, live = rider.st, aliens = opt.mode === 1, skills = opt.skills ?? false, me = opt.self ?? 'me', who = opt.who ?? 0, order = opt.order ?? [me];
  const kinds: CrateKind[] = aliens ? ['rocket', 'drone'] : opt.rockets ? ['rocket'] : []; if (skills) kinds.push('energy');
  const crates = placeCrates(track, opt.seed, kinds), ship = aliens ? createShip(track, opt.seed) : null, ability = characterOf(who).skill, alien = isAlien(who);
  const whoOf = (id: string) => { const b = botOf(id); return b >= 0 ? bots[b].who : opt.whoOf?.(id) ?? 0; };
  const botOf = (id: string) => (/^bot\d+$/.test(id) && +id.slice(3) < bots.length ? +id.slice(3) : -1);
  /** Against the aliens nobody hurts his own side. */
  const foe = (id: string) => !aliens || isAlien(whoOf(id)) !== alien;
  const label = (id: string) => (id === me ? 'me' : id);

  const view = { energy: 0, skill: null as { id: typeof ability; left: number } | null, ammo: 0, drone: 0, fuel: q.fuel, hurt: 0, lock: null as { id: string; hold: number } | null,
    crates: [] as CrateView[], shots: [] as ShotView[], strikes: [] as StrikeView[], ufo: null as { x: number; y: number; z: number; yaw: number } | null, won: null as ArenaView['won'] };
  let energy = 0, run: { id: typeof ability; t0: number; ms: number } | null = null, ammo = aliens ? FIGHT.rockets : 0, drone = 0, zapIn = 0, hurt = 0, aim = '', hold = 0, streak = 0, elbowT = 0, fireT = 0, hitT = 99, ghosted = 0, over = false, awake = 0;
  const inbox: [string, RiderAction][] = [];
  let actions: Omit<RiderAction, 'n'>[] = [], people: readonly OtherRider[] = [], ago = 0, now = 0, tick = 0, beamed = false;
  const taken = new Set<number>(), emptied = new Set<number>(), shots: Shot[] = [], pulls: { from: string; until: number; felt: boolean }[] = [], told = new Set<string>(), crossed = new Map<string, Crossing>();
  const trail = new Float64Array(Math.round(FIGHT.asideTime / DT)).fill(NaN), pos = { s: 0, d: 0 };

  /* ---------- hits on rivals ---------- */

  let room: readonly Knock[] = [], given: readonly Knock[] | null = null; const mine: Mine[] = [];
  /** Alone a rival's clock leans toward the player, so its line is not known in advance: there `strike` decides whether it still rides. */
  const lineFor = (i: number) => (opt.solo ? Infinity : (own: number) => own >= lineBy(i, own));
  const fates: Fate[] = bots.map((b, i) => fateOf([], i, lineFor(i), b.maxHp)), slip = new Float64Array(bots.length), reel = newReel();
  /** After a change of the list. What a late report changes about the past is made good over a quarter of a second, on the rival's own way down. */
  function judge(): void {
    for (let i = 0; i < bots.length; i++) {
      const old = fates[i], next = fateOf([...room, ...mine], i, lineFor(i), bots[i].maxHp), was = old.own(now);
      if (old.hits.length === next.hits.length && old.hits.every((h, k) => h.t === next.hits[k].t && h.hits === next.hits[k].hits)) continue;
      fates[i] = next; slip[i] += was - fates[i].own(now); if (Math.abs(slip[i]) > 6000) slip[i] = 0; bots[i].finishMs = null;
    }
  }
  const same = (a: Knock, b: Knock) => a.bot === b.bot && Math.abs(a.t - b.t) <= SAME_MS;
  function strike(bot: number, t: number, hits: number, how: Mine['how'], by: string, own: boolean): void {
    if (mine.some(k => k.bot === bot && k.t === t)) return;
    if (opt.solo) { const own = fates[bot].own(t) + lean(bot); if (near[bot].flags & (RiderFlags.Finished | RiderFlags.Gone) || own >= lineBy(bot, own)) return; }
    else {
      // what the room has no place for, or what would not count so soon after another, never happens: else the others would see it undone
      let all = 0, light = 0; const k = { bot, t, hits };
      for (const o of room) if (o.bot === bot) { if (same(o, k)) { all = light = 0; break; } all++; if (!o.hits) light++; }
      for (const o of mine) if (o.bot === bot && !room.some(r => same(r, o))) { all++; if (!o.hits) light++; }
      if (all >= ROOM || (!hits && (light >= ROOM_LIGHT || fates[bot].hits.some(h => h.t <= t && t - h.t < SPARED)))) return;
    }
    mine.push({ bot, t, hits, how, by, own, sent: false }); judge();
  }
  /** Says once what every hit did. Hits nobody told us about are shown, but not put into words. */
  function news(): void {
    for (let i = 0; i < bots.length; i++) for (const h of fates[i].hits) {
      if (h.t > now) break;
      const key = `${i}:${h.t}`; if (told.has(key)) continue;
      told.add(key); if (now - h.t > 2000) continue;               // joined late
      const k = mine.find(m => m.bot === i && Math.abs(m.t - h.t) <= SAME_MS), p = near[i];
      if (h.out) emit({ type: 'blast', x: p.x, y: p.y + 0.4, z: p.z, size: 1.6, kind: 'board' });
      if (!k || (k.how === 'well' && !h.out)) continue;
      const points = !k.own ? 0 : h.out ? 300 : k.how === 'shove' ? (h.hits ? 100 : 50) : k.how === 'quake' ? 100 : 150;
      score(points); emit({ type: 'struck', id: bots[i].id, name: bots[i].name, by: k.by, how: k.how === 'well' ? 'quake' : k.how, points, out: h.out });
    }
  }

  /* ---------- where everybody is ---------- */

  const spot: Pose = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, s: 0, flags: 0, yaw: 0 };
  function find(id: string): Pose | null {
    if (id === 'me') return live;
    const b = botOf(id); if (b >= 0) return near[b];
    for (let i = 0; i < people.length; i++) if (people[i].id === id) { const o = people[i].state; spot.x = o.x + o.vx * ago; spot.y = o.y + o.vy * ago; spot.z = o.z + o.vz * ago; spot.vx = o.vx; spot.vy = o.vy; spot.vz = o.vz; spot.s = o.s; spot.flags = o.flags; spot.yaw = o.yaw; return spot; }
    return null;
  }
  /** Everybody who can be an enemy and still rides. */
  function foes(fn: (id: string, p: Pose, bot: number) => void): void {
    const out = RiderFlags.Gone | RiderFlags.Finished;
    for (let i = 0; i < bots.length; i++) if (foe(bots[i].id) && !(near[i].flags & out)) fn(bots[i].id, near[i], i);
    for (let i = 0; i < people.length; i++) if (!people[i].bot && foe(people[i].id) && !(people[i].state.flags & (out | RiderFlags.Crashed))) { const p = find(people[i].id); if (p) fn(people[i].id, p, -1); }
  }
  /** Nothing of the land stands between two points about as high as a chest. */
  function sees(ax: number, ay: number, az: number, bx: number, by: number, bz: number): boolean {
    const n = Math.ceil(Math.hypot(bx - ax, bz - az) / 4);
    for (let i = 1; i < n; i++) { const f = i / n; if (ground.height(lerp(ax, bx, f), lerp(az, bz, f)) > lerp(ay, by, f)) return false; }
    return true;
  }
  const untouchable = () => q.safe > 0 || q.ghost > 0;
  const act = (kind: ActionKind, target: string, a: number, b: number, t = now) => { actions.push({ kind, t: Math.round(t), target, a, b }); };

  /* ---------- hits on this rider ---------- */

  /** Takes the drone if there is one. */
  function guarded(how: 'rocket' | 'plasma' | 'zap', by: string, n: number): boolean {
    if (drone <= 0 || how === 'zap') return false;
    drone = 0; act(ActionKind.Block, by, n, 0); emit({ type: 'blocked', how, by }); return true;
  }
  function burn(how: 'plasma' | 'beam', by: string, n: number): void {
    if (live.crash || over || untouchable() || hitT < FIGHT.spared) return;
    if (how === 'plasma' && guarded('plasma', by, n)) return;
    emit({ type: 'hurt', how, by }); hurt = 1;
    if (hitT < FIGHT.again) { hitT = 99; rider.crash(how); } else { hitT = 0; rider.shake(0.6, 0.2); }
  }
  function rocketed(o: Shot): void {
    const at = trail[(tick + 1) % trail.length], aside = Math.abs(live.d - at) > FIGHT.aside;
    if (live.crash || over || now - o.t0 - o.ms > 2500) return;
    if (untouchable() || !live.grounded || aside) { act(ActionKind.Block, o.from, o.n, 0); emit({ type: 'blocked', how: 'rocket', by: o.from }); return; }
    if (guarded('rocket', o.from, o.n)) return;
    hurt = 1; emit({ type: 'hurt', how: 'rocket', by: o.from }); rider.crash('rocket');
  }

  /* ---------- what this rider does ---------- */

  function useSkill(steer: number): void {
    if (!skills) return;
    if (live.crash || over || q.leapT >= 0) { emit({ type: 'denied', why: 'busy' }); return; }
    if (energy < 1) { emit({ type: 'denied', why: 'energy' }); return; }
    const ms = SKILLS[ability].seconds * 1000; energy = 0; run = ms ? { id: ability, t0: now, ms } : null;
    switch (ability) {
      case 'wind': q.wind = 3; q.v += 1.5; break;
      case 'glue': q.glue = 4; q.wob = 0; break;
      case 'bullet': q.bullet = 5; q.wob = 0; break;
      case 'leap': rider.leap(); break;
      case 'dash': {
        const side = Math.abs(steer) > 0.3 ? Math.sign(steer) : 0; let to = q.d + 3.2 * side;
        if (to < 0.45 && !clear(q.s, to, q.v, now, 2.5)) to = Math.max(to, Math.min(q.d, 0.45));                 // not into the lane of a car that comes
        if (side && Math.abs(to - q.d) > 0.8) rider.dash(1.5, to - q.d); else rider.dash(10, clear(q.s + 10, q.d, q.v, now, 2) ? 0 : 1.9 - q.d);
        break;
      }
      case 'blink': {
        const s = q.s + 20, free = (d: number) => { if (!clear(s, d, q.v, now, 1.8)) return false; let ok = true; const p = track.at(s), l = 1 / Math.hypot(p.tx, p.tz), x = p.x - p.tz * l * d, z = p.z + p.tx * l * d; const near1 = (o: Pose) => { if (Math.hypot(o.x - x, o.z - z) < 1.3) ok = false; }; for (const o of near) near1(o); for (const o of people) near1(o.state); return ok; };
        rider.blink(20, [q.d, 1.9, 1, 2.7, 0.5].find(free) ?? 2.7); break;
      }
      case 'quake':
        emit({ type: 'blast', x: live.x, y: live.y, z: live.z, size: 1.2, kind: 'quake' });
        foes((_, p, b) => { if (b >= 0 && Math.hypot(p.x - live.x, p.z - live.z) < FIGHT.quake) strike(b, Math.round(now), 1, 'quake', 'me', true); }); break;
      case 'well': foes((_, p, b) => { const ds = p.s - live.s; if (b >= 0 && ds > FIGHT.wellNear && ds < FIGHT.wellFar) strike(b, Math.round(now), 0, 'well', 'me', true); }); break;
    }
    act(ActionKind.Skill, '', SKILL_IDS.indexOf(ability), ms); emit({ type: 'skill', id: 'me', skill: ability, x: live.x, y: live.y, z: live.z });
  }

  function elbow(steer: number): void {
    if (!(skills || aliens) || elbowT > 0 || live.crash || over || q.leapT >= 0) return;
    elbowT = 0.7;
    const fx = Math.sin(q.yaw), fz = Math.cos(q.yaw); let best = 9, id = '', bot = -1, side: -1 | 1 = steer < 0 ? -1 : 1;
    foes((who1, p, b) => {
      const dx = p.x - live.x, dz = p.z - live.z, along = Math.abs(dx * fx + dz * fz), right = dz * fx - dx * fz, far = Math.abs(right);
      if (along > 1.4 || far > 1.8 || Math.abs(p.y - live.y) > 1.2 || p.flags & (RiderFlags.Ghost | RiderFlags.Struck)) return;
      const cost = far + along * 0.5 + (Math.abs(steer) > 0.3 && right * steer < 0 ? 2 : 0); if (cost < best) { best = cost; id = who1; bot = b; side = right < 0 ? -1 : 1; }
    });
    const strength = streak >= 2 ? 1 : 0.55;                   // the third one comes from the hip
    if (id) streak++;
    act(ActionKind.Shove, id, side, strength); emit({ type: 'shove', id: 'me', target: id, side, hit: id !== '' });
    if (bot >= 0) strike(bot, Math.round(now), strength === 1 ? 1 : 0, 'shove', 'me', true);
    else if (id) { const name = nameOf(id); score(strength === 1 ? 100 : 50); emit({ type: 'struck', id, name, by: 'me', how: 'shove', points: strength === 1 ? 100 : 50, out: false }); }
  }
  const nameOf = (id: string) => { const b = botOf(id); if (b >= 0) return bots[b].name; for (const p of people) if (p.id === id) return p.name; return ''; };

  /** A rocket or a bolt on its way. Without a target it follows its nose. */
  function launch(kind: 'rocket' | 'zap', from: string, to: string, t: number, ms: number, n: number, hits: number): void {
    const b = botOf(to), p = find(from); if (b >= 0 && hits > 0) strike(b, t + ms, hits, kind, from, from === 'me');
    if (!p) return;                                            // whoever fired is not in the picture yet, the hit counts all the same
    const v = Math.hypot(p.vx, p.vz) || 1, fx = v > 2 ? p.vx / v : Math.sin(p.yaw), fz = v > 2 ? p.vz / v : Math.cos(p.yaw), up = kind === 'zap' ? 2.3 : 1.45, reach = 62 * ms / 1000;
    const o: Shot = { id: `${kind}-${from}-${t}`, kind, from, to, t0: t, ms, n, hits, x: p.x, y: p.y + up, z: p.z, ex: p.x + fx * reach, ey: p.y + up + (v > 2 ? p.vy / v : 0) * reach, ez: p.z + fz * reach, done: -1, blocked: false };
    shots.push(o);
  }
  function fire(): void {
    if (!kinds.includes('rocket') || over || fireT > 0) return;
    if (live.crash) { emit({ type: 'denied', why: 'busy' }); return; }
    if (ammo <= 0) { emit({ type: 'denied', why: 'ammo' }); return; }
    ammo--; fireT = 0.6;
    const to = hold >= 1 ? aim : '', p = to ? find(to) : null, t = Math.round(now); let ms = 1500;
    if (p) ms = Math.round(1000 * clamp(0.25 + Math.hypot(p.x - live.x, p.z - live.z) / 55, 0.4, 3));
    else {                                                     // until something of the land is in the way
      const v = Math.max(1, Math.hypot(live.vx, live.vz)), fx = live.speed > 2 ? live.vx / v : Math.sin(live.yaw), fz = live.speed > 2 ? live.vz / v : Math.cos(live.yaw), up = live.speed > 2 ? live.vy / v : 0;
      for (let r = 6; r < 93; r += 3) if (ground.height(live.x + fx * r, live.z + fz * r) > live.y + 1.45 + up * r) { ms = Math.round(r / 0.062); break; }
    }
    launch('rocket', 'me', to, t, ms, 0, 1); act(ActionKind.Rocket, to, ms, 1); emit({ type: 'fire', id: 'me', target: to });
    hold = 0; aim = '';
  }

  /** The launcher looks for somebody ahead; it stays with the one it has as long as it can. */
  function seek(): void {
    let best = 9, id = '';
    if (ammo > 0 && !live.crash && !over) {
      const fx = Math.sin(q.yaw), fz = Math.cos(q.yaw);
      foes((who1, p, b) => {
        if (p.flags & RiderFlags.Ghost || (b >= 0 && (p.flags & RiderFlags.Struck || mine.some(k => k.bot === b && k.hits > 0 && k.t > now - SPARED)))) return;        // one that is hit already, or has a rocket behind it, would only waste another
        const dx = p.x - live.x, dz = p.z - live.z, along = dx * fx + dz * fz, off = Math.abs(dz * fx - dx * fz) / Math.max(1, along), far = Math.hypot(dx, dz), kept = who1 === aim;
        if (along < 1 || far < FIGHT.lockNear || far > FIGHT.lockFar || off > (kept ? FIGHT.lockKeep : FIGHT.lockIn)) return;
        const cost = off + far / 600 - (kept ? 0.3 : 0); if (cost < best && sees(live.x, live.y + 1.45, live.z, p.x, p.y + 1.2, p.z)) { best = cost; id = who1; }
      });
    }
    if (id !== aim) { aim = id; hold = 0; }
  }
  /** The drone looks both ways and shoots at whoever is nearest. */
  function guard(): void {
    drone = Math.max(0, drone - DT); zapIn -= DT;
    if (drone <= 0 || zapIn > 0 || live.crash || over) return;
    let best: number = FIGHT.zapFar, id = '', bot = -1;
    foes((who1, p, b) => { const far = Math.hypot(p.x - live.x, p.z - live.z); if (far < best && !(p.flags & (RiderFlags.Struck | RiderFlags.Ghost)) && sees(live.x, live.y + 2.3, live.z, p.x, p.y + 1.2, p.z)) { best = far; id = who1; bot = b; } });
    if (!id) return;
    zapIn = FIGHT.zapEvery; const ms = Math.round(200 + best * 8), hits = bot >= 0 && bots[bot].maxHp > 0 ? 1 : 0;
    launch('zap', 'me', id, Math.round(now), ms, 0, hits); act(ActionKind.Zap, id, ms, hits);
  }

  /* ---------- the aliens ---------- */

  const humans = () => order.filter(id => !isAlien(id === me ? who : whoOf(id)));
  /** Volley k of alien i: when. */
  const volleyAt = (i: number, k: number) => Math.round(FIGHT.volleyFrom_MS + FIGHT.volley_MS * k + FIGHT.volleyJitter_MS * hash(k * 64 + i, opt.seed + 3) + i * 700);
  function volleys(): void {
    for (let i = 0; i < bots.length; i++) for (let k = Math.max(0, Math.floor((now - FIGHT.volleyFrom_MS) / FIGHT.volley_MS) - 1); k <= (now - FIGHT.volleyFrom_MS) / FIGHT.volley_MS; k++) {
      const t = volleyAt(i, k); if (t > now || t <= now - STEP_MS) continue;
      const from = near[i], list = humans(); if (!list.length || from.flags & (RiderFlags.Struck | RiderFlags.Gone | RiderFlags.Finished)) continue;
      const id = label(list[Math.floor(hash(k * 64 + i, opt.seed + 5) * list.length)]), p = find(id); if (!p || p.flags & (RiderFlags.Finished | RiderFlags.Crashed)) continue;
      const far = Math.abs(p.s - from.s); if (far < FIGHT.boltNear || far > FIGHT.boltFar || !sees(from.x, from.y + 1.3, from.z, p.x, p.y + 1.2, p.z)) continue;
      track.projectTo(p.x, p.z, p.s, pos); const at = pos.s, d = pos.d, v = Math.hypot(p.vx, p.vz), n = hash(k * 64 + i, opt.seed + 7) < 0.5 ? 2 : 3, side = hash(k * 64 + i, opt.seed + 9) < 0.5 ? -1 : 1;
      // the first flies where he will be if he does nothing about it, the others cut off one side or both
      for (let j = 0; j < n; j++) {
        const ms = Math.round(clamp(0.68 + far / 75 * 0.2, 0.7, 0.86) * 1000 + 20 * j), dj = d + (j === 0 ? 0 : j === 1 ? 2.6 * side : -2.6 * side), sj = at + v * ms / 1000 / (1 - track.kappaAt(at) * d) + (j ? 2 : 0), r = track.at(sj), l = 1 / Math.hypot(r.tx, r.tz);
        shots.push({ id: `plasma-${i}-${k}-${j}`, kind: 'plasma', from: bots[i].id, to: id, t0: t, ms, n: k, hits: 1, x: from.x, y: from.y + 1.2, z: from.z, ex: r.x - r.tz * l * dj, ey: track.surfaceY(sj, dj) + 0.35, ez: r.z + r.tx * l * dj, done: -1, blocked: false });
      }
    }
  }
  function beams(): void {
    if (!ship) return;
    const on = !view.won && !over && ship.above(live.s) !== null; if (on !== beamed) { beamed = on; emit({ type: 'ufo', on }); }
    if (alien || !on) return;
    ship.spots(now, live.s - 6, live.s + 6, (o: Spot) => { if (o.fire > 0 && q.leapT < 0 && Math.hypot(o.s - live.s, o.d - live.d) < SPOT + 0.15) burn('beam', 'ufo', 0); });
  }

  function land(o: Shot): void {
    o.done = now;
    if (o.kind === 'plasma') {
      emit({ type: 'blast', x: o.ex, y: o.ey, z: o.ez, size: 0.5, kind: 'plasma' });
      if (!alien && Math.hypot(live.x - o.ex, live.z - o.ez) < FIGHT.boltHit && Math.abs(live.y - o.ey) < 1.5) burn('plasma', o.from, o.n);
      return;
    }
    const p = o.to ? find(o.to) : null, size = o.kind === 'zap' ? 0.4 : 1; if (p) { o.ex = p.x; o.ey = p.y + 0.9; o.ez = p.z; }
    emit({ type: 'blast', x: o.ex, y: o.ey, z: o.ez, size, kind: o.kind });
    if (o.to !== 'me' || !foe(o.from)) return;
    if (o.kind === 'rocket') rocketed(o); else if (!live.crash && !over && !untouchable()) { hurt = Math.max(hurt, 0.4); rider.shake(0.3, 0.05); }
  }
  function flights(): void {
    for (let i = shots.length - 1; i >= 0; i--) {
      const o = shots[i], t = o.t0 + o.ms;
      if (o.done < 0) { if (now >= t) land(o); else continue; }
      // a player who was hit says nothing, one who got away says so; after a moment silence means a hit
      const waits = o.from === 'me' && o.kind === 'rocket' && o.to !== '' && botOf(o.to) < 0 && !o.blocked;
      if (waits && now < t + 700) continue;
      if (waits) { score(150); emit({ type: 'struck', id: o.to, name: nameOf(o.to), by: 'me', how: 'rocket', points: 150, out: false }); }
      shots.splice(i, 1);
    }
  }

  /* ---------- the result ---------- */

  const crossing = (id: string): Crossing => { let c = crossed.get(id); if (!c) crossed.set(id, c = { s: -1, t: 0, at: Infinity, guess: Infinity, until: 0, seen: -Infinity, newsT: 0, newsS: 0 }); return c; };
  /** What the samples say about a player and the line. It is only a guess: he may lie on his back and be put back before it, and the samples on both sides
   *  can be a minute apart (hidden tab, lost connection). So his own word (`finishes`) is waited for, but not for ever. */
  function watch(p: OtherRider): void {
    const o = p.state, t = o.t > 0 && Math.abs(o.t - now) < 5000 ? o.t : now, c = crossing(p.id); c.seen = now; c.newsT = p.news ? p.news.t : t; c.newsS = (p.news ?? o).s; if (c.at < Infinity) return;
    if (o.flags & RiderFlags.Crashed) { c.guess = Infinity; return; }
    if (o.s < track.finish && !(o.flags & RiderFlags.Finished)) c.guess = Infinity;
    else if (c.guess === Infinity) { c.guess = c.s >= 0 && c.s < track.finish && o.s >= track.finish ? c.t + (t - c.t) * clamp01((track.finish - c.s) / Math.max(1e-6, o.s - c.s)) : t; c.until = now + FIGHT.word_MS; }
    c.s = o.s; c.t = t;
  }
  function decide(finished: number | null): void {
    if (!humans().length && ![...crossed.keys()].some(id => !isAlien(whoOf(id)))) return;              // aliens among themselves: a race like any other
    for (const c of crossed.values()) if (c.at === Infinity && c.guess < Infinity) { if (now < c.until) return; c.at = c.guess; }
    let h = Infinity, a = Infinity, wiped = bots.length ? 0 : Infinity;
    if (finished !== null) if (alien) a = finished; else h = finished;
    if (alien) wiped = Infinity;
    for (const [id, c] of crossed) if (isAlien(whoOf(id))) { a = Math.min(a, c.at); wiped = Infinity; } else h = Math.min(h, c.at);
    for (let i = 0; i < bots.length; i++) { a = Math.min(a, fates[i].when(lineBy(i, fates[i].own(now) + lean(i)) - lean(i))); wiped = Math.max(wiped, fates[i].goneAt); }
    const first = Math.min(h, a, wiped); if (first + FIGHT.sure_MS > now) return; const lost = a < h && a < wiped;
    // somebody of the other side who is out of sight may have been quicker: a moment for the news to arrive, after a pause or while his line is silent
    if (first !== wiped) for (const id of order) if (id !== me && isAlien(whoOf(id)) !== lost) {
      const c = crossed.get(id); if (c && (c.at < Infinity || c.newsT >= first && c.newsS < track.finish)) continue;                    // his time is known, or he was still on the road
      if (now < awake + FIGHT.word_MS || c && now - c.seen < 12_000 && now < first + FIGHT.word_MS && c.newsS + 45 * (first - c.newsT) / 1000 > track.finish) return;
    }
    view.won = lost ? 'aliens' : 'humans'; emit({ type: 'won', team: view.won, why: wiped === first ? 'wiped' : 'beach' });
  }

  /* ---------- every step ---------- */

  /** Something another player did. */
  function hear(from: string, a: RiderAction): void {
    const target = label(a.target);
    // what is switched off in this race nobody can have done, whatever his client says
    if (a.kind === ActionKind.Rocket ? !kinds.includes('rocket') : a.kind === ActionKind.Zap ? !aliens : a.kind === ActionKind.Shove ? !(skills || aliens) : a.kind === ActionKind.Skill && !skills) return;
    switch (a.kind) {
      case ActionKind.Rocket: case ActionKind.Zap: {
        const kind = a.kind === ActionKind.Zap ? 'zap' : 'rocket'; if (botOf(target) >= 0 && !(aliens && isAlien(whoOf(from))) || botOf(target) < 0) launch(kind, from, target, a.t, a.a, a.n, a.b);
        if (kind === 'rocket') emit({ type: 'fire', id: from, target }); break;
      }
      case ActionKind.Shove: {
        const p = find(from), b = botOf(target); emit({ type: 'shove', id: from, target, side: a.a < 0 ? -1 : 1, hit: target !== '' });
        if (b >= 0) strike(b, a.t, a.b >= 1 ? 1 : 0, 'shove', from, false);
        if (target !== 'me' || !p || !foe(from) || live.crash || over || untouchable() || q.leapT >= 0 || Math.hypot(p.x - live.x, p.z - live.z) > 5) break;
        const loose = q.wob > 0.6; emit({ type: 'hurt', how: 'shove', by: from }); hurt = Math.max(hurt, 0.5);
        if (a.b >= 1 && loose) { const side = a.a < 0 ? -1 : 1; rider.crash('shove', -Math.cos(q.yaw) * side, Math.sin(q.yaw) * side); } else rider.shake(0.2 + 0.4 * a.b, 0.03 + 0.07 * a.b, (0.05 + 0.09 * a.b) * (a.a < 0 ? -1 : 1));
        break;
      }
      case ActionKind.Skill: {
        const skill = SKILL_IDS[a.a], p = find(from); if (!skill) break;
        if (p) { emit({ type: 'skill', id: from, skill, x: p.x, y: p.y, z: p.z }); if (skill === 'quake') emit({ type: 'blast', x: p.x, y: p.y, z: p.z, size: 1.2, kind: 'quake' }); }
        if (!foe(from)) break;
        if (skill === 'well') pulls.push({ from, until: a.t + Math.max(a.b, 1), felt: false });
        if (skill === 'quake' && p && live.grounded && !live.crash && !over && !untouchable() && Math.hypot(p.x - live.x, p.z - live.z) < FIGHT.quake) { hurt = Math.max(hurt, 0.7); emit({ type: 'hurt', how: 'quake', by: from }); rider.shake(0.65, 0.15); }
        break;
      }
      case ActionKind.Block: if (target === 'me') { const o = shots.find(x => x.from === 'me' && x.to === from && !x.blocked); if (o) o.blocked = true; } break;
    }
  }


  function flags(): void {
    q.extra = (run && ability !== 'quake' && ability !== 'blink' ? RiderFlags.Skill : 0) | (q.leapT >= 0 ? RiderFlags.Skill : 0) | (drone > 0 ? RiderFlags.Drone : 0) | (ammo > 0 ? RiderFlags.Armed : 0);
  }
  /** Fallen or put back on the road: whatever he was doing is over. */
  function put(): void { streak = 0; run = null; trail.fill(NaN); }
  /** Before the rider moves. */
  function before(press: Presses, steer: number, others: readonly OtherRider[], late: number, ms: number, finished: number | null): void {
    people = others; ago = late; now = ms; over = finished !== null; tick++; if (q.fresh) put();
    elbowT -= DT; fireT -= DT; hitT += DT; hurt = Math.max(0, hurt - DT / 1.2);
    for (const [from, a] of inbox) hear(from, a); inbox.length = 0;
    if (press.skill) useSkill(steer); if (press.shove) elbow(steer); if (press.fire) fire();
    q.pull = 0;
    for (let i = pulls.length - 1; i >= 0; i--) {
      const w = pulls[i], p = now < w.until ? find(w.from) : null; if (!p) { if (now >= w.until) pulls.splice(i, 1); continue; }
      const ds = live.s - p.s; if (ds < FIGHT.wellNear || ds > FIGHT.wellFar || live.crash || over || untouchable()) continue;
      q.pull = Math.max(q.pull, FIGHT.well * (1 - ds / 100) * rider.tune.shaky); if (!w.felt) { w.felt = true; hurt = Math.max(hurt, 0.5); emit({ type: 'hurt', how: 'well', by: w.from }); }
    }
    // coming down from a jump into the lane of a car: he steers for the free one
    if (q.leapT >= 0 && q.d < 0.6 && q.leapT > q.leapN * 0.35 && !clear(q.leapS + q.leapM, q.d, q.v, now + (q.leapN - q.leapT) * 1000, 1.2)) q.d += 4 * DT;
    flags();
  }
  /** After he moved from `was` metres along the road. */
  function after(was: number, finished: number | null): void {
    over = finished !== null; trail[tick % trail.length] = live.d;
    if (live.crash) { put(); q.pull = 0; if (hitT < 99) hitT = 99; } else if (q.fresh) put();
    if (run && now >= run.t0 + run.ms) run = null;
    // nothing touches him until he is clear of a car he went through or lands in front of
    ghosted = q.ghost > 0 ? ghosted + DT : 0; if (q.ghost > 0 && q.ghost < 0.1 && ghosted < 2.5 && !clear(live.s, live.d, live.speed, now, 0.6)) q.ghost = 0.1;
    if (!live.crash && !over && crates.length && live.s > was && live.s - was < 3) for (const c of crates) {
      if (c.s <= was || c.s > live.s || taken.has(c.id) || emptied.has(c.place) || Math.abs(c.d - live.d) > 0.78 || live.y > track.surfaceY(c.s, c.d) + 1.6) continue;
      if (crates.some(o => o.place === c.place && Math.abs(o.d - live.d) < Math.abs(c.d - live.d))) continue;
      taken.add(c.id); emptied.add(c.place); const p = place(c.s, c.d); emit({ type: 'pickup', kind: c.kind, x: p.x, y: p.y, z: p.z });
      if (c.kind === 'rocket') ammo = Math.min(FIGHT.most, ammo + FIGHT.rockets); else if (c.kind === 'drone') { if (drone <= 0) zapIn = FIGHT.zapFirst; drone = FIGHT.drone; } else gain(FIGHT.crate);
    }
    for (let i = 0; i < slip.length; i++) if (slip[i]) { slip[i] *= 1 - DT / 0.12; if (Math.abs(slip[i]) < 0.5) slip[i] = 0; }
    guard();
    if (tick % 6 === 0) seek();
    if (aim) { const h = hold; hold = Math.min(1, hold + DT / FIGHT.lockTime); if (h < 1 && hold === 1) emit({ type: 'locked', id: aim, name: nameOf(aim) }); }
    if (aliens) { if (!view.won) { volleys(); beams(); } else if (beamed) beams(); }
    flights(); news();
    if (aliens) { for (const p of people) if (!p.bot) watch(p); if (!view.won) decide(finished); }
    flags();
  }
  function gain(by: number): void { if (!skills || energy >= 1) return; energy = Math.min(1, energy + by); if (energy === 1) emit({ type: 'ready' }); }

  function place(s: number, d: number) { const p = track.at(s), l = 1 / Math.hypot(p.tx, p.tz); return { x: p.x - p.tz * l * d, y: track.surfaceY(s, d) + 0.95, z: p.z + p.tx * l * d }; }
  const crateViews: CrateView[] = crates.map(c => ({ id: c.id, kind: c.kind, s: c.s, ...place(c.s, c.d) }));
  const strikeViews: StrikeView[] = [];

  /** What there is to draw at race clock `ms`. `at` finds a rider as he is drawn. */
  function show(ms: number, s: number, at: (id: string) => Pose | null): void {
    view.energy = energy; view.ammo = ammo; view.drone = drone / FIGHT.drone; view.fuel = q.fuel; view.hurt = hurt; view.lock = aim ? { id: aim, hold } : null;
    view.skill = q.leapT >= 0 ? { id: 'leap', left: 1 - q.leapT / q.leapN } : run ? { id: run.id, left: clamp01(1 - (ms - run.t0) / run.ms) } : null;
    let n = 0; for (let i = 0; i < crates.length; i++) { const c = crateViews[i]; if (c.s > s - 15 && c.s < s + 220 && !emptied.has(crates[i].place)) view.crates[n++] = c; } view.crates.length = n;      // one crate taken, and all at that place are gone
    view.shots.length = 0;
    for (const o of shots) {
      const u = (ms - o.t0) / o.ms; if (o.done >= 0 || u < 0 || u > 1) continue;
      const p = o.kind !== 'plasma' && o.to ? at(o.to) : null, k = 1000 / o.ms, ex = p ? p.x : o.ex, ey = p ? p.y + 0.9 : o.ey, ez = p ? p.z : o.ez, dx = ex - o.x, dz = ez - o.z, arc = o.kind === 'rocket' && o.to ? Math.min(5, 0.05 * Math.hypot(dx, dz)) : 0;
      let y = lerp(o.y, ey, u) + arc * 4 * u * (1 - u); if (o.kind === 'rocket') y = Math.max(y, ground.height(o.x + dx * u, o.z + dz * u) + 0.5);
      view.shots.push({ id: o.id, kind: o.kind, x: o.x + dx * u, y, z: o.z + dz * u, vx: dx * k + (p ? p.vx * u : 0), vy: (ey - o.y + arc * 4 * (1 - 2 * u)) * k + (p ? p.vy * u : 0), vz: dz * k + (p ? p.vz * u : 0), from: o.from, to: o.to });
    }
    n = 0; view.ufo = null;
    if (ship && !view.won) {
      ship.spots(ms, s - 30, s + 170, o => { view.strikes[n] = strikeOf(track, o, strikeViews[n] ??= { x: 0, y: 0, z: 0, r: 0, warn: 0, fire: 0 }); n++; });
      const a = ship.above(s); if (a) { const p = track.at(a.s); view.ufo = { x: p.x + 3 * Math.sin(ms / 2300), y: p.y + a.up + 0.8 * Math.sin(ms / 900), z: p.z + 3 * Math.cos(ms / 1900), yaw: wrap(ms / 4000) }; }
    }
    view.strikes.length = n;
  }

  return {
    view: view as ArenaView, before, after, show, fates, slip,
    /** Style points feed the skill. */
    charge(points: number) { gain(points * FIGHT.perPoint); },
    /** Puts what a hit does to rival i on top of its ride. */
    mark(i: number, ms: number, o: RiderNetState): void {
      const f = fates[i]; if (!f.hits.length || f.hits[0].t > ms) return;
      const p = f.pace(ms); f.reel(ms, reel); o.vx *= p; o.vy *= p; o.vz *= p;
      if (reel.hidden) { o.flags = RiderFlags.Gone; return; }
      if (reel.heavy || reel.light) o.flags |= RiderFlags.Struck;
      o.yaw = wrap(o.yaw + reel.spin); o.board += reel.sway; o.y += reel.up;
    },
    /** A player says when he crossed the line; that counts whether or not he can be seen. */
    finishes(id: string, ms: number): void { if (id !== me) crossing(id).at = ms; },
    /** The clock jumped to `ms`: this client has not looked for a while. */
    woke(ms: number): void { awake = ms; },
    receive(from: string, a: RiderAction): void { if (from !== me) inbox.push([from, a]); },
    takeActions() { const a = actions; if (a.length) actions = []; return a; },
    takeKnocks(): Knock[] {
      const out: Knock[] = []; for (const k of mine) if (k.own && !k.sent && k.t <= now) { k.sent = true; out.push({ bot: k.bot, t: k.t, hits: k.hits }); } return out;
    },
    setKnocks(list: readonly Knock[]): void {
      if (list === given || !(aliens || skills || kinds.includes('rocket'))) return;                                    // as in hear(): nobody can have hit a rival
      given = list; if ((list.length === room.length && list.every((k, i) => same(k, room[i]) && k.hits === room[i].hits))) return;
      room = list.map(k => ({ ...k }));
      for (let i = mine.length - 1; i >= 0; i--) {
        const k = mine[i], held = room.filter(o => o.bot === k.bot);
        if (!held.some(o => same(o, k)) && (held.length >= ROOM || (!k.hits && held.filter(o => !o.hits).length >= ROOM_LIGHT))) mine.splice(i, 1);
      }
      judge();
    },
    reset(): void {
      energy = 0; run = null; ammo = aliens ? FIGHT.rockets : 0; drone = 0; hurt = 0; aim = ''; hold = 0; streak = 0; elbowT = 0; fireT = 0; hitT = 99; actions = []; beamed = false; view.won = null;
      awake = 0; taken.clear(); emptied.clear(); shots.length = 0; pulls.length = 0; told.clear(); crossed.clear(); trail.fill(NaN); room = []; given = null; inbox.length = 0; mine.length = 0; judge(); slip.fill(0);
    },
  };
}
export type Arena = ReturnType<typeof createArena>;
