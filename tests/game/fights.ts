/** Sessions, people and deeds for the tests of skills and fighting. */
import { type ActionKind, type RiderAction, type RiderNetState } from '../../src/net/types.ts';
import type { Controls, GameEvent, OtherRider, SessionOptions } from '../../src/game/types.ts';
import { newNetState } from '../../src/game/bots.ts';
import { characterOf } from '../../src/game/roster.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import { createTrack, type Road } from '../../src/game/track.ts';
import { act, plainData, still } from './plain.ts';
import { syntheticGround } from './synthetic.ts';

export const plain = createTrack(plainData({ grade: 0.07 })), plainGround = syntheticGround(plain);
export const base: SessionOptions = { seed: 11, bots: 0, traffic: 0, gridIndex: 0, assist: 0.5, solo: false, skills: true };
export const open = (o: Partial<SessionOptions> = {}, track = plain, ground = plainGround) => createSession(track, ground, [], { ...base, ...o });
export const FRAME = 1000 / 60;
export function ride(s: SessionPlus, from: number, to: number, c: Controls | ((ms: number) => Controls) = still, others: OtherRider[] = [], each?: (ms: number) => void): GameEvent[] {
  const all: GameEvent[] = []; for (let i = Math.round(from / FRAME) + 1; i * FRAME <= to + 1e-6; i++) { const ms = i * FRAME; each?.(ms); all.push(...s.update(ms, typeof c === 'function' ? c(ms) : c, others).map(e => ({ ...e }))); } return all;
}
export type Person = OtherRider & { put(s: number, d: number, v: number, flags?: number): void };
export const person = (id: string, track: Road = plain): Person => {
  const state: RiderNetState = newNetState();
  return { id, name: id, bot: false, state, put(s, d, v, flags = 0) { const p = track.at(s), l = 1 / Math.hypot(p.tx, p.tz); Object.assign(state, { x: p.x - p.tz * l * d, y: track.surfaceY(s, d), z: p.z + p.tx * l * d, vx: p.tx * v, vy: p.ty * v, vz: p.tz * v, yaw: Math.atan2(p.tx, p.tz), s, flags }); } };
};
export const has = <T extends GameEvent['type']>(all: GameEvent[], type: T) => all.filter((e): e is Extract<GameEvent, { type: T }> => e.type === type);
let n = 0; export const deed = (kind: ActionKind, t: number, target = 'me', a = 0, b = 1): RiderAction => ({ n: ++n, kind, t: Math.round(t), target, a, b });

/** A session that has its energy full at 8 s, rolling at about 15 m/s down a plain road. */
export function ready(who: number, o: Partial<SessionOptions> = {}, others: OtherRider[] = [], track = plain, ground = plainGround, c: Controls = act({ tuck: true })): SessionPlus {
  const s = open({ who, gear: characterOf(who).gears[0], ...o }, track, ground); ride(s, 0, 9000, c, others); charge(s); return s;
}
/** Crates are the only way to fill it from outside. */
export function charge(s: SessionPlus): void { s.charge(1000); }
