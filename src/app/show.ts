/** Everything around the ride that moves and shines by itself: balloons, planes, the mothership, crates, rockets, plasma, blasts, fireworks. */
import type { ArenaView, CrateKind } from '../game/types.ts';
import type { Engine } from '../engine/engine.ts';
import { type Mat4, type Quat, type V3, m4, quat, smooth, v3 } from '../engine/math.ts';
import type { RiderNetState } from '../net/types.ts';
import type { Lights } from './lights.ts';

export type Put = (id: string, model: string, m: Mat4, tint?: number[], extra?: number[], lod?: number, shadow?: boolean) => void;
export interface Heard { /** Fireworks that burst since the last call of draw. */ bursts: V3[]; drones: { id: string; x: number; y: number; z: number; vx: number; vy: number; vz: number }[]; planes: { id: string; x: number; y: number; z: number; vx: number; vy: number; vz: number }[]; burners: { id: string; x: number; y: number; z: number; on: number }[]; ufo: { x: number; y: number; z: number } | null }
export interface Show {
  readonly heard: Heard;
  draw(put: Put, lights: Lights, eye: V3, time: number, dt: number, arena: ArenaView | null): void;
  /** The drone that flies beside a rider. */
  drone(put: Put, lights: Lights, id: string, st: RiderNetState, eye: V3, time: number, dt: number): void;
  /** Sound and light of a drone that is drawn with its rider. */
  hum(lights: Lights, id: string, p: V3, st: RiderNetState, eye: V3): void;
  /** Something bursts at `at`. */
  blast(kind: 'rocket' | 'plasma' | 'zap' | 'board' | 'quake' | 'ground', at: V3, size: number): void;
  fireworks(shells: number): void;
  clear(): void;
}
const Y: V3 = [0, 1, 0], X: V3 = [1, 0, 0], Z: V3 = [0, 0, 1];
const FIRE = [1, 0.5, 0.16], HOT = [1, 0.82, 0.5], PLASMA = [0.42, 1, 0.62], ZAP = [0.35, 0.85, 1], VIOLET = [0.55, 0.32, 1], CRATE: Record<CrateKind, number[]> = { rocket: [1, 0.42, 0.1], drone: [0.2, 0.85, 1], energy: [1, 0.85, 0.25] };
const SHELLS = [[1, 0.36, 0.2], [1, 0.8, 0.3], [0.4, 0.75, 1], [0.95, 0.4, 0.85], [0.5, 1, 0.6], [1, 0.95, 0.85]];

export function createShow(engine: Engine): Show {
  const { track, land, lib } = engine.shared, G = engine.glows, span = track.finish - track.start;
  const at = (s: number, d: number, up: number): V3 => { const r = track.at(s), x = r.x + r.rx * d, z = r.z + r.rz * d; return [x, Math.max(land.height(x, z), r.y) + up, z]; };
  // balloons stand over the land side of the road, near enough to be admired, never in the way
  const balloons = [[0.03, -170, 62], [0.13, 260, 95], [0.27, -240, 80], [0.42, 210, 70], [0.58, -190, 75], [0.72, 280, 110], [0.87, -160, 58], [0.985, 150, 46], [1.0, -210, 88]].map(([k, d, up], i) => ({ p: at(track.start + span * k, d, up), model: `balloon_${'abcd'[i % 4]}`, seed: i * 1.7 }));
  const mid = track.at(track.start + span * 0.55), top = track.at(track.start).y, planes = [
    { cx: mid.x, cz: mid.z, rx: 1150, rz: 760, y: top + 70, speed: 40, dir: 1, seed: 0.4, banner: true }, { cx: track.at(track.finish).x - 260, cz: track.at(track.finish).z, rx: 700, rz: 900, y: 175, speed: 52, dir: -1, seed: 2.6, banner: false }];
  const heard: Heard = { bursts: [], drones: [], planes: [], burners: [], ufo: null };
  interface Blast { p: V3; age: number; life: number; size: number; rgb: number[]; ring: boolean; light: number }
  interface Star { p: V3; v: V3; age: number; life: number; rgb: number[]; size: number }
  const blasts: Blast[] = [], stars: Star[] = [], shells: { t: number; p: V3; v: V3; fuse: number; rgb: number[] }[] = []; let hadUfo = 0, ufoAt: V3 = [0, 0, 0], ufoYaw = 0;
  const turn = (yaw: number, pitch = 0, roll = 0): Quat => quat.mul(quat.mul(quat.axis(Y, yaw), quat.axis(X, pitch)), quat.axis(Z, roll)), mat = (p: V3, q: Quat, k = 1) => m4.trs(m4.make(), p, q, k), far = (p: V3, eye: V3) => Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]);
  const burst = (p: V3, rgb: number[], n: number, speed: number, life: number, size: number, up = 0) => { for (let i = 0; i < n && stars.length < 420; i++) { const z = Math.random() * 2 - 1, a = Math.random() * 6.283, r = Math.sqrt(1 - z * z), k = speed * (0.75 + 0.35 * Math.random()); stars.push({ p: [...p] as V3, v: [Math.cos(a) * r * k, z * k + up, Math.sin(a) * r * k], age: 0, life: life * (0.7 + 0.5 * Math.random()), rgb, size }); } };

  const flock = new Map<string, { p: V3; v: V3; yaw: number; seen: number }>(), hubs = (): V3[] => ['rotor_0', 'rotor_1', 'rotor_2', 'rotor_3'].map((n, i) => (lib.gltf.get('gear')?.nodes.find(x => x.name === n)?.t ?? [i & 1 ? 0.19 : -0.19, 0.05, i & 2 ? 0.19 : -0.19]) as V3); let rotors: V3[] | null = null;

  return {
    heard,
    drone(put, lights, id, st, eye, time, dt) {
      if (!lib.models.has('drone')) return; const fx = Math.sin(st.yaw), fz = Math.cos(st.yaw), want: V3 = [st.x + fz * 0.95 - fx * 0.25, st.y + 2.15 + 0.07 * Math.sin(time * 3.1), st.z - fx * 0.95 - fz * 0.25];
      let o = flock.get(id); if (!o) flock.set(id, o = { p: v3.add(want, [0, 5, 0]), v: [st.vx, st.vy, st.vz], yaw: st.yaw, seen: time }); const was = o.p, k = 1 - Math.exp(-dt * 7);
      o.p = v3.add(v3.mad(o.p, [st.vx, st.vy, st.vz], dt), v3.mul(v3.sub(want, v3.mad(o.p, [st.vx, st.vy, st.vz], dt)), k)); if (Math.hypot(o.p[0] - want[0], o.p[1] - want[1], o.p[2] - want[2]) > 9) o.p = want; if (dt > 0) o.v = v3.mul(v3.sub(o.p, was), 1 / dt); o.yaw += Math.atan2(Math.sin(st.yaw - o.yaw), Math.cos(st.yaw - o.yaw)) * k; o.seen = time;
      const d = far(o.p, eye); if (d > 420) return; const body = mat(o.p, turn(o.yaw, 0.16 + 0.02 * Math.sin(time * 5), -0.25 * st.lean)); put(`drone_${id}`, 'drone', body, undefined, undefined, d < 26 ? 0 : 1); rotors ??= hubs();
      if (d < 110) rotors.forEach((h, i) => put(`rotor_${id}${i}`, 'drone_rotor', m4.mul(m4.make(), body, mat(h, quat.axis(Y, time * (i & 1 ? 71 : -67)), 1)), undefined, undefined, 0, false));
      G.orb(m4.point(body, [0, -0.02, -0.22]), 0.11, Math.floor(time * 2) % 2 ? [1, 0.12, 0.08] : [0.1, 0.8, 1], 1.6); heard.drones.push({ id, x: o.p[0], y: o.p[1], z: o.p[2], vx: o.v[0], vy: o.v[1], vz: o.v[2] });
      if (engine.night && d < 60) lights.add(o.p, [0.5, 0.8, 1], 9, 12, [fx * 0.5, -0.8, fz * 0.5], 40);
    },
    hum(lights, id, p, st, eye) { const d = far(p, eye); if (d > 420) return; heard.drones.push({ id, x: p[0], y: p[1], z: p[2], vx: st.vx, vy: st.vy, vz: st.vz }); if (engine.night && d < 60) lights.add(p, [0.5, 0.8, 1], 9, 12, [Math.sin(st.yaw) * 0.5, -0.8, Math.cos(st.yaw) * 0.5], 40); },
    blast(kind, p, size) {
      const big = kind === 'rocket' || kind === 'board', rgb = kind === 'plasma' ? PLASMA : kind === 'zap' ? ZAP : kind === 'quake' ? [1, 0.8, 0.55] : FIRE; blasts.push({ p, age: 0, life: big ? 0.55 : 0.3, size, rgb, ring: big || kind === 'quake', light: big ? 46 : 12 });
      if (kind === 'quake' || kind === 'ground') { engine.effects.emit('dust', v3.add(p, [0, 0.2, 0]), [0, 1.2, 0], 26, 5 * size, 1.4); return; }
      engine.effects.emit('spark', p, [0, 2.5, 0], big ? 60 : 16, big ? 9 : 4.5, big ? 2.2 : 1.2); if (big) { engine.effects.emit('smoke', p, [0, 2.2, 0], 22, 3.2 * size, 2.6); engine.effects.emit('grit', p, [0, 3, 0], 20, 6); burst(p, kind === 'board' ? VIOLET : HOT, 26, 13 * size, 0.5, 0.16, 3); }
    },
    fireworks(n) { const f = track.at(track.finish); for (let i = 0; i < n; i++) { const d = (Math.random() - 0.5) * 120, x = f.x + f.rx * d - f.tx * -90, z = f.z + f.rz * d - f.tz * -90; shells.push({ t: -i * 0.42 - Math.random() * 0.3, p: [x, Math.max(1, land.height(x, z)), z], v: [(Math.random() - 0.5) * 9, 52 + Math.random() * 16, (Math.random() - 0.5) * 9], fuse: 1.7 + Math.random() * 0.7, rgb: SHELLS[Math.floor(Math.random() * SHELLS.length)] }); } },
    clear() { blasts.length = stars.length = shells.length = 0; hadUfo = 0; flock.clear(); },
    draw(put, lights, eye, time, dt, arena) {
      heard.planes.length = heard.burners.length = heard.bursts.length = heard.drones.length = 0; heard.ufo = null; for (const [id, o] of flock) if (time - o.seen > 0.5 || time < o.seen) flock.delete(id); const night = engine.night;
      if (lib.models.has('balloon_a')) for (const [i, b] of balloons.entries()) {
        const p: V3 = [b.p[0] + 26 * Math.sin(time * 0.021 + b.seed), b.p[1] + 5 * Math.sin(time * 0.05 + b.seed * 2), b.p[2] + 26 * Math.cos(time * 0.017 + b.seed)], d = far(p, eye); if (d > 4200) continue;
        put(`balloon${i}`, b.model, mat(p, turn(b.seed + time * 0.02, 0.02 * Math.sin(time * 0.4 + b.seed))), undefined, undefined, d < 190 ? 0 : 1, d < 260);
        const beat = (time * 0.11 + b.seed) % 1, on = smooth(0, 0.02, beat) * smooth(0.34, 0.28, beat), f: V3 = [p[0], p[1] + 2.9, p[2]]; heard.burners.push({ id: `b${i}`, x: f[0], y: f[1], z: f[2], on });
        if (on > 0.01) { G.flame(f, Y, 3.4, 0.42, HOT, 3.5 * on); if (night) { G.orb([p[0], p[1] + 12, p[2]], 9.5, [1, 0.52, 0.2], 0.30 * on); lights.add([p[0], p[1] + 9, p[2]], FIRE, 60 * on, 46); } }
      }
      if (lib.models.has('plane')) for (const [i, a] of planes.entries()) {
        const w = a.speed / Math.max(a.rx, a.rz) * a.dir, u = a.seed + time * w, p: V3 = [a.cx + Math.cos(u) * a.rx, a.y + 14 * Math.sin(u * 2 + 1), a.cz + Math.sin(u) * a.rz], vx = -Math.sin(u) * a.rx * w, vz = Math.cos(u) * a.rz * w, yaw = Math.atan2(vx, vz), d = far(p, eye); if (d > 3600) continue;
        const q = turn(yaw, 0.02, a.dir * 0.22), body = mat(p, q), hub = lib.models.get('plane')?.file ? lib.gltf.get('event')?.nodes.find(n => n.name === 'prop')?.t ?? [0, 0.1, 2.4] : [0, 0.1, 2.4]; put(`plane${i}`, 'plane', body, undefined, undefined, d < 220 ? 0 : 1, false); put(`prop${i}`, 'propeller', m4.mul(m4.make(), body, mat(hub as V3, quat.axis(Z, time * 95), 1)), undefined, undefined, 0, false);
        if (a.banner) { const back = m4.point(body, [0, -0.6, -24]), qb = turn(Math.atan2(vx, vz) - a.dir * 0.05); G.streak(m4.point(body, [0, 0, -4]), back, 0.015, [0.05, 0.05, 0.05], 1); put(`banner${i}`, 'banner', mat(back, qb, 1.5), undefined, [2, a.seed, 0, 0], d < 400 ? 0 : 1, false); }
        heard.planes.push({ id: `p${i}`, x: p[0], y: p[1], z: p[2], vx, vy: 0, vz }); if (night && Math.floor(time * 1.2 + i) % 2) { G.orb(m4.point(body, [4.7, 0.1, 0]), 0.5, [1, 0.1, 0.06], 3); G.orb(m4.point(body, [-4.7, 0.1, 0]), 0.5, [0.1, 1, 0.3], 3); }
      }

      /* the mothership comes down out of the sun and leaves the same way */
      const u = arena?.ufo; if (u) { ufoAt = [u.x, u.y, u.z]; ufoYaw = u.yaw; } hadUfo += ((u ? 1 : 0) - hadUfo) * (1 - Math.exp(-dt * 1.4));
      if (hadUfo > 0.01) {
        const k = 1 - hadUfo, p: V3 = [ufoAt[0] - 900 * k * k, ufoAt[1] + 420 * k * k + 1.4 * Math.sin(time * 0.9), ufoAt[2] + 290 * k * k], q = turn(ufoYaw + time * 0.05, 0.05 * Math.sin(time * 0.7), 0.05 * Math.cos(time * 0.6)), d = far(p, eye);
        put('ufo', 'ufo', mat(p, q), undefined, undefined, d < 260 ? 0 : 1); put('ufo_ring', 'ufo_ring', m4.mul(m4.make(), mat(p, q), mat([0, 0, 0], quat.axis(Y, time * 0.8))), undefined, undefined, d < 260 ? 0 : 1, false);
        G.orb([p[0], p[1] - 1.2, p[2]], 7, VIOLET, 0.5 + 0.2 * Math.sin(time * 5)); lights.add([p[0], p[1] - 4, p[2]], VIOLET, night ? 60 : 26, 70, [0, -1, 0], 70); heard.ufo = { x: p[0], y: p[1], z: p[2] };
        for (const s of arena?.strikes ?? []) {
          const spot: V3 = [s.x, s.y + 0.12, s.z];
          if (s.fire > 0) { const f = 1 - s.fire; G.streak([p[0], p[1] - 1, p[2]], spot, 0.5, [0.75, 0.55, 1], 5 * f, s.r * 0.75); G.orb([s.x, s.y + 0.6, s.z], s.r * 2.2, VIOLET, 3.2 * f); lights.add([s.x, s.y + 1.6, s.z], VIOLET, 60 * f, 26); }
          else { const n = 14; for (let i = 0; i < n; i++) { const a = i / n * 6.283 + time * 2, r = s.r * (1.25 - 0.25 * s.warn); G.orb([s.x + Math.cos(a) * r, s.y + 0.16, s.z + Math.sin(a) * r], 0.13 + 0.12 * s.warn, [1, 0.16 + 0.3 * (1 - s.warn), 0.5], 1.4 + 2.4 * s.warn); } }
        }
      }

      /* crates float and turn; rockets, plasma and sparks from the drones */
      for (const c of arena?.crates ?? []) { const p: V3 = [c.x, c.y + 0.10 * Math.sin(time * 2.6 + c.id), c.z]; put(`crate${c.id}`, `crate_${c.kind}`, mat(p, quat.axis(Y, time * 1.5 + c.id)), undefined, undefined, far(p, eye) < 40 ? 0 : 1); G.orb(p, 1.15, CRATE[c.kind], 0.32 + 0.08 * Math.sin(time * 5 + c.id)); if (night) lights.add(p, CRATE[c.kind], 2.4, 9); }
      for (const s of arena?.shots ?? []) {
        const p: V3 = [s.x, s.y, s.z], v: V3 = [s.vx, s.vy, s.vz], l = v3.len(v) || 1, d = v3.mul(v, 1 / l);
        if (s.kind === 'rocket') { put(`shot${s.id}`, 'rocket', mat(p, turn(Math.atan2(d[0], d[2]), -Math.asin(Math.max(-1, Math.min(1, d[1])))))); const tail = v3.mad(p, d, -0.24); G.flame(tail, v3.mul(d, -1), 1.7, 0.17, HOT, 7); G.orb(tail, 0.55, FIRE, 2.6); lights.add(tail, FIRE, 20, 20); engine.effects.emit('smoke', tail, v3.mul(d, -3), 1, 0.4, 0.55); }
        else { const c = s.kind === 'plasma' ? PLASMA : ZAP, w = s.kind === 'plasma' ? 0.34 : 0.12; G.orb(p, w * 1.7, c, 3.4); G.streak(v3.mad(p, d, -(s.kind === 'plasma' ? 1.9 : 3.2)), p, w * 0.12, c, 3, w * 0.55); lights.add(p, c, 7, 11); }
      }

      /* blasts and fireworks */
      for (let i = shells.length - 1; i >= 0; i--) {
        const s = shells[i]; s.t += dt; if (s.t < 0) continue; s.v[1] -= 9.8 * dt; s.p = v3.mad(s.p, s.v, dt); G.streak(v3.mad(s.p, v3.norm(s.v), -3.5), s.p, 0.03, HOT, 2.4, 0.13);
        if (s.t > s.fuse) { shells.splice(i, 1); burst(s.p, s.rgb, 74, 23, 1.9, 0.62); heard.bursts.push(s.p); blasts.push({ p: s.p, age: 0, life: 0.45, size: 5, rgb: s.rgb, ring: false, light: 0 }); }
      }
      for (let i = stars.length - 1; i >= 0; i--) { const s = stars[i]; s.age += dt; if (s.age > s.life) { stars.splice(i, 1); continue; } const k = Math.exp(-1.25 * dt); s.v = [s.v[0] * k, s.v[1] * k - 5.5 * dt, s.v[2] * k]; const was = s.p; s.p = v3.mad(s.p, s.v, dt); const t = s.age / s.life; G.streak(v3.mad(was, s.v, -0.05), s.p, s.size * 0.10, s.rgb, 2.6 * (1 - t) ** 1.4 * (t > 0.6 ? 0.7 + 0.3 * Math.sin(s.age * 50 + i) : 1), s.size * 0.42); }
      for (let i = blasts.length - 1; i >= 0; i--) { const b = blasts[i], t = (b.age += dt) / b.life; if (t >= 1) { blasts.splice(i, 1); continue; } const k = (1 - t) ** 2; G.orb(b.p, b.size * (1.3 + 2.4 * t), b.rgb, 7 * k); if (b.ring) G.ring(v3.add(b.p, [0, 0.2, 0]), b.size * (1 + 6 * t), b.rgb, 1.3 * k); if (b.light) lights.add(v3.add(b.p, [0, 0.8, 0]), b.rgb, b.light * k, 14 + b.size * 14); }
    },
  };
}
