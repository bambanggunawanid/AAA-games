/** Puts everything that moves into the picture: riders with boards, cars, gulls, tyre marks, smoke and dust. */
import type { CarView, RiderState } from '../game/types.ts';
import type { RiderNetState } from '../net/types.ts';
import { RiderFlags } from '../net/types.ts';
import type { Engine } from '../engine/engine.ts';
import { createRiders, type RiderView, type Riders } from '../engine/riders.ts';
import { type Mat4, type Quat, type V3, m4, quat, smooth, v3 } from '../engine/math.ts';

export interface Cast { riders: RiderView[]; cars: readonly CarView[]; dt: number; time: number; eye: V3 }
export interface Stage { readonly riders: Riders | null; draw(c: Cast): void; /** Nothing on screen now is where it was a frame ago. */ cut(): void; clear(): void }

const linear = (c: number) => [c >> 16 & 255, c >> 8 & 255, c & 255].map(x => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
const Y: V3 = [0, 1, 0];

export function createStage(engine: Engine): Stage {
  const { scene, lib, land, track } = engine.shared, riders = createRiders(engine.shared), parts = new Map<string, { m: Mat4; prev: Mat4; tick: number }>(); let tick = 0;
  const put = (id: string, model: string, m: Mat4, tint?: number[], extra?: number[], lod = 0, shadow = true) => {
    let p = parts.get(id); if (!p || p.tick !== tick - 1) { p ??= { m: m4.make(), prev: m4.make(), tick }; p.prev.set(m); p.m.set(m); parts.set(id, p); } else { const k = p.prev; p.prev = p.m; p.m = k; p.m.set(m); }
    p.tick = tick; scene.add({ model, m: p.m, prev: p.prev, tint, extra, lod, shadow });
  };
  /** What a rider threw up lately, carried over so that thin smoke still comes out evenly at every frame rate. */
  const owed = new Map<string, { smoke: number; dust: number; glove: number; down: boolean; marks: boolean }>();
  const ground = (x: number, z: number, s: number): number => { const p = track.project(x, z, s), r = track.at(p.s), over = Math.abs(p.d) - (p.d < 0 ? r.hwl : r.hwr); return over < 2.2 || r.flags & 4 ? track.surfaceY(p.s, p.d) : land.height(x, z); };

  function trail(v: RiderView, dt: number, eye: V3): void {
    const st = v.state as RiderNetState & Partial<RiderState>, id = v.id; let o = owed.get(id); if (!o) owed.set(id, o = { smoke: 0, dust: 0, glove: 0, down: false, marks: false });
    const speed = st.speed ?? Math.hypot(st.vx, st.vy, st.vz), far = v3.len(v3.sub([st.x, st.y, st.z], eye)), vel: V3 = [st.vx, st.vy, st.vz], down = (st.flags & RiderFlags.Crashed) !== 0, up = (st.flags & RiderFlags.Airborne) !== 0;
    const at = track.project(st.x, st.z, st.s), road = track.at(at.s), over = Math.abs(at.d) - (at.d < 0 ? road.hwl : road.hwr), paved = over < 0.05 || (road.flags & 4) !== 0;
    if (down && !o.down && far < 160) { const p: V3 = [st.x, st.y + 0.25, st.z], w = v3.mul(vel, 0.45); engine.effects.emit(paved ? 'smoke' : 'dust', p, w, 14, 1.6, 1.3); engine.effects.emit(paved ? 'grit' : 'straw', p, v3.mul(vel, 0.6), 26, 2.6); }
    o.down = down; const wheels = riders?.wheels(id), slip = down || up ? 0 : Math.max(0, st.slide - 0.12) / 0.88;
    if (!wheels || down || up || far > 140) { if (o.marks) { for (let i = 0; i < 2; i++) engine.road.mark(`${id}${i}`, [0, 0, 0], [1, 0, 0], 0); o.marks = false; } return; }
    const move = v3.norm([st.vx, 0, st.vz]), side = v3.norm(v3.cross(move, Y)), mark = paved && speed > 4 ? smooth(0.1, 0.6, slip) * smooth(4, 9, speed) : 0;
    wheels.forEach((w, i) => engine.road.mark(`${id}${i}`, w, side, mark)); o.marks = mark > 0.02;
    const near = 1 - smooth(50, 140, far), n = (k: 'smoke' | 'dust' | 'glove', rate: number) => { o![k] += rate * near * dt; const c = Math.floor(o![k]); o![k] -= c; return Math.min(c, 8); }, pick = () => wheels[Math.random() < 0.5 ? 0 : 1];
    if (paved) for (let c = n('smoke', slip * smooth(5, 19, speed) * (v.hero ? 62 : 34)); c > 0; c--) engine.effects.emit('smoke', pick(), [st.vx * 0.32, 0.22, st.vz * 0.32], 1, 0.35, 0.55 + 0.75 * slip);
    else for (let c = n('dust', smooth(2, 12, speed) * (24 + 40 * slip)); c > 0; c--) { engine.effects.emit('dust', pick(), [st.vx * 0.38, 0.5, st.vz * 0.38], 1, 0.6, 0.8); if (over > 2 && Math.random() < 0.6) engine.effects.emit('straw', pick(), [st.vx * 0.5, 1.2, st.vz * 0.5], 1, 1.4); }
    const g = riders?.glove(id); if (g && speed > 3) for (let c = n('glove', 26 * smooth(3, 14, speed)); c > 0; c--) engine.effects.emit(Math.random() < 0.3 ? 'smoke' : 'grit', g, [st.vx * 0.55, 0.5, st.vz * 0.55], 1, 0.8, 0.4);
  }

  /* ---- cars ---- */
  const hub = (car: string, w: string): V3 => lib.models.get(`${car}/${w}`)?.pivot ?? [0, 0.33, 0], WHEELS = [['wheel_fl', 1], ['wheel_fr', 1], ['wheel_rl', 0], ['wheel_rr', 0]] as const;
  function drive(c: CarView, eye: V3): void {
    const d = Math.hypot(c.x - eye[0], c.z - eye[2]); if (d > 1100) return; const id = `car${c.id}`, lod = d < 26 ? 0 : d < 90 ? 1 : 2;
    const q = quat.mul(quat.mul(quat.axis(Y, c.yaw), quat.axis([1, 0, 0], -c.pitch)), quat.axis([0, 0, 1], c.roll)), body = m4.trs(m4.make(), [c.x, c.y, c.z], q, 1); put(id, c.kind, body, linear(c.tint), undefined, lod);
    if (d < 260) for (const [w, front] of WHEELS) { const spin: Quat = quat.mul(quat.axis(Y, front ? c.steer : 0), quat.axis([1, 0, 0], c.wheel)); put(`${id}${w}`, `${c.kind}/${w}`, m4.mul(m4.make(), body, m4.trs(m4.make(), hub(c.kind, w), spin, 1)), undefined, undefined, lod ? 1 : 0); }
  }

  /* ---- gulls ---- */
  const flocks = (land.info.gulls ?? []).slice(0, 12).map((g, i) => ({ x: g[0], y: g[1], z: g[2], r: g[3] || 25, n: 2 + (i % 3), seed: i * 2.4 })), hasGull = lib.models.has('gull');
  function birds(time: number, eye: V3): void {
    if (hasGull) flocks.forEach((f, i) => {
      if (Math.hypot(f.x - eye[0], f.z - eye[2]) > 700) return;
      for (let k = 0; k < f.n; k++) {
        const r = f.r * (0.55 + 0.35 * k), dir = (i + k) % 2 ? 1 : -1, w = 8.5 / r, a = f.seed + k * 2.1 + dir * time * w, y = f.y + 3 * Math.sin(time * 0.23 + k * 2 + f.seed) + k * 2.2;
        const q = quat.mul(quat.mul(quat.axis(Y, dir > 0 ? -a : Math.PI - a), quat.axis([1, 0, 0], -0.05 * Math.cos(time * 0.23 + k * 2 + f.seed))), quat.axis([0, 0, 1], dir * 0.42));
        put(`gull${i}.${k}`, 'gull', m4.trs(m4.make(), [f.x + Math.cos(a) * r, y, f.z + Math.sin(a) * r], q, 1), undefined, [1, f.seed * 3 + k * 1.7, 0, 0], 0, false);
      }
    });
  }

  return {
    riders,
    draw({ riders: list, cars, dt, time, eye }) {
      tick++; scene.begin(); riders?.draw(list, dt, time, eye, ground); for (const c of cars) drive(c, eye); birds(time, eye);
      if (dt > 0) { for (const v of list) trail(v, dt, eye); engine.effects.update(dt, (x, z) => land.height(x, z)); }
      if (tick % 600 === 0) for (const [k, p] of parts) if (p.tick < tick - 600) parts.delete(k);
    },
    cut() { parts.clear(); for (const id of owed.keys()) riders?.jump(id); },
    clear() { parts.clear(); owed.clear(); engine.effects.clear(); engine.road.clearMarks(); },
  };
}
