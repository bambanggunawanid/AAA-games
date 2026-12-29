/** Puts everything that moves into the picture: riders with boards, cars, gulls, tyre marks, smoke and dust. */
import type { ArenaView, CarView, GameEvent, RiderState } from '../game/types.ts';
import type { RiderNetState } from '../net/types.ts';
import { RiderFlags } from '../net/types.ts';
import type { Engine } from '../engine/engine.ts';
import { createRiders, type RiderView, type Riders } from '../engine/riders.ts';
import { type Mat4, type Quat, type V3, m4, quat, smooth, v3 } from '../engine/math.ts';
import type { Down } from '../game/fallen.ts';
import type { SkillId } from '../game/roster.ts';
import { createLights, linear } from './lights.ts';
import { type Heard, type Seen, createShow } from './show.ts';

export interface Cast { riders: RiderView[]; cars: readonly CarView[]; dt: number; time: number; eye: V3; ahead: V3; /** How far the corners of the picture lie from its middle, one metre away. The light way says so, and then what lies outside is not worked out and others get their poses less often. */ wide?: number; arena?: ArenaView | null }
export interface Stage {
  readonly riders: Riders | null; draw(c: Cast): void;
  /** Pictures for what happened: sparks, flying cones, blasts. */
  happened(e: GameEvent): void;
  fireworks(shells: number): void;
  /** The launcher on the shoulder, or back on the back. */
  aim(id: string, on: boolean): void;
  /** What in the sky can be heard. */
  readonly heard: Heard;
  /** Nothing on screen now is where it was a frame ago. */ cut(): void; clear(): void;
}

/** What a body does when its skill begins, and the colour of the flash. */
const GESTURE: Partial<Record<SkillId, string>> = { wind: 'signal', glue: 'signal', quake: 'stomp', dash: 'cast', blink: 'cast', well: 'cast' };
const GLOWS: Record<SkillId, number[]> = { wind: [0.5, 0.85, 1], glue: [0.4, 1, 0.7], quake: [1, 0.6, 0.3], dash: [1, 0.85, 0.3], bullet: [0.6, 0.7, 1], leap: [1, 0.5, 0.2], blink: [0.55, 0.32, 1], well: [1, 0.46, 0.14] };
const Y: V3 = [0, 1, 0];

export function createStage(engine: Engine): Stage {
  const { scene, lib, land, track, sight } = engine.shared, riders = createRiders(engine.shared), parts = new Map<string, { m: Mat4; prev: Mat4; tick: number }>(), lights = createLights(engine), show = createShow(engine), G = engine.glows; let tick = 0;
  const put = (id: string, model: string, m: Mat4, tint?: number[], extra?: number[], lod = 0, shadow = true, hidden = false) => {
    let p = parts.get(id); if (!p || p.tick !== tick - 1) { p ??= { m: m4.make(), prev: m4.make(), tick }; p.prev.set(m); p.m.set(m); parts.set(id, p); } else { const k = p.prev; p.prev = p.m; p.m = k; p.m.set(m); }
    p.tick = tick; scene.add({ model, m: p.m, prev: p.prev, tint, extra, lod, shadow, hidden });
  };
  /** Whether a ball of radius `r` can be in the picture. What lies beside or behind the camera is not worked out, unless it is so near that its shadow comes along. */
  const lens = { x: 0, y: 0, z: 0, ax: 0, ay: 0, az: 1, wide: 0 }, there: Seen = (x, y, z, r) => {
    if (!lens.wide) return true; const dx = x - lens.x, dy = y - lens.y, dz = z - lens.z, deep = dx * lens.ax + dy * lens.ay + dz * lens.az; if (deep < -r) return false; const w = Math.max(0, deep) * lens.wide + r * Math.hypot(1, lens.wide); return dx * dx + dy * dy + dz * dz - deep * deep < w * w;
  }, NEAR = 60;
  const paints = new Map<number, number[]>(), paint = (c: number): number[] => { let p = paints.get(c); if (!p) paints.set(c, p = linear(c)); return p; };
  /** What a rider threw up lately, carried over so that thin smoke still comes out evenly at every frame rate. */
  const owed = new Map<string, { smoke: number; dust: number; glove: number; spark: number; down: boolean; marks: boolean }>();
  const ground = (x: number, z: number, s: number): number => { const p = track.project(x, z, s), r = track.at(p.s), over = Math.abs(p.d) - (p.d < 0 ? r.hwl : r.hwr); return over < 2.2 || r.flags & 4 ? track.surfaceY(p.s, p.d) : land.height(x, z); };

  function trail(v: RiderView, dt: number, eye: V3): void {
    const st = v.state as RiderNetState & Partial<RiderState>, id = v.id; let o = owed.get(id); if (!o) owed.set(id, o = { smoke: 0, dust: 0, glove: 0, spark: 0, down: false, marks: false });
    const far = Math.hypot(st.x - eye[0], st.y - eye[1], st.z - eye[2]); if (far > 160 && !o.marks && !v.body) { o.down = (st.flags & RiderFlags.Crashed) !== 0; return; }
    const speed = st.speed ?? Math.hypot(st.vx, st.vy, st.vz), vel: V3 = [st.vx, st.vy, st.vz], down = (st.flags & RiderFlags.Crashed) !== 0, up = (st.flags & RiderFlags.Airborne) !== 0;
    const at = track.project(st.x, st.z, st.s), road = track.at(at.s), over = Math.abs(at.d) - (at.d < 0 ? road.hwl : road.hwr), paved = over < 0.05 || (road.flags & 4) !== 0;
    if (v.body && far < 160) drag(v.body, o, dt, 1 - smooth(50, 160, far)); else if (down && !o.down && far < 160) { const p: V3 = [st.x, st.y + 0.25, st.z], w = v3.mul(vel, 0.45); engine.effects.emit(paved ? 'smoke' : 'dust', p, w, 14, 1.6, 1.3); engine.effects.emit(paved ? 'grit' : 'straw', p, v3.mul(vel, 0.6), 26, 2.6); }
    o.down = down; const wheels = riders?.wheels(id), slip = down || up ? 0 : Math.max(0, st.slide - 0.12) / 0.88;
    if (!wheels || down || up || far > 140) { if (o.marks) { for (let i = 0; i < 2; i++) engine.road.mark(`${id}${i}`, [0, 0, 0], [1, 0, 0], 0); o.marks = false; } return; }
    const move = v3.norm([st.vx, 0, st.vz]), side = v3.norm(v3.cross(move, Y)), mark = paved && speed > 4 ? smooth(0.1, 0.6, slip) * smooth(4, 9, speed) : 0;
    wheels.forEach((w, i) => engine.road.mark(`${id}${i}`, w, side, mark)); o.marks = mark > 0.02;
    const near = 1 - smooth(50, 140, far), n = (k: 'smoke' | 'dust' | 'glove', rate: number) => { o![k] += rate * near * dt; const c = Math.floor(o![k]); o![k] -= c; return Math.min(c, 8); }, pick = () => wheels[Math.random() < 0.5 ? 0 : 1];
    if (paved) for (let c = n('smoke', slip * smooth(5, 19, speed) * (v.hero ? 62 : 34)); c > 0; c--) engine.effects.emit('smoke', pick(), [st.vx * 0.32, 0.22, st.vz * 0.32], 1, 0.35, 0.55 + 0.75 * slip);
    else for (let c = n('dust', smooth(2, 12, speed) * (24 + 40 * slip)); c > 0; c--) { engine.effects.emit('dust', pick(), [st.vx * 0.38, 0.5, st.vz * 0.38], 1, 0.6, 0.8); if (over > 2 && Math.random() < 0.6) engine.effects.emit('straw', pick(), [st.vx * 0.5, 1.2, st.vz * 0.5], 1, 1.4); }
    const g = riders?.glove(id); if (g && speed > 3) for (let c = n('glove', 26 * smooth(3, 14, speed)); c > 0; c--) engine.effects.emit(Math.random() < 0.3 ? 'smoke' : 'grit', g, [st.vx * 0.55, 0.5, st.vz * 0.55], 1, 0.8, 0.4);
  }

  /** What flies up where a body, or the board that has left it, drags over something: dust and grit from cloth and wood, sparks from the metal below the board. Little on asphalt: in low sun it
   *  soon hides the one it comes from. It comes up behind him and stays there; when he has become so slow that it would overtake him there is none any more. */
  function drag(d: Down, o: { smoke: number; dust: number; spark: number }, dt: number, near: number): void {
    const pace = Math.hypot(d.fall.vel[0], d.fall.vel[2]), fast = smooth(3.5, 7.5, pace), bx = -d.fall.vel[0] / (pace || 1) * 0.6, bz = -d.fall.vel[2] / (pace || 1) * 0.6, dark = engine.night ? 0.5 : 1;
    const { surface } = d.fall.body.place, loose = surface === 'gravel' || surface === 'grass', c = (k: 'smoke' | 'dust' | 'spark', rate: number) => { o[k] += rate * near * dt; const n = Math.floor(o[k]); o[k] -= n; return Math.min(n, 8); };
    for (let k = 0; k < 2; k++) {
      const s = d.fall.scrape[k], hard = smooth(0.8, 11, s.slip) * smooth(10, k ? 90 : 420, s.press); if (hard < 0.02) continue; const at: V3 = [s.x, s.y + 0.03, s.z], v = k ? [0, 0, 0] : d.fall.vel, ground = s.on === 'ground', up = k ? 1 : fast, from: V3 = k ? at : [at[0] + bx, at[1], at[2] + bz];
      if (ground && loose) { const n = c('dust', 70 * hard * up); if (n) { engine.effects.emit('dust', from, [v[0] * 0.15, 0.6, v[2] * 0.15], n, 0.9, 0.95); if (Math.random() < 0.7) engine.effects.emit('straw', at, [v[0] * 0.5, 1.5, v[2] * 0.5], n, 1.8); } continue; }
      const n = c('smoke', (k ? 14 : 22 * up) * hard * dark); if (n) { engine.effects.emit(ground && Math.random() < 0.7 ? 'smoke' : 'dust', from, [v[0] * 0.12, 0.25, v[2] * 0.12], n, 0.5, k ? 0.4 : 0.6); if (ground && n > 1) engine.effects.emit('grit', at, [v[0] * 0.6, 0.9, v[2] * 0.6], n >> 1, 0.9); }
      const m = k || s.on === 'fence' ? c('spark', (k ? 120 : 30) * hard) : 0; if (m && s.on !== 'thing') engine.effects.emit('spark', at, [v[0] * 0.5, 0.9, v[2] * 0.5], m, 1.8, 0.9);
    }
  }
  /** What of a body is so near to the ground that it takes the light of the sky from it: parts of him, and how thick they are there. */
  const LOW = [[0, 0.16], [1, 0.17], [2, 0.12], [3, 0.06], [4, 0.05], [5, 0.06], [6, 0.05], [7, 0.1], [8, 0.07], [9, 0.06], [10, 0.1], [11, 0.07], [12, 0.06]] as const;
  /** The light way of drawing knows no darkness where something touches the ground. In the shade whoever lies there would hover above the road. */
  function press(d: Down): void {
    const { body } = d.fall, { X } = body; for (const [k, r] of LOW) {
      const x = X[k * 3], z = X[k * 3 + 2], y = body.floor(x, z), high = X[k * 3 + 1] - y; if (high > 0.75) continue; const ax = (body.floor(x + 0.12, z) - body.floor(x - 0.12, z)) / 0.24, az = (body.floor(x, z + 0.12) - body.floor(x, z - 0.12)) / 0.24, l = 1 / Math.hypot(ax, 1, az);
      engine.effects.shade([x, y, z], [-ax * l, l, -az * l], r, Math.max(high * l, r));
    }
  }
  /** A single blow: `hard` in m/s. */
  function thud(e: Extract<GameEvent, { type: 'thud' }>): void {
    const fx = engine.effects, p: V3 = [e.x, e.y + 0.04, e.z], k = smooth(1, 9, e.hard), n = (most: number) => Math.round(most * (0.25 + 0.75 * k));
    if (e.on === 'soft') { fx.emit('dust', p, [0, 0.7 + k, 0], n(e.board ? 5 : 12), 1 + 1.4 * k, 0.8 + 0.7 * k); fx.emit('straw', p, [0, 1.4 + 1.5 * k, 0], n(e.board ? 8 : 18), 2.2); }
    else if (e.on === 'ground') { if (!e.board) { fx.emit('smoke', p, [0, 0.3, 0], n(3), 1 + 1.5 * k, 0.5 + 0.4 * k); fx.emit('dust', p, [0, 0.3, 0], n(4), 1.2 + 1.8 * k, 0.4 + 0.35 * k); } fx.emit('grit', p, [0, 0.8 + k, 0], n(e.board ? 4 : 7), 0.9 + 0.7 * k); if (e.board) fx.emit('spark', p, [0, 0.8, 0], n(9), 2.2, 0.9); }
    else if (e.on === 'wood') fx.emit('straw', p, [0, 1.2, 0], n(16), 2.4, 1.3);
    else if (e.on === 'steel') { fx.emit('spark', p, [0, 1.2, 0], n(e.board ? 18 : 8), 3, 1); G.orb(p, 0.3, [1, 0.7, 0.35], (e.board ? 2.4 : 0.9) * k); }
    else if (e.on === 'car') { fx.emit('grit', p, [0, 1.4, 0], n(10), 1.6 + 1.6 * k); fx.emit('smoke', p, [0, 0.6, 0], n(5), 1.4, 0.6); if (e.board) fx.emit('spark', p, [0, 1.2, 0], n(8), 2.6); }
    else { fx.emit('dust', p, [0, 0.7, 0], n(9), 1.4, 0.9); fx.emit('grit', p, [0, 1.4, 0], n(12), 2); if (e.board) fx.emit('spark', p, [0, 1, 0], n(8), 2.4); }
  }

  /* ---- cars ---- */
  /** Those that have hit somebody: how long ago, s, and how hard, 0..1. The nose ducks and the brakes light up; the car drives on, because its way is the same for everybody. */
  const shocks = new Map<number, { t: number; hard: number }>(), DUCK = 0.016, AXLE = 1.35;
  /** How far a lamp that shines into the eye seems to spread: at most `most` metres, but no more than a few degrees. Close by it would lie over the whole picture, and whoever stands before it would look like a ghost. */
  const blinds = (p: V3, eye: V3, most: number) => Math.min(most, 0.045 * Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]));
  /** Where the lamps of each car are, metres from its middle, up and ahead (art/blender/vehicles_*.py), a finger's breadth outside of their glass. */
  const LAMPS: Record<CarView['kind'], { head: V3; tail: V3 }> = { wagon: { head: [0.667, 0.723, 2.63], tail: [0.86, 0.752, -2.56] }, van: { head: [0.605, 0.8, 2.24], tail: [0.724, 0.905, -2.19] }, pickup: { head: [0.556, 0.681, 2.33], tail: [0.76, 0.767, -2.33] } };
  const hub = (car: string, w: string): V3 => lib.models.get(`${car}/${w}`)?.pivot ?? [0, 0.33, 0], WHEELS = [['wheel_fl', 1], ['wheel_fr', 1], ['wheel_rl', 0], ['wheel_rr', 0]] as const;
  const FAR = 340; function drive(c: CarView, eye: V3): void {
    const d = Math.hypot(c.x - eye[0], c.z - eye[2]); if (d > 1100) return; const shows = d < NEAR || there(c.x, c.y + 0.8, c.z, 14);          // its shadow is that long in the evening
    if (!shows && !(engine.night && d < 200)) return; const id = `car${c.id}`, lod = d < 26 ? 0 : d < 90 ? 1 : 2;
    const hidden = !!sight?.hides(c.x, c.y, c.z, c.s); if (hidden && d > FAR) return;                    // nearer than that its shadow or its light may still be seen
    const q = quat.mul(quat.mul(quat.axis(Y, c.yaw), quat.axis([1, 0, 0], -c.pitch)), quat.axis([0, 0, 1], c.roll)), stand = m4.trs(m4.make(), [c.x, c.y, c.z], q, 1); let body = stand; const shock = shocks.get(c.id);
    // it turns about its rear axle: whoever flies over the bonnet only gets more room, and the wheels stay on the road
    if (shock) { const a = DUCK * shock.hard * Math.max(0, Math.sin(9 * shock.t)) * Math.exp(-2.6 * shock.t) * 1.5; body = m4.mul(m4.make(), stand, m4.trs(m4.make(), [0, -a * AXLE, 0], quat.axis([1, 0, 0], a), 1)); }
    if (shows) put(id, c.kind, body, paint(c.tint), undefined, lod, true, hidden);
    // a lamp shines one way: from the other side nothing of it is seen, not even through the windows
    const { head, tail } = LAMPS[c.kind], way: V3 = [body[8], body[9], body[10]], seen = v3.dot(way, v3.norm(v3.sub(eye, [c.x, c.y + 0.8, c.z]))), front = smooth(-0.12, 0.4, seen), rear = smooth(-0.12, 0.4, -seen);
    if (shock && shock.t < 1.5) { const on = smooth(0, 0.05, shock.t) * smooth(1.5, 1.2, shock.t) * rear; for (const s of [-1, 1]) G.orb(m4.point(body, [tail[0] * s, tail[1], tail[2]]), engine.night ? 0.4 : 0.13, [1, 0.06, 0.03], (engine.night ? 5 : 0.9) * on); }
    if (engine.night && d < 900) {
      const dir = v3.norm(m4.clip(body, [0, -0.045, 1]).slice(0, 3).map((x, a) => x - body[12 + a]) as V3), to = v3.norm(v3.sub(eye, [c.x, c.y + 0.7, c.z])), glare = Math.max(0, v3.dot(dir, to)) ** 6;
      for (const s of [-1, 1]) { const p = m4.point(body, [head[0] * s, head[1], head[2]]); G.orb(p, 0.20 + blinds(p, eye, 0.75) * glare, [1, 0.88, 0.68], (1.6 + 7 * glare) * front); if (d < 220) G.cone(p, dir, 15, 2.3, [1, 0.88, 0.68], 0.05); G.orb(m4.point(body, [tail[0] * s, tail[1], tail[2]]), 0.22, [1, 0.05, 0.03], 2.2 * rear); }
      if (d < 200) lights.add(m4.point(body, [0, head[1], head[2]]), [1, 0.88, 0.68], 62, 95, dir, 27);
    }
    if (shows && d < 260) for (const [w, front] of WHEELS) { const spin: Quat = quat.mul(quat.axis(Y, front ? c.steer : 0), quat.axis([1, 0, 0], c.wheel)); put(`${id}${w}`, `${c.kind}/${w}`, m4.mul(m4.make(), stand, m4.trs(m4.make(), hub(c.kind, w), spin, 1)), undefined, undefined, lod ? 1 : 0, true, hidden); }
  }

  /* ---- gulls ---- */
  const flocks = (land.info.gulls ?? []).slice(0, 12).map((g, i) => ({ x: g[0], y: g[1], z: g[2], r: g[3] || 25, n: 2 + (i % 3), seed: i * 2.4 }));
  function birds(time: number, eye: V3): void {
    if (lib.models.has('gull')) flocks.forEach((f, i) => {
      if (Math.hypot(f.x - eye[0], f.z - eye[2]) > 700 || !there(f.x, f.y + 4, f.z, f.r * 1.7 + 9)) return;
      for (let k = 0; k < f.n; k++) {
        const r = f.r * (0.55 + 0.35 * k), dir = (i + k) % 2 ? 1 : -1, w = 8.5 / r, a = f.seed + k * 2.1 + dir * time * w, y = f.y + 3 * Math.sin(time * 0.23 + k * 2 + f.seed) + k * 2.2;
        const q = quat.mul(quat.mul(quat.axis(Y, dir > 0 ? -a : Math.PI - a), quat.axis([1, 0, 0], -0.05 * Math.cos(time * 0.23 + k * 2 + f.seed))), quat.axis([0, 0, 1], dir * 0.42));
        put(`gull${i}.${k}`, 'gull', m4.trs(m4.make(), [f.x + Math.cos(a) * r, y, f.z + Math.sin(a) * r], q, 1), undefined, [1, f.seed * 3 + k * 1.7, 0, 0], 0, false);
      }
    });
  }

  const zapped = new Set<string>();
  /** A shot from a drone kicks it back. */
  function kicks(arena: ArenaView | null | undefined): void { const now = new Set<string>(); for (const s of arena?.shots ?? []) if (s.kind === 'zap') { now.add(s.id); if (!zapped.has(s.id)) riders?.play(s.from, 'zap'); } zapped.clear(); for (const id of now) zapped.add(id); }

  /* ---- riders shine: head lamps, jets, the glow below a hoverboard ---- */
  function shine(v: RiderView, eye: V3): void {
    const st = v.state as RiderNetState & Partial<RiderState>, d = Math.hypot(st.x - eye[0], st.y - eye[1], st.z - eye[2]), more = riders; if (d > 700) return;
    if (st.flags & RiderFlags.Lamp) {                          // it stays on while he falls: one that goes on and off lights half the picture like a strobe
      let l = more?.lamp(v.id) ?? null; if (!l) { const h = riders?.head(v.id); if (h) { const f: V3 = [Math.sin(st.yaw), 0, Math.cos(st.yaw)]; l = { p: v3.add(v3.mad(h, f, 0.14), [0, -0.10, 0]), d: v3.norm([f[0], st.vy / Math.max(3, Math.hypot(st.vx, st.vz)) - 0.10, f[2]]) }; } }
      if (l) {
        // whoever lies on his face covers his lamp. What is left of it shines from a hand's breadth above the road: from the asphalt itself it would only light single grains of it
        const b = v.body?.fall.body, floor = b ? b.floor(l.p[0], l.p[2]) : -1e9, free = smooth(0.02, 0.2, l.p[1] - floor), p: V3 = [l.p[0], Math.max(l.p[1], floor + 0.14), l.p[2]], glare = Math.max(0, v3.dot(l.d, v3.norm(v3.sub(eye, l.p)))) ** 8;
        if (free > 0.02) { if (d < 160 || v.hero) lights.add(p, [1, 0.94, 0.84], (v.hero ? 44 : 30) * free, 78, l.d, 29, !!v.hero); G.orb(l.p, 0.06 + blinds(l.p, eye, 0.5) * glare, [1, 0.94, 0.84], (1.5 + 8 * glare) * free); if (d < 90 && !v.hero) G.cone(l.p, l.d, 9, 1.7, [1, 0.94, 0.84], 0.035 * free); }
      }
    }
    if (st.flags & RiderFlags.Jet) for (const j of more?.jets(v.id) ?? []) {
      // seen from behind, along the flame, only the glow of the nozzle remains: all the light of the flame in one place would hide the rider
      const face = Math.max(0, v3.dot(j.d, v3.norm(v3.sub(eye, j.p)))) ** 2, day = engine.night ? 1 : 0.6, k = day * smooth(0.72, 0.3, face); G.flame(j.p, j.d, 1.1, 0.085, [0.45, 0.65, 1], 5 * k); G.flame(j.p, j.d, 1.8, 0.11, [1, 0.5, 0.16], 2.2 * k); G.orb(j.p, 0.26, [1, 0.62, 0.3], day * 1.1); G.orb(j.p, 0.1, [0.6, 0.75, 1], day * 2); lights.add(v3.mad(j.p, j.d, 0.95), [1, 0.58, 0.28], engine.night ? 0.26 : 0.07, 8); }
    const h = more?.hover(v.id); if (h) { const c = v.look.who === 7 ? [1, 0.46, 0.14] : [0.5, 0.3, 1]; for (const p of h) G.orb(p, 0.30, c, engine.night ? 0.42 : 0.22); if (d < 120 && h[0]) lights.add(h[0], c, engine.night ? 0.42 : 0.13, 6); }
  }

  /* ---- light things that were run over ---- */
  interface Loose { id: number; what: string; model: string; p: V3; v: V3; q: Quat; w: V3; age: number; tint: number[] }
  const loose: Loose[] = [], away = new Set<number>(), back = (i: number) => { if (away.delete(i)) scene.hide(i, false); };
  function tumble(dt: number, eye: V3): void {
    for (let i = loose.length - 1; i >= 0; i--) {
      const o = loose[i]; o.age += dt;
      if (o.what === 'post') { const a = 1.25 * Math.exp(-2.6 * o.age) * Math.cos(o.age * 13); if (o.age > 2.2) { loose.splice(i, 1); back(o.id); continue; } const axis = v3.norm([o.v[2], 0, -o.v[0]]); put(`loose${o.id}`, o.model, m4.trs(m4.make(), o.p, quat.mul(quat.axis(axis, a), o.q), 1), o.tint); continue; }
      if (o.age < 7) { o.v[1] -= 9.81 * dt; o.p = v3.mad(o.p, o.v, dt); const y = ground(o.p[0], o.p[2], 0) + 0.05; if (o.p[1] < y) { o.p[1] = y; if (o.v[1] < -0.6) { o.v[1] *= -0.42; o.w = v3.mul(o.w, 0.75); } else o.v[1] = 0; const k = Math.exp(-2.4 * dt * (o.v[1] === 0 ? 1 : 4)); o.v[0] *= k; o.v[2] *= k; if (Math.hypot(o.v[0], o.v[2]) < 0.4) o.w = v3.mul(o.w, 0.86); } const l = v3.len(o.w); if (l > 0.05) o.q = quat.norm(quat.mul(quat.axis(v3.mul(o.w, 1 / l), l * dt), o.q)); }
      if (Math.hypot(o.p[0] - eye[0], o.p[2] - eye[2]) < 260) put(`loose${o.id}`, o.model, m4.trs(m4.make(), o.p, o.q, 1), o.tint);
    }
  }

  /* ---- wind wheels turn: once they are in the picture the standing ones make room for moving ones ---- */
  interface Wheel { id: number; model: string; p: V3; q: Quat; k: number; speed: number; reach: number; at: number; r: number }
  let wheels: Wheel[] = [], placed: readonly string[] | null = null;
  function windy(time: number, eye: V3): void {
    if (!engine.enriched) return; if (scene.instances.names !== placed) {                          // once all of the land is there, and again when a file came late
      placed = scene.instances.names; const f = scene.instances.file; wheels = [];
      const turns = f.types.map(t => t.endsWith('_rotor') && lib.models.has(t));
      for (let i = 0; i < f.count; i++) { if (!turns[f.type[i]]) continue; const model = f.types[f.type[i]]; const big = model.startsWith('turbine'); wheels.push({ id: i, model, p: [f.pos[i * 3] / 100, f.pos[i * 3 + 1] / 100, f.pos[i * 3 + 2] / 100], q: quat.norm(f.quat.slice(i * 4, i * 4 + 4)), k: f.scale[i] / 1000, speed: big ? 1.15 : 2.6, reach: big ? 9000 : 1500, at: i * 1.7, r: (lib.models.get(model)!.radius + 1) * f.scale[i] / 1000 }); scene.hide(i, true); }
      for (const i of away) scene.hide(i, true);
    }
    for (const o of wheels) { const d = Math.hypot(o.p[0] - eye[0], o.p[1] - eye[1], o.p[2] - eye[2]); if (d < o.reach && (d < NEAR || there(o.p[0], o.p[1], o.p[2], o.r))) put(`wheel${o.id}`, o.model, m4.trs(m4.make(), o.p, quat.mul(o.q, quat.axis([0, 0, 1], o.at + time * o.speed)), o.k), undefined, undefined, d < o.reach * 0.06 ? 0 : 1, d < 260, !(sight?.thing(o.id) ?? true)); }
  }

  return {
    riders, heard: show.heard, fireworks: n => show.fireworks(n),
    aim(id, on) { riders?.aim(id, on); },
    happened(e) {
      const fx = engine.effects;
      if (e.type === 'fire') riders?.play(e.id, 'fire'); else if (e.type === 'shove') riders?.play(e.id, e.side < 0 ? 'shove_l' : 'shove_r');
      else if (e.type === 'skill') { const clip = GESTURE[e.skill]; if (clip) riders?.play(e.id, clip); const p: V3 = [e.x, e.y + 0.9, e.z], c = GLOWS[e.skill]; G.orb(p, 1.6, c, 1.6); show.blast('zap', p, 0.5); }
      if (e.type === 'rail' && e.x !== undefined) { const p: V3 = [e.x, e.y ?? 0, e.z ?? 0], hard = 0.5 + e.strength; if (e.what === 'steel') { fx.emit('spark', p, [0, 1.4, 0], Math.round(16 * hard), 3.4, 1.1); G.orb(p, 0.35, [1, 0.7, 0.35], 2.5 * hard); } else if (e.what === 'wood') fx.emit('straw', p, [0, 1.2, 0], 8, 2); else { fx.emit('spark', p, [0, 1, 0], 5, 2.4, 0.8); fx.emit('dust', p, [0, 0.5, 0], 3, 0.8, 0.6); } }
      else if (e.type === 'thud') thud(e); else if (e.type === 'thrown') shocks.set(e.carId, { t: 0, hard: smooth(3, 22, e.hard) });
      else if (e.type === 'blast') show.blast(e.kind, [e.x, e.y, e.z], e.size);
      else if (e.type === 'knock') {
        const p: V3 = [e.x, e.y, e.z], v: V3 = [e.vx, 1.5 + 0.16 * Math.hypot(e.vx, e.vz), e.vz];
        if (e.what === 'bush') { fx.emit('straw', v3.add(p, [0, 0.4, 0]), v3.mul(v, 0.45), 26, 2.2, 1.6); return; } if (e.what === 'bale') { fx.emit('straw', v3.add(p, [0, 0.4, 0]), v3.mul(v, 0.4), 40, 2.6, 1.8); return; }
        const f = scene.instances.file, i = e.id; if (away.has(i) || (i >= engine.placed[0].count && !engine.enriched)) return; const q = quat.norm(f.quat.slice(i * 4, i * 4 + 4)), at: V3 = [f.pos[i * 3] / 100, f.pos[i * 3 + 1] / 100, f.pos[i * 3 + 2] / 100];
        if (e.what === 'sign') { fx.emit('spark', p, [0, 1, 0], 6, 2); return; } away.add(i); scene.hide(i, true); loose.push({ id: i, what: e.what, model: f.types[f.type[i]], p: at, v, q, w: [e.vz * 0.7, 3, -e.vx * 0.7], age: 0, tint: linear(f.tint[i] ?? 0xffffff) });
      }
    },
    draw({ riders: list, cars, dt, time, eye, ahead, wide = 0, arena }) {
      lens.x = eye[0]; lens.y = eye[1]; lens.z = eye[2]; lens.ax = ahead[0]; lens.ay = ahead[1]; lens.az = ahead[2]; lens.wide = wide;
      sight?.look(eye);                                       // who is behind a hill is asked before the picture begins
      tick++; scene.begin(eye); G.begin(); lights.begin(eye, ahead, time); riders?.draw(list, dt, time, eye, ground, cars, wide ? there : undefined); for (const [id, o] of shocks) if ((o.t += dt) > 3) shocks.delete(id); for (const c of cars) drive(c, eye); birds(time, eye); windy(time, eye); kicks(arena); tumble(dt, eye); show.draw(put, lights, eye, time, dt, arena ?? null, there); for (const v of list) { shine(v, eye); const own = riders?.drone(v.id); if (own) show.hum(lights, v.id, own, v.state, eye); } lights.end();
      const fx = engine.effects, own = list.find(v => v.hero && v.body)?.body?.fall.mid; fx.spare = own ? { eye, at: [own[0], own[1], own[2]] } : null; if (engine.quality.lite) for (const v of list) if (v.body && Math.hypot(v.state.x - eye[0], v.state.z - eye[2]) < 45) press(v.body);
      if (dt > 0) for (const v of list) trail(v, dt, eye); fx.update(dt, (x, z) => land.height(x, z));
      if (tick % 600 === 0) for (const [k, p] of parts) if (p.tick < tick - 600) parts.delete(k);
    },
    cut() { parts.clear(); riders?.settle(); },
    clear() { riders?.rest(); for (const o of loose) back(o.id); loose.length = 0; shocks.clear(); show.clear(); parts.clear(); owed.clear(); engine.effects.clear(); engine.road.clearMarks(); },
  };
}
