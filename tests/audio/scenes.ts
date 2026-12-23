/** Little rides for the ears: what the game would tell the sound engine, as functions of time.  Used by render.mjs and the browser page. */
import type { AudioFrame } from '../../src/audio/types.ts';
import type { Sound } from '../../src/audio/engine.ts';

export interface Scene {
  seconds: number;
  /** Rock walls for a stretch of the road: flags per metre along +z. */
  flags?: (z: number) => number;
  volumes?: { master?: number; effects?: number; music?: number };
  step(t: number, f: AudioFrame, s: Sound, once: (key: string, at: number, go: () => void) => void): void;
}

export const blank = (): AudioFrame => ({
  dt: 1 / 60, speed: 0, surface: 'asphalt', roughness: 0.32, slide: 0, slideAngle: 0, lean: 0, crouch: 0, grounded: true, crashed: false, draft: 0, sea: 0.3, trees: 0,
  cars: [], riders: [], listener: { x: 0, y: 1.4, z: 0, vx: 0, vy: 0, vz: 0, fx: 0, fy: 0, fz: 1 }, slowmo: 1, inRide: true,
});
const ease = (t: number, a: number, b: number) => { const k = Math.min(1, Math.max(0, (t - a) / (b - a))); return k * k * (3 - 2 * k); };
const bump = (t: number, a: number, b: number, edge = 0.25) => ease(t, a, a + edge) * (1 - ease(t, b - edge, b));
/** The rider rolls along +z; right is -x. */
const roll = (f: AudioFrame, v: number) => { f.speed = v; f.listener.vz = v; f.listener.z += v * f.dt * f.slowmo; };
type Kind = 'wagon' | 'pickup' | 'van';
const car = (f: AudioFrame, id: string, kind: Kind, x: number, z: number, v: number) => f.cars.push({ id, kind, x, y: 0.6, z, vx: 0, vy: 0, vz: v });

/** One minute and a bit of a normal ride: hairpins with slides, traffic, company, a tuck on the straight. */
const drive: Scene = {
  seconds: 64, flags: z => (z % 900 > 420 && z % 900 < 520 ? 24 : 0),
  step(t, f, s, once) {
    once('m', 0.05, () => s.music('ride'));
    const corner = [14, 27, 36, 52].find(a => t > a - 1.4 && t < a + 2.2), k = corner === undefined ? 0 : bump(t, corner, corner + 1.7, 0.3);
    let v = 24 * ease(t, 1, 9); for (const a of [14, 27, 36, 52]) v -= (a === 27 ? 9 : 13) * ease(t, a, a + 1.6) * (1 - ease(t, a + 2, a + 7));
    roll(f, v + 1.2 * Math.sin(t * 0.7)); f.slide = 0.85 * k; f.slideAngle = 1.0 * k; f.lean = 0.9 * k * (corner === 27 ? -1 : 1) + 0.12 * Math.sin(t * 1.3); f.crouch = Math.max(bump(t, 18, 25, 0.6), bump(t, 42, 51, 0.6));
    f.sea = 0.35 + 0.35 * Math.sin(t * 0.11); f.trees = bump(t, 30, 36, 1); f.draft = 0.8 * bump(t, 44, 48, 0.8);
    for (const a of [14, 27, 36, 52]) once('g' + a, a + 0.12, () => s.cue('glove'));
    for (const a of [0.8, 1.7, 2.6]) once('p' + a, a, () => s.cue('push'));
    for (const a of [11.2, 21.5, 47.7]) once('b' + a, a, () => s.cue(a > 40 ? 'crack' : 'bump', { gain: 0.8 }));
    once('o', 22.4, () => s.cue('close_pass')); once('o2', 45, () => s.cue('overtake'));
    f.cars.length = 0; const kinds: Kind[] = ['wagon', 'pickup', 'van'], z = f.listener.z;
    for (let i = 0; i < 7; i++) { const at = 6 + i * 8.6, d = (at - t) * (v + 14); if (d < 190 && d > -190) car(f, 'c' + i, kinds[i % 3], 3.1, z + d, -14); }
    f.riders.length = 0;
    for (let i = 0; i < 3; i++) f.riders.push({ id: 'r' + i, x: -1.5 + i * 1.6, y: 0.5, z: z + 5 + i * 4 - 0.18 * t * (i + 1) * 0.6, vx: 0, vy: 0, vz: v, slide: 0.8 * bump(t, (corner ?? 99) - 0.3 - i * 0.1, (corner ?? 99) + 1.4, 0.3), speed: v });
  },
};

export const scenes: Record<string, Scene> = {
  drive,
  accel: { seconds: 18, volumes: { music: 0 }, step(t, f, s, once) { for (const a of [0.4, 1.2, 2.0]) once('p' + a, a, () => s.cue('push')); roll(f, 27 * ease(t, 0.4, 13) ** 0.9); f.crouch = bump(t, 14, 17, 0.4); } },
  slide: { seconds: 11, volumes: { music: 0 }, step(t, f, s, once) {
    const a = bump(t, 2, 4.4, 0.25), b = bump(t, 6.5, 8.2, 0.2); roll(f, 21 - 9.5 * ease(t, 2, 4.4) + 5 * ease(t, 4.6, 6.4) - 7 * ease(t, 6.5, 8.2)); f.slide = 0.9 * a + 0.55 * b; f.slideAngle = 1.15 * a - 0.6 * b; f.lean = 0.7 * a - 0.5 * b;
    once('g', 2.15, () => s.cue('glove'));
  } },
  cars: { seconds: 22, volumes: { music: 0 }, step(t, f, s, once) {
    roll(f, 18); f.cars.length = 0; const z = f.listener.z;
    car(f, 'a', 'wagon', 2.8, z + (4 - t) * 34, -16); car(f, 'b', 'pickup', 2.8, z + (9 - t) * 34, -16); car(f, 'c', 'van', 2.8, z + (14 - t) * 34, -16); car(f, 'd', 'pickup', -2.6, z + (t - 18.5) * 11, 29);
    f.cars.forEach(c => { if (Math.abs(c.z - z) > 210) c.z = 1e5; }); once('h', 13.1, () => s.cue('horn', { x: 2.8, y: 1, z: z + (14 - t) * 34 }));
  } },
  crash: { seconds: 11, step(t, f, s, once) {
    once('m', 0.05, () => s.music('ride')); const down = t > 4 && t < 9; roll(f, t < 4 ? 22 : t < 6.2 ? 22 * (1 - ease(t, 4, 6)) : 14 * ease(t, 9, 11));
    f.crashed = down; f.grounded = !down; f.slowmo = t > 4 && t < 6.6 ? 0.28 : 1; once('c', 4, () => s.cue('crash'));
  } },
  coast: { seconds: 40, volumes: { music: 0 }, step(t, f) { f.inRide = true; roll(f, 0); f.sea = 1 - ease(t, 19, 21); f.trees = ease(t, 19, 21); } },
  surfaces: { seconds: 17, volumes: { music: 0 }, step(t, f, s, once) {
    roll(f, 16); f.surface = t < 4 ? 'asphalt' : t < 8 ? 'concrete' : t < 12 ? 'gravel' : 'grass'; f.roughness = f.surface === 'asphalt' ? 0.32 : f.surface === 'concrete' ? 0.22 : 0.9;
    once('b', 2, () => s.cue('bump')); once('r', 16.2, () => s.cue('rail'));
  } },
  walls: { seconds: 16, volumes: { music: 0 }, flags: z => (z > 100 && z < 220 ? 24 : 0), step(t, f) { roll(f, 20); f.sea = 0.7; f.slide = 0.7 * bump(t, 8, 9.2, 0.2); f.slideAngle = 0.9 * f.slide; f.cars.length = 0; car(f, 'a', 'wagon', 2.8, f.listener.z + (6.5 - t) * 34, -14); if (Math.abs(f.cars[0].z - f.listener.z) > 210) f.cars.length = 0; } },
  pack: { seconds: 14, volumes: { music: 0 }, step(t, f) {
    roll(f, 17); f.riders.length = 0; f.draft = 0.8 * bump(t, 9, 13, 0.6);
    for (let i = 0; i < 6; i++) f.riders.push({ id: 'r' + i, x: 2.2 * Math.sin(i * 2.1), y: 0.5, z: f.listener.z + 14 - (t - i) * 3.1, vx: 0, vy: 0, vz: 14, slide: 0.85 * bump(t, 2 + i, 3.2 + i, 0.2), speed: 14 });
  } },
  ride: { seconds: 34, volumes: { effects: 0 }, step(t, f, s, once) {
    once('m', 0.05, () => s.music('ride')); roll(f, 26 * ease(t, 6, 22)); f.crouch = bump(t, 24, 28, 0.4); f.slide = 0.85 * bump(t, 29, 31, 0.3);
  } },
  /** Title, ride, the finish line, results, title: every change that the music has to make. */
  band: { seconds: 62, step(t, f, s, once) {
    f.inRide = t > 14 && t < 31; once('t', 0.05, () => s.music('title')); once('r', 14, () => s.music('ride')); once('f', 27.6, () => { s.cue('win'); s.cue('cheer', { gain: 0.6 }); }); once('e', 31, () => s.music('results')); once('b', 58, () => s.music('title'));
    roll(f, 24 * ease(t, 14, 20) * (1 - ease(t, 27.6, 31)));
  } },
  hands: { seconds: 26, volumes: { music: 0 }, step(t, f, s, once) {
    f.inRide = false; f.sea = 0;
    (['ui_move', 'ui_move', 'ui_ok', 'ui_back', 'join', 'leave', 'count', 'count', 'count', 'go', 'push', 'glove', 'bump', 'crack', 'rail', 'close_pass', 'overtake', 'overtaken', 'crash', 'horn', 'gull', 'cheer', 'finish'] as const)
      .forEach((c, i) => once(c + i, 0.3 + i * 0.75 + (i > 18 ? 1.2 : 0) + (i > 20 ? 2 : 0), () => s.cue(c)));
  } },
};
