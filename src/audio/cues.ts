/** One-shots from one sheet of takes, and the life of the place that does not repeat: gulls by the sea, birds inland. */
import type { AudioFrame, Cue } from './types.ts';
import { calm, fader, type Desk } from './desk.ts';
import type { Tape } from './music.ts';
import { fade, hear, type Heard } from './space.ts';

export type Shot = Cue | 'pass' | 'dove' | 'quail' | 'finch' | 'hawk';
/** name -> [start, length] in seconds of every take. */
export type Takes = Record<string, [number, number][]>;
export interface Place { gain?: number; x?: number; y?: number; z?: number }

/** near = distance of full level (m), far = where it is gone, vary = spread of pitch between two plays, rest = shortest time between two plays (s). */
interface Way { gain: number; near: number; far: number; vary: number; rest: number; ui?: boolean }
const way = (gain: number, vary = 0.03, rest = 0.05, near = 3, far = 90): Way => ({ gain, vary, rest, near, far });
const menu = (gain: number, vary = 0, rest = 0.03): Way => ({ gain, vary, rest, near: 3, far: 90, ui: true });
const WAYS: Partial<Record<Shot, Way>> = {
  count: menu(1), go: menu(1), finish: menu(0.8, 0, 1), win: menu(0.8, 0, 1), ui_move: menu(1, 0.02), ui_ok: menu(1, 0.01), ui_back: menu(1, 0.01), join: menu(1, 0, 0.2), leave: menu(1, 0, 0.2),
  push: way(1, 0.06), glove: way(0.8, 0.06, 0.12), crash: way(1.6, 0.03, 0.6), bump: way(1, 0.05, 0.08), rail: way(1, 0.05, 0.15), crack: way(1, 0.05), close_pass: way(1, 0.05, 0.15),
  overtake: way(1, 0.02, 0.25), overtaken: way(1, 0.02, 0.25), horn: way(1, 0, 0.5, 6, 260), cheer: way(1, 0.03, 0.8, 8, 160), pass: way(1, 0.08, 0.05, 3, 60),
  gull: way(1, 0.06, 0, 14, 260), dove: way(1, 0.02, 0, 9, 160), quail: way(1, 0.03, 0, 9, 160), finch: way(1, 0.05, 0, 9, 130), hawk: way(1, 0.03, 0, 22, 400),
};

interface Voice {
  src: AudioBufferSourceNode; gain: GainNode; pan: StereoPannerNode; air: BiquadFilterNode; level: number; rate: number; way: Way;
  x: number; y: number; z: number; ends: number; aim(gain: number, pan: number, hz: number, rate: number): void;
}

export function createCues(ctx: BaseAudioContext, desk: Desk, sheets: (Tape & { takes: Takes })[], random: () => number) {
  const voices: Voice[] = [], count: Record<string, number> = {}, last: Record<string, number> = {}, h: Heard = { dist: 0, pan: 0, back: 0, ratio: 1, closing: 0 };
  const still = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 };
  let ears: AudioFrame['listener'] | null = null, tempo = 1;

  const place = (v: Voice) => {
    if (!ears) return;
    still.x = v.x; still.y = v.y; still.z = v.z; hear(ears, still, h);
    v.aim(v.level * fade(h.dist, v.way.near, v.way.far) * (1 - 0.2 * h.back), h.pan * 0.85 * Math.min(1, h.dist / 3), 900 + 17000 * Math.exp(-h.dist / 60) * (1 - 0.35 * h.back), h.ratio);
  };

  /** Plays a take now or at `when`; returns false when nothing can be heard. */
  function play(name: Shot, o: Place = {}, when = 0, rate = 1): boolean {
    const w = WAYS[name], sheet = sheets.find(s => s.takes[name]?.length), now = ctx.currentTime, at = Math.max(when, now);
    if (!w || !sheet || at - (last[name] ?? -9) < w.rest || voices.length > 23) return false;
    const takes = sheet.takes[name], k = count[name] = (count[name] ?? Math.floor(random() * takes.length)) + 1, [start, length] = takes[k % takes.length];
    const spot = o.x !== undefined && o.z !== undefined, src = ctx.createBufferSource(), gain = ctx.createGain(), pan = ctx.createStereoPanner(), air = ctx.createBiquadFilter();
    last[name] = at;
    src.buffer = sheet.buffer; air.type = 'lowpass'; air.frequency.value = 18000; air.Q.value = 0.5;
    const pitch = rate * (1 + (random() * 2 - 1) * w.vary), level = w.gain * (o.gain ?? 1) * (w.vary ? 0.88 + 0.24 * random() : 1);
    const v: Voice = {
      src, gain, pan, air, level, rate: pitch, way: w, x: o.x ?? NaN, y: o.y ?? 0, z: o.z ?? 0, ends: Infinity,
      aim: (() => { let first = true; const g = fader(ctx, gain.gain, 0.03), p = fader(ctx, pan.pan, 0.03), f = fader(ctx, calm(air.frequency), 0.05), s = fader(ctx, src.playbackRate, 0.03);
        return (a, b, c, d) => { if (first) { first = false; gain.gain.value = a; pan.pan.value = b; air.frequency.value = c; } g(a); p(b); f(c); s(pitch * d * (w.ui ? 1 : tempo)); }; })(),
    };
    src.playbackRate.value = pitch * (w.ui ? 1 : tempo);
    src.connect(gain).connect(air).connect(pan).connect(w.ui ? desk.ui : desk.cues);
    if (spot) place(v); else { v.x = NaN; v.aim(level, 0, 18000, 1); }
    src.start(at, Math.max(0, start + sheet.late), length);
    src.onended = () => { v.ends = 0; src.disconnect(); pan.disconnect(); };
    voices.push(v);
    return true;
  }

  /* the living things around the road */
  let gullIn = 3 + 4 * random(), birdIn = 2 + 5 * random();
  const about = (l: AudioFrame['listener'], ahead: number, side: number, up: number): Place => {
    const f = Math.hypot(l.fx, l.fz) || 1, x = l.fx / f, z = l.fz / f;
    return { x: l.x + x * ahead - z * side, y: l.y + up, z: l.z + z * ahead + x * side };
  };
  const side = () => (random() < 0.5 ? -1 : 1);
  function life(f: AudioFrame): void {
    const l = f.listener;
    if (f.sea > 0.35) {
      gullIn -= f.dt * (0.4 + f.sea);
      if (gullIn < 0) { gullIn = 4 + 9 * random(); play('gull', { x: l.x - 10 - 45 * random(), y: l.y + 8 + 18 * random(), z: l.z + (random() * 2 - 1) * 45 + l.vz * 1.5, gain: 0.55 + 0.4 * random() }); }
    }
    const inland = Math.max(f.trees, 0.8 * (1 - f.sea / 0.5));
    if (inland > 0.2) {
      birdIn -= f.dt * (0.4 + inland);
      if (birdIn < 0) {
        birdIn = 5 + 9 * random();
        const t = random(), v = Math.hypot(l.vx, l.vz), kind = f.trees > 0.4 ? (t < 0.35 ? 'dove' : t < 0.8 ? 'finch' : 'quail') : (t < 0.4 ? 'quail' : t < 0.65 ? 'hawk' : 'finch');
        play(kind, { ...about(l, v * 1.4 + 6 + 14 * random(), side() * (7 + 14 * random()), kind === 'hawk' ? 45 : 3 + 5 * random()), gain: 0.6 + 0.4 * random() });
      }
    }
  }

  return {
    play,
    /** Once per frame: moves the placed sounds, slows them with the picture, lets birds call. */
    update(f: AudioFrame, rate: number): void {
      ears = f.listener; tempo = rate;
      for (let i = voices.length - 1; i >= 0; i--) {
        const v = voices[i];
        if (!v.ends) { voices[i] = voices[voices.length - 1]; voices.pop(); continue; }
        if (v.x === v.x) place(v); else v.aim(v.level, 0, 18000, 1);
      }
      life(f);
    },
    get busy() { return voices.length; },
    stop() { for (const v of voices) { try { v.src.stop(); } catch { /* not started */ } } },
  };
}
export type Cues = ReturnType<typeof createCues>;
