/** One-shots from sheets of takes, and the life of the place that does not repeat: gulls by the sea, birds inland, frogs and an owl at night. */
import type { AudioFrame, Cue } from './types.ts';
import { calm, fader, type Desk } from './desk.ts';
import type { Tape } from './music.ts';
import { SOUND_SPEED, fade, hear, type Heard } from './space.ts';

export type Shot = Cue | 'pass' | 'dove' | 'quail' | 'finch' | 'hawk' | 'stride' | 'frog' | 'owl';
/** name -> [start, length] in seconds of every take. */
export type Takes = Record<string, [number, number][]>;
export interface Place { gain?: number; x?: number; y?: number; z?: number }

/** near = distance of full level (m), far = where it is gone, vary = spread of pitch between two plays, rest = shortest time between two plays (s),
 *  most = how many at once, clear = metres until the air has swallowed the top, late = the bang arrives after the flash, as it does outside. */
interface Way { gain: number; near: number; far: number; vary: number; rest: number; most?: number; clear?: number; late?: boolean; ui?: boolean }
const way = (gain: number, vary = 0.03, rest = 0.05, near = 3, far = 90): Way => ({ gain, vary, rest, near, far });
const menu = (gain: number, vary = 0, rest = 0.03): Way => ({ gain, vary, rest, near: 3, far: 90, ui: true });
const big = (gain: number, near: number, far: number, most: number, clear = 110, rest = 0.07): Way => ({ gain, vary: 0.05, rest, near, far, most, clear, late: true });
const WAYS: Record<Shot, Way> = {
  count: menu(1), go: menu(1), finish: menu(0.8, 0, 1), win: menu(0.8, 0, 1), ui_move: menu(1, 0.02), ui_ok: menu(1, 0.01), ui_back: menu(1, 0.01), join: menu(1, 0, 0.2), leave: menu(1, 0, 0.2),
  push: way(1, 0.06), glove: way(0.8, 0.06, 0.12), crash: way(1.6, 0.03, 0.6), bump: way(1, 0.05, 0.08), rail: way(1, 0.05, 0.15), crack: way(1, 0.05), close_pass: way(1, 0.05, 0.15),
  overtake: way(1, 0.02, 0.25), overtaken: way(1, 0.02, 0.25), horn: way(1, 0, 0.5, 6, 260), cheer: way(1, 0.03, 0.8, 8, 160), pass: way(1, 0.08, 0.05, 3, 60),
  gull: way(1, 0.06, 0, 14, 260), dove: way(1, 0.02, 0, 9, 160), quail: way(1, 0.03, 0, 9, 160), finch: way(1, 0.05, 0, 9, 130), hawk: way(1, 0.03, 0, 22, 400), stride: way(1, 0.05, 0.12), frog: way(1, 0.05, 0, 6, 110), owl: way(1, 0.03, 0, 22, 320),
  // chapter two
  rocket: big(1, 5, 260, 3), explosion: big(1.15, 10, 520, 4, 130), board_blast: big(1, 7, 300, 3), plasma: { ...way(0.9, 0.06, 0.06, 4, 140), most: 4 }, plasma_hit: { ...way(1, 0.06, 0.06, 5, 200), most: 3 }, zap: { ...way(0.9, 0.05, 0.05, 3.5, 120), most: 3 },
  shove: { ...way(1, 0.05, 0.1, 2.5, 60), most: 3 }, hurt: { ...way(1, 0.08, 0.2, 3, 80), most: 3 }, blocked: way(1, 0.03, 0.08, 4, 120), pickup: way(1, 0.01, 0.12, 3, 50), lock: menu(1, 0, 0.12), denied: menu(1, 0.01, 0.2), ready: menu(1, 0, 0.5), unlock: menu(1, 0, 1), defeat: menu(1, 0, 1),
  skill_wind: way(1, 0.03, 0.15, 4, 120), skill_glue: way(1, 0.03, 0.15, 4, 100), skill_quake: big(1, 9, 300, 3), skill_dash: way(1, 0.04, 0.12, 4, 110), skill_bullet: way(1, 0.02, 0.15, 5, 180), skill_leap: way(1, 0.03, 0.12, 5, 160), skill_blink: way(1, 0.03, 0.12, 4, 130), skill_well: way(1, 0.02, 0.15, 6, 200),
  ufo_arrive: { ...way(1, 0, 2, 90, 1600), clear: 500 }, beam_warn: { ...way(1, 0, 0.2, 16, 260), most: 3 }, beam_fire: { ...way(1, 0.03, 0.15, 22, 520), most: 3, clear: 180 }, alien: { ...way(0.9, 0.06, 0.25, 4, 110), most: 3 },
  firework: big(1.1, 90, 1800, 4, 420), lamp: way(1, 0.03, 0.06, 2.5, 40), cone: { ...way(1, 0.06, 0.05, 3, 90), most: 4 }, bush: { ...way(1, 0.06, 0.12, 2.5, 60), most: 3 },
};
/** Most one-shots at once; `most` of one kind unless its own way says otherwise. */
export const VOICES = 24, MOST = 5;

interface Voice {
  src: AudioBufferSourceNode; gain: GainNode; pan: StereoPannerNode; air: BiquadFilterNode; level: number; rate: number; way: Way;
  x: number; y: number; z: number; ends: number; name: Shot; loud: number; aim(gain: number, pan: number, hz: number, rate: number): void;
}

export function createCues(ctx: BaseAudioContext, desk: Desk, sheets: (Tape & { takes: Takes })[], random: () => number) {
  const voices: Voice[] = [], count: Record<string, number> = {}, last: Record<string, number> = {}, before: Record<string, number> = {}, h: Heard = { dist: 0, pan: 0, back: 0, ratio: 1, closing: 0 };
  const still = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 };
  let ears: AudioFrame['listener'] | null = null, tempo = 1;

  const place = (v: Voice) => {
    if (!ears) return;
    still.x = v.x; still.y = v.y; still.z = v.z; hear(ears, still, h);
    v.loud = v.level * fade(h.dist, v.way.near, v.way.far) * (1 - 0.2 * h.back);
    v.aim(v.loud, h.pan * 0.85 * Math.min(1, h.dist / 3), 900 + 17000 * Math.exp(-h.dist / (v.way.clear ?? 60)) * (1 - 0.35 * h.back), h.ratio);
  };

  /** Ends the quietest voice (of one kind) for a new one of level `loud`; false when all that sound are louder.  Menu sounds always stay. */
  const makeRoom = (loud: number, name?: Shot): boolean => {
    let k = -1;
    for (let i = 0; i < voices.length; i++) if (voices[i].ends && !voices[i].way.ui && (!name || voices[i].name === name) && (k < 0 || voices[i].loud < voices[k].loud)) k = i;
    if (k < 0 || voices[k].loud >= loud) return false;
    const v = voices[k], now = ctx.currentTime; voices[k] = voices[voices.length - 1]; voices.pop();
    v.gain.gain.cancelScheduledValues(now); v.gain.gain.setTargetAtTime(0, now, 0.012); v.src.stop(now + 0.08); return true;
  };

  /** Plays a take now or at `when`; returns false when nothing can be heard. */
  function play(name: Shot, o: Place = {}, when = 0, rate = 1): boolean {
    const w = WAYS[name], sheet = sheets.find(s => s.takes[name]?.length), now = ctx.currentTime, spot = o.x !== undefined && o.z !== undefined;
    if (!w || !sheet) return false;
    // How loud it will be decides who gives way when a whole pack fights: far bangs make room for near ones, never the other way round.
    let near = 1, wait = 0;
    if (spot && ears) { const d = Math.hypot(o.x! - ears.x, (o.y ?? 0) - ears.y, o.z! - ears.z); near = fade(d, w.near, w.far); if (w.late) wait = Math.min(2.5, d / SOUND_SPEED); }
    const at = Math.max(when, now) + wait, loudness = w.gain * (o.gain ?? 1) * near;
    if (loudness < 0.004 || at - (last[name] ?? -9) < w.rest && loudness < 1.4 * before[name]) return false;
    let same = 0; for (const v of voices) if (v.ends && v.name === name) same++;
    if (same >= (w.most ?? MOST) && !makeRoom(loudness, name) || voices.length >= VOICES && !makeRoom(w.ui ? Infinity : loudness)) return false;
    const takes = sheet.takes[name], k = count[name] = (count[name] ?? Math.floor(random() * takes.length)) + 1, [start, length] = takes[k % takes.length];
    const src = ctx.createBufferSource(), gain = ctx.createGain(), pan = ctx.createStereoPanner(), air = ctx.createBiquadFilter();
    last[name] = at; before[name] = loudness;
    src.buffer = sheet.buffer; air.type = 'lowpass'; air.frequency.value = 18000; air.Q.value = 0.5;
    const pitch = rate * (1 + (random() * 2 - 1) * w.vary), level = w.gain * (o.gain ?? 1) * (w.vary ? 0.88 + 0.24 * random() : 1) / Math.sqrt(1 + 0.35 * same);
    const v: Voice = {
      src, gain, pan, air, level, rate: pitch, way: w, x: o.x ?? NaN, y: o.y ?? 0, z: o.z ?? 0, ends: Infinity, name, loud: level,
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
  let gullIn = 3 + 4 * random(), birdIn = 2 + 5 * random(), frogIn = 1 + 3 * random(), owlIn = 6 + 10 * random();
  const about = (l: AudioFrame['listener'], ahead: number, side: number, up: number): Place => {
    const f = Math.hypot(l.fx, l.fz) || 1, x = l.fx / f, z = l.fz / f;
    return { x: l.x + x * ahead - z * side, y: l.y + up, z: l.z + z * ahead + x * side };
  };
  const side = () => (random() < 0.5 ? -1 : 1);
  function life(f: AudioFrame): void {
    const l = f.listener;
    if ((f.night ?? 0) > 0.5) {                                                       // birds sleep; frogs sit in the wet ditches away from the salt, the owl wherever trees are
      const land = 1 - 0.7 * f.sea, v = Math.hypot(l.vx, l.vz);
      if ((frogIn -= f.dt * land) < 0) { frogIn = 1.2 + 5 * random(); play('frog', { ...about(l, v * 1.2 + 4 + 16 * random(), side() * (4 + 12 * random()), -1), gain: 0.5 + 0.5 * random() }); }
      if ((owlIn -= f.dt * (0.35 + f.trees)) < 0) { owlIn = 14 + 16 * random(); play('owl', { ...about(l, v * 2 + 10 + 25 * random(), side() * (14 + 22 * random()), 9), gain: 0.7 + 0.3 * random() }); }
      return;
    }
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
    play, has: (name: Shot) => sheets.some(s => !!s.takes[name]?.length),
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
