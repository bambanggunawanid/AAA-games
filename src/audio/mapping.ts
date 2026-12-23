/** From what the game knows to what the synthesis needs.  Pure functions, levels tuned against offline renders. */
import type { AudioFrame } from './types.ts';

const clamp = (x: number, a: number, b: number) => x < a ? a : x > b ? b : x;
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const ramp = (x: number, a: number, b: number) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const FULL_SPEED = 27;                  // m/s, where the wind is as loud as it was tuned to be
const BREEZE = 2.5;                            // m/s off the sea (blows towards +x), so the wind leans to one ear as the road turns

/** Loudness of the wind: grows with speed^2.2, a tuck halves it, the wake of another rider nearly removes it. */
export const windLevel = (speed: number, crouch: number, draft: number) =>
  Math.pow(clamp(speed, 0, 40) / FULL_SPEED, 2.2) * (1 - 0.5 * clamp(crouch, 0, 1)) * (1 - 0.85 * clamp(draft, 0, 1));

/** Centre of the wind's rush in Hz: rises with speed, sinks in a tuck and in a wake. */
export const windHz = (speed: number, crouch: number, draft: number) =>
  (230 + 36 * clamp(speed, 0, 40)) * (1 - 0.3 * clamp(crouch, 0, 1)) * (1 - 0.28 * clamp(draft, 0, 1));

/** Which ear the wind hits: the sideways share of the air that comes at the listener, -1..1. */
export function windSide(l: AudioFrame['listener']): number {
  const ax = l.vx - BREEZE, az = l.vz, v = Math.hypot(ax, az), h = Math.hypot(l.fx, l.fz) || 1;
  return v < 0.5 ? 0 : clamp((ax * -l.fz + az * l.fx) / (h * v) * 1.5, -1, 1);
}

/** Playback speed of the whole sound world in slow motion.  Gentler than the picture, or it would sink out of hearing. */
export const timeRate = (slowmo: number) => clamp(Math.pow(clamp(slowmo, 0.05, 1), 0.62), 0.3, 1);

/** Values for the ride kernel, in the order of RIDE (dsp.ts). */
export function rideValues(f: AudioFrame, tempo: number, glove: number, out: Float32Array): Float32Array {
  const v = clamp(f.speed, 0, 45), c = clamp(f.crouch, 0, 1), d = clamp(f.draft, 0, 1), s = f.surface, floats = f.gear === 3;          // a hoverboard touches nothing
  out[0] = tempo; out[1] = v;
  out[2] = +(s === 'asphalt'); out[3] = +(s === 'gravel'); out[4] = +(s === 'grass'); out[5] = +(s === 'concrete');
  out[6] = clamp(f.roughness, 0, 1); out[7] = f.grounded && !f.crashed && !floats ? 1 : 0;
  out[8] = f.crashed || !f.grounded || floats ? 0 : clamp(f.slide, 0, 1); out[9] = f.slideAngle; out[10] = clamp(f.lean, -1, 1); out[11] = glove;
  out[12] = windLevel(v, c, d); out[13] = windHz(v, c, d);
  out[14] = clamp(v / FULL_SPEED * (1 - 0.45 * c) + d * 0.5 * ramp(v, 8, 20), 0, 1.3);
  out[15] = windSide(f.listener);
  out[16] = f.crashed ? 0 : 0.12 * (v / FULL_SPEED) ** 2 * (1 - 0.6 * c) * (1 - 0.7 * d) * ramp(v, 5, 12);
  out[17] = f.gear === 1 ? 1 : 0;
  return out;
}

/** Values for the place kernel, in the order of PLACE. */
export function placeValues(f: AudioFrame, tempo: number, out: Float32Array): Float32Array {
  const sea = clamp(f.sea, 0, 1), trees = clamp(f.trees, 0, 1);
  out[0] = tempo; out[1] = f.speed; out[2] = sea; out[3] = trees; out[4] = (1 - 0.7 * trees) * (1 - 0.6 * sea); out[5] = clamp(f.night ?? 0, 0, 1);
  return out;
}

export interface GearMix { hover: number; hoverRate: number; hoverAir: number; jet: number; jetRate: number }

/** The player's own hoverboard and jets.  The hum rises with speed and leans into a drift; jets breathe quietly until they burn. */
export function gearMix(f: AudioFrame, out: GearMix): GearMix {
  const v = clamp(f.speed / FULL_SPEED, 0, 1.3), slide = clamp(f.slide, 0, 1), jet = clamp(f.jet ?? 0, 0, 1);
  out.hover = f.gear === 3 && !f.crashed ? (0.5 + 0.5 * v + 0.35 * slide) * (f.grounded ? 1 : 0.7) : 0;
  out.hoverRate = 0.82 + 0.42 * v - 0.10 * slide + 0.05 * Math.abs(clamp(f.lean, -1, 1)); out.hoverAir = 900 + 3200 * v + 2500 * slide;
  out.jet = f.gear === 2 && !f.crashed ? 0.06 + 0.94 * Math.pow(jet, 0.8) : 0; out.jetRate = 0.72 + 0.36 * jet;
  return out;
}

/** How loud a group of n people is, 1 = the bank at the finish, and how much louder it gets when a rider comes by. */
export const crowdLevel = (n: number, thrill: number) => Math.min(1.25, Math.pow(Math.max(n, 0) / 40, 0.55)) * (0.42 + 0.58 * clamp(thrill, 0, 1));

export interface MusicMix { drums: number; guitar: number; lead: number; cutoff: number; level: number }

/** How the ride pulls the music in.  Drums and bass always play, the guitar comes with speed, lead and pads with a tuck or real speed;
 *  a slide pushes everything back, a crash leaves only a dull tail. */
export function rideMix(f: AudioFrame | null, out: MusicMix): MusicMix {
  if (!f) { out.drums = 0.9; out.guitar = 0.55; out.lead = 0; out.cutoff = 20000; out.level = 0.8; return out; }
  const v = f.speed, slide = clamp(f.slide, 0, 1);
  out.drums = mix(0.82, 1, ramp(v, 4, 16));
  out.guitar = mix(0.12, 1, ramp(v, 5, 14));
  out.lead = clamp(ramp(v, 13, 21) * 0.75 + ramp(v, 7, 14) * clamp(f.crouch, 0, 1) * 0.6, 0, 1);
  out.level = 1 - 0.42 * ramp(slide, 0.08, 0.7);
  out.cutoff = mix(20000, 900, Math.pow(ramp(slide, 0.05, 0.8), 0.6));
  if (f.crashed) { out.cutoff = 240; out.level = 0.5; out.guitar *= 0.6; out.lead *= 0.6; }
  return out;
}

/** The gloved hand: down from the cue 'glove' until the rider has stopped sliding and stands up again. */
export function scrape(): (f: AudioFrame, touch: boolean) => number {
  let on = false, up = 0;
  return (f, touch) => {
    if (touch) { on = true; up = 0; }
    up = f.slide > 0.08 || Math.abs(f.lean) > 0.55 ? 0 : up + f.dt;
    if (up > 0.18 || f.crashed || !f.grounded || f.speed < 2) on = false;
    return on ? 1 : 0;
  };
}

/** What a volume slider (0..1) means.  The mix is balanced for master 0.8, effects 1 and music 0.5; the limiter comes after these. */
export function volumeGain(kind: 'master' | 'effects' | 'music', v: number): number {
  const x = clamp(v, 0, 1);
  return kind === 'music' ? Math.pow(2 * x, 1.2) : Math.pow(x, 1.5) * (kind === 'master' ? 1.4 : 1);
}

/** Share of the effects and the music while riding and in the menus. */
export const EFFECTS_IDLE = 0.7, MUSIC_RIDE = 0.54, MUSIC_IDLE = 0.85;
