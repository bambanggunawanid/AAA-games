/** Things around the road that sound all the time: hoverboards, jets, cheering people, drones, planes, balloons, the mothership, the night.
 *  Each is a loop from one sheet (art/audio/hums.py), bent by pitch, level and distance.  A voice that is not heard has no running source,
 *  so an empty road costs nothing, and only the nearest few of each kind are heard at all. */
import type { AudioFrame, Mover } from './types.ts';
import { calm, fader, type Desk } from './desk.ts';
import type { Takes } from './cues.ts';
import type { Tape } from './music.ts';
import { crowdLevel, gearMix, ramp, type GearMix } from './mapping.ts';
import { allocator, fade, hear, type Heard } from './space.ts';

/** Most voices of each kind.  A crowd takes two sources (voices, and hands with bells), everything else one. */
export const MOST = { hover: 3, jet: 2, crowds: 3, drones: 3, planes: 2, burners: 3 } as const;
/** Level at full closeness.  The loops are all equally loud; these make the mix. */
const LOUD = { hover: 0.95, own: 1.2, jet: 2.2, jetOther: 1.4, crowd: 2.8, claps: 1.6, drone: 0.75, plane: 1.4, burner: 1.7, ufo: 1.2, night: 0.95 };
const SILENT = 0.002, REST = 0.8;                                                       // below this level for so many seconds: the source stops

interface Strip { set(gain: number, rate: number, hz: number, pan?: number): void; tick(dt: number): void; stop(): void; readonly on: boolean }

/** Compression changes the two ends of a loop a little differently, which would tick at every turn.  The last hundredth of a second
 *  is blended into what stands before the first sample, so the end runs into the start.  `from` and `length` in samples. */
export function heal(x: Float32Array, from: number, length: number, blend: number): void {
  const k = Math.min(blend, from, length), end = from + length;
  for (let i = 0; i < k; i++) { const w = (i + 1) / k; x[end - k + i] += (x[from - k + i] - x[end - k + i]) * w; }
}

export function createThings(ctx: BaseAudioContext, desk: Desk, tape: Tape, takes: Takes, random: () => number) {
  const strips: Strip[] = [], rate = tape.buffer.sampleRate, spans: Record<string, [number, number]> = {};
  for (const [name, [[start, length]]] of Object.entries(takes)) {
    const from = Math.round((start + tape.late) * rate), n = Math.round(length * rate); spans[name] = [from / rate, n / rate];
    if (from + n <= tape.buffer.length) heal(tape.buffer.getChannelData(0), from, n, Math.round(0.012 * rate)); else delete spans[name];
  }
  const strip = (name: string, to: AudioNode, detune = 1): Strip => {
    const [one, length] = spans[name] ?? [0, 0];
    const air = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner(); air.type = 'lowpass'; air.Q.value = 0.5; gain.gain.value = 0;
    air.connect(gain).connect(pan);
    const g = fader(ctx, gain.gain, 0.05), a = fader(ctx, calm(air.frequency), 0.06), p = fader(ctx, pan.pan, 0.04);
    let src: AudioBufferSourceNode | null = null, bend: ((v: number) => void) | null = null, quiet = 0, level = 0;
    const halt = () => { if (!src) return; try { src.stop(); } catch { /* never ran */ } src.disconnect(); pan.disconnect(); src = null; bend = null; };
    const me: Strip = {
      get on() { return !!src; },
      set(to_, rate, hz, side = 0) {
        level = to_ > SILENT ? to_ : 0;
        if (level && !src && length) {
          src = ctx.createBufferSource(); src.buffer = tape.buffer; src.loop = true; src.loopStart = one; src.loopEnd = one + length;
          src.playbackRate.value = rate * detune; bend = fader(ctx, src.playbackRate, 0.05); src.connect(air); pan.connect(to); src.start(ctx.currentTime, one + random() * length * 0.98);
        }
        g(level); if (!src) return;
        a(hz); p(side * 0.85); bend?.(rate * detune);
      },
      tick(dt) { quiet = level ? 0 : quiet + dt; if (quiet > REST) halt(); },
      stop: halt,
    };
    strips.push(me); return me;
  };
  const many = (n: number, name: string, to: AudioNode, spread = 0.05) => Array.from({ length: n }, (_, i) => strip(name, to, 1 + spread * (n > 1 ? 2 * i / (n - 1) - 1 : 0)));

  const own = strip('hover', desk.contact), burn = strip('jet', desk.contact), ship = strip('ufo', desk.place), dark = strip('night', desk.place);
  const hovers = many(MOST.hover, 'hover', desk.movers, 0.1), jets = many(MOST.jet, 'jet', desk.movers, 0.06), voices = many(MOST.crowds, 'crowd', desk.movers), hands = many(MOST.crowds, 'claps', desk.movers, 0.04);
  const drones = many(MOST.drones, 'drone', desk.movers, 0.07), planes = many(MOST.planes, 'plane', desk.place, 0.03), flames = many(MOST.burners, 'burner', desk.place, 0.06);
  const seat = { hover: allocator(MOST.hover, 75), jet: allocator(MOST.jet, 95), crowds: allocator(MOST.crowds, 160), drones: allocator(MOST.drones, 90), planes: allocator(MOST.planes, 900), burners: allocator(MOST.burners, 340) };
  const h: Heard = { dist: 0, pan: 0, back: 0, ratio: 1, closing: 0 }, mix: GearMix = { hover: 0, hoverRate: 1, hoverAir: 900, jet: 0, jetRate: 1 }, still = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 };
  const floating: AudioFrame['riders'] = [], flying: AudioFrame['riders'] = [], thrill = new Float64Array(MOST.crowds), thrust = new Float64Array(MOST.jet), pace = new Float64Array(MOST.jet).fill(NaN);
  const spots: { id: number; x: number; y: number; z: number; n: number }[] = [], none: never[] = [];

  /** One placed thing: `reach` = where it is gone, `clear` = metres until the air has swallowed most of its top. */
  function put(s: Strip, l: AudioFrame['listener'], o: { x: number; y: number; z: number } & Partial<Omit<Mover, 'id'>>, loud: number, rate: number, near: number, reach: number, clear: number, top = 16000): void {
    still.x = o.x; still.y = o.y; still.z = o.z; still.vx = o.vx ?? 0; still.vy = o.vy ?? 0; still.vz = o.vz ?? 0; hear(l, still, h);
    s.set(loud * fade(h.dist, near, reach) * (1 - 0.15 * h.back), rate * h.ratio, (600 + top * Math.exp(-h.dist / clear)) * (1 - 0.3 * h.back), h.pan * Math.min(1, h.dist / near));
  }
  const off = (s: Strip) => s.set(0, 1, 1000);

  return {
    update(f: AudioFrame, tempo: number): void {
      const l = f.listener, dt = f.dt;
      gearMix(f, mix); own.set(LOUD.own * mix.hover, mix.hoverRate * tempo, mix.hoverAir); burn.set(LOUD.jet * mix.jet, mix.jetRate * tempo, 1200 + 9000 * mix.jet);

      floating.length = flying.length = 0;
      for (const r of f.riders) if (r.gear === 3) floating.push(r); else if (r.gear === 2) flying.push(r);
      let at = seat.hover(floating, l, dt);
      hovers.forEach((s, i) => { const r = floating[at[i]]; if (r) put(s, l, r, LOUD.hover * (0.55 + 0.45 * Math.min(1, r.speed / 25) + 0.3 * r.slide), (0.88 + 0.016 * r.speed) * tempo, 1.8, 75, 26, 9000); else off(s); });
      at = seat.jet(flying, l, dt);
      jets.forEach((s, i) => {                                                          // nobody tells when others burn, but no slope pushes that hard
        const r = flying[at[i]]; if (!r) { off(s); pace[i] = NaN; thrust[i] = 0; return; }
        const gain = pace[i] === pace[i] && dt > 0 ? (r.speed - pace[i]) / dt : 0; pace[i] = r.speed; thrust[i] += (ramp(gain, 0.9, 2.6) - thrust[i]) * (1 - Math.exp(-dt / 0.35));
        put(s, l, r, LOUD.jetOther * (0.12 + 0.88 * thrust[i]), (0.76 + 0.3 * thrust[i]) * tempo, 2.2, 95, 32);
      });

      const crowds = f.crowds ?? none; spots.length = Math.min(spots.length, crowds.length);
      for (let i = 0; i < crowds.length; i++) { const c = crowds[i], s = spots[i] ??= { id: 0, x: 0, y: 0, z: 0, n: 0 }; s.x = c.x; s.y = c.y; s.z = c.z; s.n = c.n; s.id = Math.round(c.x) * 65536 + Math.round(c.z); }      // people stand still: their place is their name
      at = seat.crowds(spots, l, dt);
      for (let i = 0; i < MOST.crowds; i++) {
        const c = spots[at[i]]; if (!c) { thrill[i] = 0; off(voices[i]); off(hands[i]); continue; }
        const d = Math.hypot(c.x - l.x, c.z - l.z), to = ramp(d, 70, 14) * Math.min(1, 0.35 + f.speed / 14); thrill[i] += (to - thrill[i]) * (1 - Math.exp(-dt / (to > thrill[i] ? 0.45 : 1.3)));      // they see the rider come, and it takes them a while to calm down
        const loud = crowdLevel(c.n, thrill[i]), wide = 5 + Math.min(9, 0.9 * Math.sqrt(c.n));
        put(voices[i], l, c, LOUD.crowd * loud, (0.97 + 0.06 * thrill[i]) * tempo, wide, 160, 55); put(hands[i], l, c, LOUD.claps * loud, tempo, wide * 0.8, 120, 40);
      }

      const machines = f.drones ?? none, wings = f.planes ?? none, balloons = f.burners ?? none;
      at = seat.drones(machines, l, dt); drones.forEach((s, i) => { const d = machines[at[i]]; if (d) put(s, l, d, LOUD.drone, (0.94 + 0.007 * Math.hypot(d.vx, d.vy, d.vz)) * tempo, 1.8, 90, 30, 9000); else off(s); });
      at = seat.planes(wings, l, dt); planes.forEach((s, i) => { const d = wings[at[i]]; if (d) put(s, l, d, LOUD.plane, tempo, 55, 900, 260); else off(s); });
      at = seat.burners(balloons, l, dt); flames.forEach((s, i) => { const d = balloons[at[i]]; if (d && d.on > 0.02) put(s, l, d, LOUD.burner * Math.min(1, d.on), (0.86 + 0.16 * Math.min(1, d.on)) * tempo, 16, 340, 130); else off(s); });
      if (f.ufo) put(ship, l, f.ufo, LOUD.ufo, tempo, 70, 1400, 420, 5000); else off(ship);
      const night = Math.min(1, Math.max(0, f.night ?? 0)); dark.set(LOUD.night * night * (1 - 0.55 * f.sea), tempo, 9000);
      for (const s of strips) s.tick(dt);
    },
    /** Sources running now. */
    get busy() { let n = 0; for (const s of strips) if (s.on) n++; return n; },
    stop() { for (const s of strips) s.stop(); },
  };
}
export type Things = ReturnType<typeof createThings>;
