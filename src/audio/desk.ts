/** The mixing desk: every sound enters by one of these gains, picks up the echo of the place and leaves through one limiter. */
import { SOUND_SPEED } from './space.ts';
import { limiterNode } from './worklet.ts';

const CEILING = 0.79;                          // -2 dBFS: what lies between two samples stays under -1
const BED = 0.46;                              // the continuous sounds against one-shots and music: a fast ride comes to about -16 LUFS
const AIR = 0.8;                               // surf, grass and crickets, which have to be there when the board stands still

/** Returns a function that moves a parameter without a step and skips calls that would change nothing. */
export function fader(ctx: BaseAudioContext, p: AudioParam, tau: number, start = p.value): (to: number) => void {
  let last = start;
  return to => { if (Math.abs(to - last) > 1e-3 * (Math.abs(last) + 1e-3)) { last = to; p.setTargetAtTime(to, ctx.currentTime, tau); } };
}

/** For the frequency of a filter: worked out once per block.  Left alone, browsers calculate the whole filter anew for every sample. */
export function calm(p: AudioParam): AudioParam { try { p.automationRate = 'k-rate'; } catch { /* then it stays as it is */ } return p; }

/** Echo of a cutting in rock: a few hard reflections, then a short dull tail.  Made here, so it costs no download. */
function cutting(ctx: BaseAudioContext, seconds: number): AudioBuffer {
  const sr = ctx.sampleRate, n = Math.round(seconds * sr), b = ctx.createBuffer(2, n, sr);
  let s = 12345;
  const noise = () => (s = (Math.imul(s, 1664525) + 1013904223) | 0) * 4.656612873077393e-10;
  for (let c = 0; c < 2; c++) {
    const x = b.getChannelData(c);
    let low = 0, sum = 0;
    for (let i = 0; i < n; i++) {
      const t = i / sr, open = 0.05 + 0.5 * Math.exp(-t * 9);               // the longer it travels the duller it gets
      low += (noise() * Math.exp(-t * 6.9 / seconds) * Math.min(1, t / 0.012) - low) * open; x[i] = low;
    }
    for (let k = 0; k < 14; k++) x[Math.round((0.009 + 0.11 * Math.abs(noise())) * sr)] += noise() * 0.5 * Math.exp(-k * 0.12);
    for (let i = 0; i < n; i++) sum += x[i] * x[i];
    const g = 1 / Math.sqrt(sum);
    for (let i = 0; i < n; i++) x[i] *= g;
  }
  return b;
}

export interface Desk {
  /** Entrances.  `ui` keeps its level in menus, all others are effects of the ride. */
  contact: GainNode; wind: GainNode; movers: GainNode; place: GainNode; cues: GainNode; ui: GainNode; music: GainNode;
  /** 0..1 how much rock stands close on the left and on the right, and how far away it is (m). */
  walls(left: number, right: number, distance: number): void;
  effects(to: number): void; effectsVolume(to: number): void; musicVolume(to: number): void; master(to: number): void; gate(to: number): void;
  out: AudioNode;
  dispose(): void;
}

export function createDesk(ctx: BaseAudioContext, worklet: boolean): Desk {
  const gain = (v = 1) => { const g = ctx.createGain(); g.gain.value = v; return g; };
  const filter = (type: BiquadFilterType, hz: number, q = 0.7) => { const f = ctx.createBiquadFilter(); f.type = type; f.frequency.value = hz; f.Q.value = q; return f; };
  const contact = gain(BED), wind = gain(BED), movers = gain(BED), place = gain(AIR), cues = gain(), ui = gain(), music = gain(), ride = gain(), effects = gain(), master = gain(), gate = gain(0);
  for (const g of [contact, wind, movers, place, cues]) g.connect(ride);
  ride.connect(effects); ui.connect(effects); effects.connect(master); music.connect(master);

  // Rock on both sides: each wall throws the sound back to its own ear, and once more by way of the other wall.  No feedback loop, so it sleeps in the open.
  const feed = gain(), merge = ctx.createChannelMerger(2), thin = filter('highpass', 190);
  contact.connect(feed); movers.connect(feed); cues.connect(feed); feed.connect(thin);
  const wall = [0, 1].map(i => {
    const send = gain(0), near = ctx.createDelay(0.12), soft = filter('lowpass', 3400), cross = gain(0.36), back = ctx.createDelay(0.12);
    thin.connect(send).connect(near).connect(soft).connect(merge, 0, i); soft.connect(cross).connect(back).connect(merge, 0, 1 - i);
    return { send, near, back };
  });
  merge.connect(ride);
  const hall = ctx.createConvolver(), hallSend = gain(0); hall.normalize = false; hall.buffer = cutting(ctx, 0.6);
  thin.connect(hallSend).connect(hall).connect(ride);

  // Out: rumble that no speaker plays is cut, then the limiter.
  const low = filter('highpass', 27); master.connect(low);
  let out: AudioNode;
  if (worklet) { const l = limiterNode(ctx, CEILING); low.connect(l); out = l; } else {
    const press = ctx.createDynamicsCompressor(), clip = ctx.createWaveShaper(), n = 2049, curve = new Float32Array(n);
    press.threshold.value = -7; press.knee.value = 5; press.ratio.value = 14; press.attack.value = 0.002; press.release.value = 0.14;
    for (let i = 0; i < n; i++) { const x = (i / (n - 1) * 2 - 1); curve[i] = CEILING * Math.tanh(x / CEILING); }
    clip.curve = curve; low.connect(press).connect(gain(0.7)).connect(clip); out = clip;                 // browsers add 3 dB of make-up gain here
  }
  out.connect(gate).connect(ctx.destination);

  const sendL = fader(ctx, wall[0].send.gain, 0.12), sendR = fader(ctx, wall[1].send.gain, 0.12), hallTo = fader(ctx, hallSend.gain, 0.15);
  const placeTo = fader(ctx, place.gain, 0.3), contactTo = fader(ctx, contact.gain, 0.2);
  const span = (t: number) => Math.min(0.1, Math.max(0.012, t));
  let far = 0;
  return {
    contact, wind, movers, place, cues, ui, music,
    walls(l, r, distance) {
      const both = Math.sqrt(l * r), t = 2 * distance / SOUND_SPEED;
      sendL(0.6 * l); sendR(0.6 * r); hallTo(0.18 * (l + r) / 2 + 0.32 * both);
      if (l + r < 0.02 && Math.abs(t - far) > 0.002) { far = t; wall.forEach((w, i) => { w.near.delayTime.value = span(t * (i ? 1.1 : 0.92)); w.back.delayTime.value = span(t * (i ? 0.92 : 1.1)); }); }      // moved only while nobody hears it
      placeTo(AIR * (1 - 0.35 * (l + r) / 2 - 0.35 * both)); contactTo(BED * (1 + 0.12 * (l + r) / 2 + 0.16 * both));          // the rock keeps the sea out and the road in
    },
    effects: fader(ctx, ride.gain, 0.18), effectsVolume: fader(ctx, effects.gain, 0.03), musicVolume: fader(ctx, music.gain, 0.03),
    master: fader(ctx, master.gain, 0.03), gate: fader(ctx, gate.gain, 0.025, 0),
    out: gate, dispose() { gate.disconnect(); hall.disconnect(); },
  };
}
