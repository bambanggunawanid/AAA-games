/** The sound engine on a given audio context: live in the game, offline in the tests.  Same code, same sound. */
import type { AudioFrame, Cue } from './types.ts';
import { CAR_VOICES, MOVERS, PLACE, RIDE, RIDER_VOICES } from './dsp.ts';
import { createCues, type Cues, type Takes } from './cues.ts';
import { createDesk } from './desk.ts';
import { createLoops, type Synth } from './loops.ts';
import { createThings, type Things } from './things.ts';
import { createMusic, type Book, type Mood, type Tape } from './music.ts';
import { createWalls } from './walls.ts';
import { EFFECTS_IDLE, MUSIC_IDLE, MUSIC_RIDE, placeValues, rideMix, rideValues, scrape, timeRate, volumeGain, type MusicMix } from './mapping.ts';
import { allocator, approach, fade, hear, type Heard } from './space.ts';
import { kernelNode, loadWorklet } from './worklet.ts';

/** public/assets/audio/audio.json, written by art/audio/export.py */
interface Extra { file: string; takes: Takes; rate: number }
export interface Sheet { click: number; cues: { file: string; takes: Takes }; short: { file: string; takes: Takes; downbeat: number }; fight?: Extra; hums?: Extra; title: Book['title']; ride: Book['ride'] }

export interface Options {
  /** Folder of the sound files, ends with a slash. */
  base: string;
  /** The road's description, for the echo between rock walls. */
  track?: string;
  worklet?: boolean;
  /** Half as many samples a second, and never title and ride in memory at once. */
  small?: boolean;
  random?: () => number;
  get?: (url: string) => Promise<Response>;
}

const KINDS = { wagon: 0, pickup: 1, van: 2 } as const, CAR = 7, RIDER = 6;

export async function createSound(ctx: BaseAudioContext, o: Options) {
  const random = o.random ?? Math.random, get = o.get ?? (url => fetch(url, { cache: 'no-cache' }));      // asks whether a kept file is still the right one: sheet and tapes belong together
  const file = async (url: string) => { const r = await get(url); if (!r.ok) throw new Error(`${r.status} ${url}`); return r; };
  const json = <T>(url: string): Promise<T | null> => file(url).then(r => r.json() as Promise<T>).catch(() => null);
  const worklet = o.worklet !== false && await loadWorklet(ctx, o.base), desk = createDesk(ctx, worklet);

  /** Some decoders keep the silence that an encoder puts in front: the click at the start of every file tells how much. */
  const late = (b: AudioBuffer, click: number) => {
    const x = b.getChannelData(0), n = Math.min(x.length, Math.round(0.17 * b.sampleRate)); let at = 0, top = 0;
    for (let i = 0; i < n; i++) if (Math.abs(x[i]) > top) { top = Math.abs(x[i]); at = i; }
    return top > 0.03 ? at / b.sampleRate - click : 0;
  };

  /* files: Opus first, MP3 where a browser cannot read that */
  let kind = 0, gone = false;
  const decode = async (name: string, own?: number): Promise<Tape | null> => {
    const rate = o.small ? (own ?? ctx.sampleRate) / 2 : own, at = rate && rate !== ctx.sampleRate && typeof OfflineAudioContext !== 'undefined' ? new OfflineAudioContext(1, 1, rate) : ctx;      // guitars end at 6 kHz: half the rate is half the memory
    for (let i = kind; i < 2; i++) {
      try { const buffer = await at.decodeAudioData(await (await file(o.base + name + ['.ogg', '.mp3'][i])).arrayBuffer()); kind = i; return { buffer, late: late(buffer, sheet!.click) }; } catch { /* next format */ }
    }
    return null;
  };
  const sheet = await json<Sheet>(o.base + 'audio.json');

  let cues: Cues | null = null, things: Things | null = null, short: Promise<Tape | null> | null = null;
  const sheets: (Tape & { takes: Takes })[] = [];
  const openShort = () => short ??= !sheet ? Promise.resolve(null) : decode(sheet.short.file).then(t => { if (t) sheets.push({ ...t, takes: sheet.short.takes }); return t; });
  const openFight = async () => { const e = sheet?.fight, t = e && !sheets.some(s => s.takes === e.takes) ? await decode(e.file, e.rate) : null; if (t && e) sheets.push({ ...t, takes: e.takes }); };
  const openHums = async () => { const e = sheet?.hums, t = e && !things ? await decode(e.file, e.rate) : null; if (t && e && !gone) things = createThings(ctx, desk, t, e.takes, random); };
  const results = sheet?.short.takes.results?.[0], book: Book | null = sheet && { title: sheet.title, ride: sheet.ride, results: { start: results?.[0] ?? 0, length: results?.[1] ?? 0, downbeat: sheet.short.downbeat } };
  const music = book ? createMusic(ctx, desk.music, book, decode, openShort, !o.small) : null;

  /* what sounds all the time */
  let synth: Synth;
  if (worklet) {
    const ride = kernelNode(ctx, 'ride', 1), movers = kernelNode(ctx, 'movers', 2), place = kernelNode(ctx, 'place', 3);
    ride.node.connect(desk.contact, 0); ride.node.connect(desk.wind, 1); movers.node.connect(desk.movers); place.node.connect(desk.place);
    synth = { ride: ride.set, movers: movers.set, place: place.set, stop() { ride.stop(); movers.stop(); place.stop(); } };
  } else synth = await createLoops(ctx, desk);

  const [track] = await Promise.all([o.track ? json<{ cols: { x: number[]; z: number[]; flags: number[] } }>(o.track) : null,
    sheet && decode(sheet.cues.file).then(t => { if (t) sheets.unshift({ ...t, takes: sheet.cues.takes }); })]);
  cues = createCues(ctx, desk, sheets, random);

  const walls = createWalls(track), rideV = new Float32Array(RIDE.length), moveV = new Float32Array(MOVERS.length), placeV = new Float32Array(PLACE.length), mix: MusicMix = { drums: 1, guitar: 0, lead: 0, cutoff: 20000, level: 1 };
  const seatCars = allocator(CAR_VOICES, 220), seatRiders = allocator(RIDER_VOICES, 75), h: Heard = { dist: 0, pan: 0, back: 0, ratio: 1, closing: 0 }, gap = { time: 0, gap: 0, speed: 0 };
  const horn = new Float64Array(CAR_VOICES), passed = new Uint8Array(CAR_VOICES).fill(1), hand = scrape(), volume = { master: 0.8, effects: 1, music: 0.5 };
  const rolling: AudioFrame['riders'] = [];
  let slow = 1, gear = 0, riding = false, scraping = false, asked: { x: number; y: number; z: number } | null = null, muted = false, asleep = false, part = 1, lastFinish = -9;
  moveV[0] = 1; for (let i = 0; i < CAR_VOICES; i++) moveV[1 + i * CAR + 2] = 1; for (let i = 0; i < RIDER_VOICES; i++) moveV[1 + CAR_VOICES * CAR + i * RIDER + 2] = 1;

  const levels = () => { desk.master(volumeGain('master', volume.master) * part); desk.effectsVolume(volumeGain('effects', volume.effects)); desk.musicVolume(volumeGain('music', volume.music) * (riding ? MUSIC_RIDE : MUSIC_IDLE)); desk.gate(muted || asleep ? 0 : 1); };
  levels(); desk.effects(EFFECTS_IDLE);

  function traffic(f: AudioFrame, tempo: number): void {
    const l = f.listener, seats = seatCars(f.cars, l, f.dt);
    if (asked) {                                                                    // a horn belongs to the car that stands nearest to it
      let best = -1, d = 14 * 14;
      for (let v = 0; v < CAR_VOICES; v++) if (seats[v] >= 0) { const c = f.cars[seats[v]], e = (c.x - asked.x) ** 2 + (c.z - asked.z) ** 2; if (e < d) { d = e; best = v; } }
      if (best >= 0) horn[best] = 0.62; else cues!.play('horn', asked);
      asked = null;
    }
    for (let v = 0; v < CAR_VOICES; v++) {
      const i = 1 + v * CAR, k = seats[v];
      horn[v] = Math.max(0, horn[v] - f.dt * tempo);
      if (k < 0) { moveV[i] = 0; moveV[i + 6] = 0; passed[v] = 1; continue; }
      const c = f.cars[k]; hear(l, c, h);
      moveV[i] = 1.3 * fade(h.dist, 2.8, 220) * (1 - 0.15 * h.back); moveV[i + 1] = h.pan * Math.min(1, h.dist / 2); moveV[i + 2] = h.ratio; moveV[i + 3] = h.dist;
      moveV[i + 4] = Math.hypot(c.vx, c.vz); moveV[i + 5] = KINDS[c.kind] ?? 0; moveV[i + 6] = horn[v] > 0 && !(horn[v] > 0.36 && horn[v] < 0.43) ? 1 : 0;      // two pushes on the button
      // The wall of air that a car pushes along arrives with it.
      approach(l, c, gap);
      if (gap.time > 0.35) passed[v] = 0;
      if (!passed[v] && gap.time < 0.11 && gap.time > -0.2) { passed[v] = 1; if (gap.gap < 7 && gap.speed > 9) cues!.play('pass', { gain: Math.min(1.5, Math.pow(gap.speed / 35, 1.5) * Math.pow(2.2 / Math.max(gap.gap, 1.4), 1.2)) }); }
    }
    rolling.length = 0; for (const r of f.riders) if (r.gear !== 3) rolling.push(r);      // hoverboards hum, see things.ts
    const others = seatRiders(rolling, l, f.dt);
    for (let v = 0; v < RIDER_VOICES; v++) {
      const i = 1 + CAR_VOICES * CAR + v * RIDER, k = others[v];
      if (k < 0) { moveV[i] = 0; continue; }
      const c = rolling[k], shoes = c.gear === 1; hear(l, c, h);                    // small hard wheels: the same road, lighter and higher
      moveV[i] = (shoes ? 0.85 : 1) * fade(h.dist, 1.5, 75) * (1 - 0.15 * h.back); moveV[i + 1] = h.pan * Math.min(1, h.dist / 1.5); moveV[i + 2] = h.ratio * (shoes ? 1.25 : 1); moveV[i + 3] = h.dist; moveV[i + 4] = c.speed; moveV[i + 5] = c.slide * (shoes ? 0.6 : 1);
    }
  }

  return {
    worklet, desk,
    update(f: AudioFrame): void {
      const dt = Math.min(f.dt, 0.1), l = f.listener;
      slow += (Math.min(1, Math.max(0.05, f.slowmo)) - slow) * (1 - Math.exp(-dt / 0.07)); if (slow > 0.998) slow = 1;
      const tempo = timeRate(slow);
      desk.effects(f.inRide ? 1 : EFFECTS_IDLE); if (f.inRide !== riding) { riding = f.inRide; levels(); }
      synth.ride(rideValues(f, tempo, hand(f, scraping), rideV)); scraping = false;
      synth.place(placeValues(f, tempo, placeV));
      const w = walls(l.x, l.z, l.fx, l.fz, dt); desk.walls(w.left, w.right, w.distance);
      gear = f.gear ?? 0; cues!.update(f, tempo); things?.update(f, tempo);
      traffic(f, tempo); moveV[0] = tempo; synth.movers(moveV);
      music?.update(rideMix(riding ? f : null, mix), tempo);
    },
    cue(c: Cue, p: { gain?: number; x?: number; y?: number; z?: number } = {}): void {
      if (c === 'glove') scraping = true;
      if (c === 'horn' && p.x !== undefined && p.z !== undefined) { asked = { x: p.x, y: p.y ?? 0, z: p.z }; return; }
      const now = ctx.currentTime;
      if (c === 'win' && now - lastFinish > 0.5) cues!.play('finish', p);            // a win is the flourish plus the tune
      if (c === 'finish' || c === 'win') { lastFinish = now; music?.bow(); }
      if (c === 'defeat') music?.bow();
      cues!.play(c === 'push' && gear === 1 && p.x === undefined && cues!.has('stride') ? 'stride' : c, p);
    },
    music: (m: Mood) => music?.go(m),
    /** Loads everything that is not needed yet. */
    async rest(): Promise<void> { await Promise.all([openFight(), openHums()]); await openShort(); if (o.small) return; await music?.prepare('title'); await music?.prepare('ride'); },
    volumes(v: { master?: number; effects?: number; music?: number }): void { for (const k of ['master', 'effects', 'music'] as const) if (Number.isFinite(v[k])) volume[k] = Math.min(1, Math.max(0, v[k]!)); levels(); },
    mute(on: boolean): void { muted = on; levels(); },
    /** Somebody else is heard as well, for a few words: quieter until then. 0..1. */
    share(k: number): void { part = k; levels(); },
    /** The page is out of sight: everything fades. */
    sleep(on: boolean): void { asleep = on; levels(); },
    /** No frames arrive any more: the ride fades, the music stays.  The next update brings it back. */
    idle(): void { desk.effects(0); },
    dispose(): void { gone = true; music?.dispose(); cues?.stop(); things?.stop(); synth.stop(); desk.dispose(); },
  };
}
export type Sound = Awaited<ReturnType<typeof createSound>>;
