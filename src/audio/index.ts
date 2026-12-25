/** All sound and music of the game.  `base` is the folder of the sound files; the road's description is looked up next to it. */
import type { AudioFrame, Cue, GameAudio } from './types.ts';
import { createSound, type Sound } from './engine.ts';
import type { Mood } from './music.ts';
export type { AudioFrame, Cue, GameAudio, Mover, Surface } from './types.ts';

/** `stream()` gives what is heard as a media stream, for filming; null before `unlock`. */
export interface DuskAudio extends GameAudio { stream(): MediaStream | null }

/** `small`: with half the memory, for devices that have run out of it. */
export function createAudio(base = './assets/audio/', small = false): DuskAudio {
  const folder = base.endsWith('/') ? base : base + '/', volume: { master?: number; effects?: number; music?: number } = {};
  let ctx: AudioContext | null = null, sound: Sound | null = null, opening: Promise<void> | null = null, tap: MediaStreamAudioDestinationNode | null = null;
  let mood: Mood = 'off', muted = false, gone = false, last = 0, resting = false, hidden = false, share = 1, timer = 0;

  const Context = () => globalThis.AudioContext ?? (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  async function open(): Promise<void> {
    const make = Context(); if (!make) return;
    try { ctx = new make({ sampleRate: 48000, latencyHint: 0.025 }); } catch { try { ctx = new make(); } catch { return; } }
    void ctx.resume().catch(() => {});                                              // asked for while the click still counts
    try {
      const s = await createSound(ctx, { base: folder, track: folder + '../world/track.json', small });
      if (gone) { s.dispose(); return; }
      s.volumes(volume); s.mute(muted); s.share(share); sound = s; last = performance.now(); s.sleep(hidden); s.music(mood);
      void s.rest().catch(() => {});
    } catch (e) { console.warn('Sound stays off:', e); }
  }

  // The game stopped calling (paused, stuck, a dialog): the ride must not howl on.
  const watch = () => { if (sound && !resting && performance.now() - last > 500) { resting = true; sound.idle(); } };
  /** Out of sight, or without a share of the speaker, nothing runs. */
  const seen = () => {
    hidden = document.hidden || share <= 0; sound?.sleep(hidden);
    if (!hidden) void ctx?.resume().catch(() => {});
    else setTimeout(() => { if (hidden && ctx?.state === 'running') void ctx.suspend().catch(() => {}); }, 250);
  };
  if (typeof document !== 'undefined') { document.addEventListener('visibilitychange', seen); hidden = document.hidden; timer = setInterval(watch, 250) as unknown as number; }

  return {
    unlock() {
      if (gone) return Promise.resolve();
      if (ctx && ctx.state !== 'running' && ctx.state !== 'closed' && !hidden) void ctx.resume().catch(() => {});
      return opening ??= open();
    },
    update(f: AudioFrame) { last = performance.now(); resting = false; if (ctx?.state === 'running') sound?.update(f); },      // while the clock stands still, changes would only pile up
    cue(c: Cue, o) { if (!hidden) sound?.cue(c, o); },
    music(m) { mood = m; sound?.music(m); },
    volumes(v) { Object.assign(volume, v); sound?.volumes(v); },
    get muted() { return muted; },
    mute(on) { muted = on; sound?.mute(on); },
    allow(k) { share = k; if (k > 0) sound?.share(k); seen(); },
    stream() {
      if (!ctx || !sound || !ctx.createMediaStreamDestination) return null;
      if (!tap) { tap = ctx.createMediaStreamDestination(); sound.desk.out.connect(tap); }
      return tap.stream;
    },
    dispose() {
      gone = true; clearInterval(timer); if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', seen);
      sound?.dispose(); sound = null; void ctx?.close().catch(() => {});
    },
  };
}
