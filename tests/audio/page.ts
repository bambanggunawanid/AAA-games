/** Runs in the browser for render.mjs: plays a scene through the real engine on an offline context and hands the samples back. */
import { createSound } from '../../src/audio/engine.ts';
import { createAudio } from '../../src/audio/index.ts';
import { blank, scenes, type Scene } from './scenes.ts';

const FRAME = 1 / 60, SR = 48000;
const mulberry = (a: number) => () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

function pack(b: AudioBuffer): string {
  const n = b.length, l = b.getChannelData(0), r = b.getChannelData(1), x = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { x[2 * i] = l[i]; x[2 * i + 1] = r[i]; }
  const u = new Uint8Array(x.buffer), parts: string[] = [];
  for (let i = 0; i < u.length; i += 32766) parts.push(btoa(String.fromCharCode(...u.subarray(i, i + 32766))));
  return parts.join('');
}

export async function render(name: string, o: { worklet?: boolean; base?: string; volumes?: Scene['volumes'] } = {}): Promise<{ wav: string; ms: number; seconds: number; worklet: boolean }> {
  const scene = scenes[name], ctx = new OfflineAudioContext(2, Math.ceil(scene.seconds * SR), SR), random = mulberry(7);
  const flags = scene.flags, track = flags ? { cols: { x: Array(4000).fill(0), z: Array.from({ length: 4000 }, (_, i) => i - 20), flags: Array.from({ length: 4000 }, (_, i) => flags(i - 20)) } } : null;
  const s = await createSound(ctx, { base: o.base ?? '/assets/audio/', track: '/track', worklet: o.worklet, random, get: url => url === '/track' ? Promise.resolve(new Response(JSON.stringify(track))) : fetch(url) });
  s.volumes({ ...scene.volumes, ...o.volumes });
  await s.rest();
  const f = blank(), done = new Set<string>();
  let k = 0;
  const step = () => {
    const t = k * FRAME, once = (key: string, at: number, go: () => void) => { if (t >= at && !done.has(key)) { done.add(key); go(); } };
    scene.step(t, f, s, once); s.update(f); k++;
    if (k * FRAME < scene.seconds - 0.02) void ctx.suspend(k * FRAME).then(async () => { step(); await Promise.resolve(); await ctx.resume(); });
  };
  step();
  const t0 = performance.now(), b = await ctx.startRendering();
  return { wav: pack(b), ms: performance.now() - t0, seconds: scene.seconds, worklet: s.worklet };
}

/** The public face with a live context: unlock twice, play, mute, film, leave.  Returns what went wrong. */
export async function live(base?: string): Promise<string[]> {
  const wrong: string[] = [], a = createAudio(base ?? '/assets/audio/'), f = blank(), ok = (x: unknown, what: string) => { if (!x) wrong.push(what); };
  a.update(f); a.cue('ui_ok'); a.music('title'); a.volumes({ music: 0.4 });
  const [x, y] = [a.unlock(), a.unlock()]; ok(x === y, 'unlock is not idempotent'); await x;
  a.cue('count'); a.music('ride'); f.speed = 20;
  for (let i = 0; i < 30; i++) { a.update(f); await new Promise(r => setTimeout(r, 16)); }
  ok(!a.muted, 'muted at start'); a.mute(true); ok(a.muted, 'mute has no effect'); a.mute(false);
  const st = a.stream(); ok(st && st.getAudioTracks().length === 1, 'no stream');
  a.dispose(); a.update(f); a.cue('go'); a.music('off'); await a.unlock();
  return wrong;
}

/** Share of one core that the sound needs while it plays live: time in `update` per frame and garbage are measured on the page. */
export async function cost(seconds = 4): Promise<{ update: number }> {
  const ctx = new OfflineAudioContext(2, SR, SR), s = await createSound(ctx, { base: '/assets/audio/' }), f = blank(), scene = scenes.drive, n = Math.round(seconds * 60);
  for (let i = 0; i < 200; i++) { scene.step(8 + i / 60, f, s, () => {}); s.update(f); }
  let sum = 0;
  for (let i = 0; i < n; i++) { scene.step(12 + i / 60, f, s, () => {}); const t = performance.now(); s.update(f); sum += performance.now() - t; }
  return { update: sum / n };
}
Object.assign(globalThis, { dkRender: render, dkLive: live, dkCost: cost });
