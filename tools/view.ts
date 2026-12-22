/** Renderer bench: draws single pictures from given camera positions. Driven by tools/shot.mjs, or by hand through window.dk. */
import { createGpu } from '../src/engine/gpu.ts';
import { createEngine, type Engine, type FrameInput } from '../src/engine/engine.ts';
import { qualityFor } from '../src/engine/quality.ts';
import { createTrack } from '../src/game/track.ts';
import type { CameraPose, Track, TrackData } from '../src/game/types.ts';

const q = new URLSearchParams(location.search), canvas = document.getElementById('c') as HTMLCanvasElement, log = document.getElementById('log')!;
const errors: string[] = []; const say = (t: string) => { log.textContent = t; };
export interface View { s?: number; d?: number; back?: number; up?: number; ahead?: number; aim?: number; side?: number; at?: [number, number, number]; to?: [number, number, number]; above?: boolean; fov?: number; roll?: number; focus?: number; aperture?: number; speed?: number; frames?: number; time?: number; exposure?: number; fx?: { kind: any; s: number; d: number; n: number; spread?: number; size?: number; vel?: [number, number, number] }[] }

async function start() {
  const g = await createGpu(m => { errors.push(m); console.error(m); }), quality = qualityFor((q.get('q') as any) ?? 'high', '', false); quality.name = 'fixed'; if (q.has('scale')) quality.scale = Number(q.get('scale'));
  if (q.has('shadow')) quality.shadow = Number(q.get('shadow'));
  if (q.has('grass')) quality.grassFar = Number(q.get('grass')); let track!: Track;
  const engine = await createEngine(g, canvas, q.get('base') ?? '../assets/', async f => (track = createTrack(await f.json<TrackData>('world/track.json'))), quality, (p, l) => say(`${Math.round(p * 100)} % ${l}`), !q.has('live'));
  engine.resize(Number(q.get('w') ?? 960), Number(q.get('h') ?? 540));
  let time = 20;
  const pose = (v: View, advance = 0): CameraPose => {
    let eye: number[], to: number[];
    if (v.at) { const g0 = v.above ? engine.shared.land.height(v.at[0], v.at[2]) : 0; eye = [v.at[0], v.at[1] + g0, v.at[2]]; to = v.to ?? [eye[0], eye[1], eye[2] - 10]; if (v.above && v.to) to = [v.to[0], v.to[1] + engine.shared.land.height(v.to[0], v.to[2]), v.to[2]]; }
    else {
      const s = (v.s ?? track.start) + advance, a = track.at(s - (v.back ?? 5)), b = track.at(s + (v.ahead ?? 14)), d = v.d ?? 1.6, e = d + (v.side ?? 0);
      eye = [a.x + a.rx * e + a.nx * (v.up ?? 1.9), a.y + a.ry * e + a.ny * (v.up ?? 1.9), a.z + a.rz * e + a.nz * (v.up ?? 1.9)]; to = [b.x + b.rx * d, b.y + b.ry * d + (v.aim ?? 0.9), b.z + b.rz * d];
    }
    return { x: eye[0], y: eye[1], z: eye[2], tx: to[0], ty: to[1], tz: to[2], roll: v.roll ?? 0, fov: v.fov ?? 0.95, focus: v.focus ?? 6, aperture: v.aperture ?? 0 };
  };
  const dk = {
    engine: engine as Engine, track, errors,
    async view(v: View) {
      time = v.time ?? time; const n = v.frames ?? 12, dt = 1 / 60, sp = v.speed ?? 0; await g.queue.onSubmittedWorkDone();
      engine.effects.clear();
      for (let i = 0; i < n; i++) {
        for (const e of v.fx ?? []) { const p = track.at(e.s); engine.effects.emit(e.kind, [p.x + p.rx * e.d, p.y + p.ry * e.d + 0.05, p.z + p.rz * e.d], e.vel ?? [0, 0.4, 0], e.n, e.spread, e.size); } engine.effects.update(0.06, (x, z) => engine.shared.land.height(x, z));
        const cam = pose(v, (i - n + 1) * sp * dt), h = track.at((v.s ?? 0) + 0); time += dt;
        const f: FrameInput = { time, dt, camera: cam, speed: Math.min(1, sp / 25), hero: [h.x, h.y, h.z], fade: 1, cut: i === 0, motionBlur: sp ? 1 : 0, exposure: v.exposure }; engine.render(f); await g.queue.onSubmittedWorkDone();
      }
    },
    async png() {
      const c = await engine.capture(), o = new OffscreenCanvas(c.w, c.h); o.getContext('2d')!.putImageData(new ImageData(c.data as any, c.w, c.h), 0, 0); const b = new Uint8Array(await (await o.convertToBlob({ type: 'image/png' })).arrayBuffer());
      let s = ''; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s);
    },
  };
  (window as any).dk = dk; say(engine.stats());
  if (q.has('live')) { const v: View = { s: Number(q.get('live')) || 200 }; let last = performance.now(), s = v.s!; const loop = (t: number) => { const dt = Math.min(0.05, (t - last) / 1000); last = t; time += dt; s += dt * 16; const cam = pose({ ...v, s }); const h = track.at(s); engine.resize(innerWidth * devicePixelRatio, innerHeight * devicePixelRatio); engine.render({ time, dt, camera: cam, speed: 0.7, hero: [h.x, h.y, h.z], fade: 1, cut: false, motionBlur: 1 }); say(engine.stats()); requestAnimationFrame(loop); }; requestAnimationFrame(loop); }
}
start().catch(e => { errors.push(String(e?.stack ?? e)); console.error(e); say(String(e?.message ?? e)); (window as any).dkFailed = String(e?.stack ?? e); });
