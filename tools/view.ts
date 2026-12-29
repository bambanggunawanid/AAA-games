/** Renderer bench: draws single pictures from given camera positions. Driven by tools/shot.mjs, or by hand through window.dk. */
import { createGpu } from '../src/engine/gpu.ts';
import { createEngine, type Engine, type FrameInput } from '../src/engine/engine.ts';
import { qualityFor } from '../src/engine/quality.ts';
import { createTrack } from '../src/game/track.ts';
import type { CameraPose, CarView, Track, TrackData } from '../src/game/types.ts';
import { createStage } from '../src/app/stage.ts';
import { LOOKS } from '../src/app/looks.ts';
import { blankRider } from '../src/game/rider.ts';
import type { RiderView } from '../src/engine/riders.ts';

const q = new URLSearchParams(location.search), canvas = document.getElementById('c') as HTMLCanvasElement, log = document.getElementById('log')!;
const errors: string[] = []; const say = (t: string) => { log.textContent = t; };
export interface View { /** Numbers of quality.ts that this picture and the ones after it change, for comparing. */ set?: Partial<import('../src/engine/quality.ts').Quality>; night?: number; enrich?: number; arena?: any; s?: number; d?: number; back?: number; up?: number; ahead?: number; aim?: number; side?: number; at?: [number, number, number]; to?: [number, number, number]; above?: boolean; fov?: number; roll?: number; focus?: number; aperture?: number; speed?: number; frames?: number; time?: number; exposure?: number; riders?: Record<string, any>[]; cars?: { kind: CarView['kind']; s: number; d?: number; tint?: number }[]; fx?: { kind: any; s: number; d: number; n: number; spread?: number; size?: number; vel?: [number, number, number] }[] }

async function start() {
  const g = await createGpu(m => { errors.push(m); console.error(m); }, (q.get('pack') as 'mobile' | 'none') ?? undefined, { canvas, force: q.has('gl'), plain: q.get('gl') === 'plain' }), quality = qualityFor((q.get('q') as any) ?? 'high', '', false); quality.name = 'fixed'; if (q.has('scale')) quality.scale = Number(q.get('scale'));
  if (q.has('shadow')) quality.shadow = Number(q.get('shadow'));
  for (const k of (q.get('off') ?? '').split(',')) if (k) (quality as any)[k] = false;                     // soft, contact
  if (q.has('grass')) quality.grassFar = Number(q.get('grass')); let track!: Track;
  const engine = await createEngine(g, canvas, q.get('base') ?? '../assets/', async f => (track = createTrack(await f.json<TrackData>('world/track.json'))), quality, (p, l) => say(`${Math.round(p * 100)} % ${l}`), !q.has('live'));
  const stage = createStage(engine); engine.resize(Number(q.get('w') ?? 960), Number(q.get('h') ?? 540));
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
    engine: engine as Engine, stage, track, errors,
    async view(v: View) {
      if (v.set) { engine.setQuality({ ...engine.quality, ...v.set }); const is = () => Object.entries(v.set!).every(([k, x]) => (engine.quality as any)[k] === x); while (!is()) await new Promise(ok => setTimeout(ok, 50)); }
      time = v.time ?? time; if (engine.night !== !!v.night) engine.night = !!v.night; if (v.enrich) await engine.enrich(); const n = v.frames ?? 12, dt = 1 / 60, sp = v.speed ?? 0; await g.queue.onSubmittedWorkDone();
      while (stage.riders?.prepare(50)); stage.clear(); const cast: RiderView[] = (v.riders ?? []).map((r, i) => {
        const st = Object.assign(blankRider(), r), a = track.at(r.s), d = r.d ?? 1.6, vel = r.speed ?? 14, turn = r.turn ?? 0; st.x = a.x + a.rx * d; st.y = a.y + a.ry * d; st.z = a.z + a.rz * d; st.yaw = Math.atan2(a.tx, a.tz) + turn; st.speed = vel; st.vx = a.tx * vel; st.vy = a.ty * vel; st.vz = a.tz * vel;
        return { id: `r${i}`, look: { ...LOOKS[r.look ?? i % LOOKS.length], who: r.who ?? r.body ?? 0, gear: r.gear ?? 0 }, state: st, up: [a.nx, a.ny, a.nz], hero: i === 0 };
      }), cars: CarView[] = (v.cars ?? []).map((c, i) => { const a = track.at(c.s), d = c.d ?? -2; return { id: i, kind: c.kind, tint: c.tint ?? 0xc7a878, x: a.x + a.rx * d, y: a.y + a.ry * d, z: a.z + a.rz * d, yaw: Math.atan2(-a.tx, -a.tz), pitch: Math.asin(-a.grade), roll: -a.bank, s: c.s, d, speed: 12, steer: 0, wheel: 1 }; });
      if (cast.length) for (let i = 0; i < 40; i++) { time += dt; stage.draw({ riders: cast, cars, dt, time, eye: [0, 0, 0], ahead: [0, 0, 1] }); }
      for (let i = 0; i < n; i++) {
        for (const e of v.fx ?? []) { const p = track.at(e.s); engine.effects.emit(e.kind, [p.x + p.rx * e.d, p.y + p.ry * e.d + 0.05, p.z + p.rz * e.d], e.vel ?? [0, 0.4, 0], e.n, e.spread, e.size); } engine.effects.update(0.06, (x, z) => engine.shared.land.height(x, z));
        const cam = pose(v, (i - n + 1) * sp * dt), h = track.at((v.s ?? 0) + 0), away = Math.hypot(cam.tx - cam.x, cam.ty - cam.y, cam.tz - cam.z) || 1, look: [number, number, number] = [(cam.tx - cam.x) / away, (cam.ty - cam.y) / away, (cam.tz - cam.z) / away]; time += dt;
        stage.draw({ riders: cast, cars, dt, time, eye: [cam.x, cam.y, cam.z], ahead: look, arena: v.arena ?? null }); const f: FrameInput = { time, dt, camera: cam, speed: Math.min(1, sp / 25), hero: [h.x, h.y, h.z], fade: 1, cut: i === 0, motionBlur: sp ? 1 : 0, exposure: v.exposure }; engine.render(f); await g.queue.onSubmittedWorkDone(); if (i === 0) await engine.shared.shade?.fill(); if (i === 0 && !v.exposure) await engine.settle();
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
