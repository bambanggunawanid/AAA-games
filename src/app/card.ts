/** How long the graphics card works, as well as a page can find out: by the card's own clock where the browser lets one read it, and by the moment at which everything is done, which every browser tells. For the speed test. */
import { type Gpu, screenPass, target } from '../engine/gpu.ts';

export interface Work { /** ms until the last call was made: the page's own share. */ told: number; /** ms from the first call until the card was done. */ total: number; /** ms that all pictures took by the clock of the card; null where there is none, or when something came between. */ card: number | null }
export interface Card {
  readonly clock: boolean;
  /** `draw` tells the card what to do, and calls `next` after every picture of a row. The answer comes later; until then nothing else should be drawn. `chew`: so much of something else the card gets to do
   *  first, a hundredth of a millisecond to a few ms each. Its time is in `total`, but not in `card`. */ time(chew: number, draw: (next: () => void) => void, done: (w: Work) => void): void;
  free(): void;
}
/** Pictures in a row at most. */
const ROW = 8;
/** Nobody waits longer for what the clock has to say, ms. */
const PATIENCE = 200;

/** Asks again and again until the answer is yes. Timers of a page are too coarse for that; messages to itself come back in a tenth of a millisecond, and pictures still find their way in between. */
function asking() {
  const { port1, port2 } = new MessageChannel(); let ask: (() => boolean) | null = null; const post = () => port2.postMessage(0);
  port1.onmessage = () => { if (ask) if (ask()) ask = null; else post(); };
  return { until(yes: () => boolean) { ask = yes; post(); }, free() { ask = null; port1.close(); } };
}

/** Work that every card has to do and none can guess: one small picture painted over and over, each layer added to those below, or a clever card would leave out what is covered. */
type Mill = (times: number) => void;
const mills = new WeakMap<GPUDevice, Mill>();
function millOf(g: Gpu): Mill {
  let m = mills.get(g.device); if (m) return m;
  const CODE = `@fragment fn fs(i: FS) -> @location(0) vec4f { var v = i.uv.xyxy * vec4f(1.0, 1.7, 2.3, 3.1); for (var k = 0; k < 24; k++) { v = fract(v * 1.37 + v.yzwx * v.zwxy + 0.11); } return v * 0.01; }`, one: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one' };
  const view = target(g, 'mill', 256, 256, 'rgba8unorm').createView(), pass = screenPass(g, 'mill', CODE, [{ format: 'rgba8unorm', blend: { color: one, alpha: one } }], []), none = pass.bind([]);
  m = times => { const e = g.device.createCommandEncoder({ label: 'mill' }), p = e.beginRenderPass({ label: 'mill', colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] }); p.setPipeline(pass.pipeline); p.setBindGroup(0, none); p.draw(3, times); p.end(); g.queue.submit([e.finish()]); };
  mills.set(g.device, m); return m;
}

export const createCard = (g: Gpu, now = () => performance.now()): Card => (g.gl ? withGl(g.gl.gl, now, millOf(g)) : withGpu(g, now, millOf(g)));
interface Clock { readonly TIME_ELAPSED_EXT: number; readonly GPU_DISJOINT_EXT: number }
export function withGl(gl: WebGL2RenderingContext, now: () => number, chew: Mill): Card {
  const clock = gl.getExtension('EXT_disjoint_timer_query_webgl2') as Clock | null, wait = asking();
  return {
    clock: !!clock, free: wait.free,
    time(times, draw, done) {
      // every picture gets a question of its own, so that the time in which the card waits for the page between two of them does not count
      const asked: WebGLQuery[] = []; let q: WebGLQuery | null = null; const open = () => { q = clock && gl.createQuery(); if (q) { gl.beginQuery(clock!.TIME_ELAPSED_EXT, q); asked.push(q); } }, close = () => { if (q) gl.endQuery(clock!.TIME_ELAPSED_EXT); q = null; };
      const from = now(); if (times) { chew(times); gl.flush(); } const start = now(); open(); draw(() => { close(); gl.flush(); open(); }); const told = now() - start; close(); const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush(); let total = 0;
      wait.until(() => {
        const gone = gl.isContextLost(); if (!total) { if (sync && !gone && gl.clientWaitSync(sync, 0, 0) === gl.TIMEOUT_EXPIRED) return false; total = now() - from; gl.deleteSync(sync); }
        const known = gone || asked.every(x => gl.getQueryParameter(x, gl.QUERY_RESULT_AVAILABLE) as boolean); if (!known && now() - from < total + PATIENCE) return false;
        const sum = clock && known && !gone && !gl.getParameter(clock.GPU_DISJOINT_EXT) ? asked.reduce<number>((a, x) => a + (gl.getQueryParameter(x, gl.QUERY_RESULT) as number), 0) / 1e6 : 0; for (const x of asked) gl.deleteQuery(x);
        done({ told, total, card: sum || null }); return true;
      });
    },
  };
}

/** WebGPU writes the time down at the beginning and the end of a pass. Empty ones before and after every picture do that here, and always their end: some cards begin with a pass before they are through with the last one. */
export function withGpu(g: Gpu, now: () => number, chew: Mill): Card {
  const D = g.device, n = (ROW + 1) * 2, marks = g.timestamps ? { set: D.createQuerySet({ type: 'timestamp', count: n }), sum: D.createBuffer({ size: n * 8, usage: 0x200 | 4 }), read: D.createBuffer({ size: n * 8, usage: 8 | 1 }) } : null;          // 0x200: answers of queries, 4: copied from; 8: copied to, 1: read
  return {
    clock: !!marks, free() { marks?.set.destroy(); marks?.sum.destroy(); marks?.read.destroy(); },
    time(times, draw, done) {
      let at = 0; const mark = () => { if (!marks || at >= n) return; const e = D.createCommandEncoder(), i = at++; e.beginComputePass({ timestampWrites: { querySet: marks.set, endOfPassWriteIndex: i } }).end(); g.queue.submit([e.finish()]); };
      const from = now(); if (times) chew(times); const start = now(); mark(); draw(() => { mark(); mark(); }); const told = now() - start; if (at % 2) mark(); const some = at;
      if (marks) { const e = D.createCommandEncoder(); e.resolveQuerySet(marks.set, 0, some, marks.sum, 0); e.copyBufferToBuffer(marks.sum, 0, marks.read, 0, some * 8); g.queue.submit([e.finish()]); }
      const finish = async () => {
        await g.queue.onSubmittedWorkDone().catch(() => { /* the card is gone */ }); const total = now() - from; let sum = 0;
        if (marks) try { await marks.read.mapAsync(1, 0, some * 8); const t = new BigUint64Array(marks.read.getMappedRange(0, some * 8)); for (let i = 0; i < some; i += 2) { const ms = Number(t[i + 1] - t[i]) / 1e6; if (ms > 0 && ms < 1e4) sum += ms; } marks.read.unmap(); } catch { /* nobody may look */ }
        done({ told, total, card: sum || null });
      }; void finish();
    },
  };
}
