/** Clock and timers of the online layer.  Tests pass their own and run a whole race in simulated time. */
export interface NetEnv {
  now(): number;                                       // ms, monotonic
  after(ms: number, fn: () => void): () => void;       // once; returns cancel
  every(ms: number, fn: () => void): () => void;       // repeated, also in hidden tabs where the browser allows it
  random(): number;                                    // 0..1
}

/** Browsers slow the timers of a hidden tab to one a second and later to one a minute, but not those of a worker.
 *  A host who switches to a chat window to send the link has to stay in the room, so the beat comes from a worker,
 *  and the plain timer only runs until the worker's first beat (or for good where workers are not allowed). */
function steadyBeat(ms: number, fn: () => void): () => void {
  let timer: ReturnType<typeof setInterval> | undefined = setInterval(fn, ms);
  let worker: Worker | undefined;
  if (typeof Worker === 'function' && typeof Blob === 'function') {
    try {
      const url = URL.createObjectURL(new Blob([`setInterval(()=>postMessage(0),${ms})`], { type: 'text/javascript' }));
      worker = new Worker(url);
      worker.onmessage = () => {
        if (timer !== undefined) { clearInterval(timer); timer = undefined; URL.revokeObjectURL(url); }
        fn();
      };
      worker.onerror = (e) => { e.preventDefault(); URL.revokeObjectURL(url); };
    } catch { /* blocked by the page's security policy: the plain timer goes on */ }
  }
  return () => { clearInterval(timer); worker?.terminate(); };
}

export const browserEnv: NetEnv = {
  now: () => performance.now(),
  after(ms, fn) { const id = setTimeout(fn, ms); return () => clearTimeout(id); },
  every: steadyBeat,
  random: Math.random,
};

const STEP = 250;
/** Calls `fn` once after `ms` of waiting for an answer. A slow device stands still for seconds while it draws its first pictures, and what has long arrived is only read after that. So a standstill counts as one step,
 *  however long it was. */
export function patiently(env: NetEnv, ms: number, fn: () => void): () => void {
  let left = ms, cancel = () => {};
  const step = () => { const wait = Math.min(STEP, left); left -= wait; if (wait > 0) cancel = env.after(wait, step); else fn(); };
  step(); return () => cancel();
}
