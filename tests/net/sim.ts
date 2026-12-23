/** Simulated time and people for the tests: a minute of racing takes a moment, and every run is the same. */
import { createMultiplayer, type MultiplayerOptions } from '../../src/net/index.ts';
import type { NetEnv } from '../../src/net/env.ts';
import { createMemoryHub, type HubClient, type HubOptions } from '../../src/net/transport-local.ts';
import type { Appearance, Multiplayer, MultiplayerEvents, RiderNetState } from '../../src/net/types.ts';

export function prng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface World {
  /** True time in ms, which none of the clients can see. */
  readonly time: number;
  readonly random: () => number;
  /** A computer whose clock started `offset` ms ago and runs `drift` parts per million fast. */
  machine(offset?: number, drift?: number): NetEnv;
  run(ms: number): Promise<void>;
}

export function createWorld(seed = 1): World {
  type Job = { at: number; n: number; fn: () => void; off: boolean };
  const heap: Job[] = [], random = prng(seed);
  let time = 0, n = 0;
  const before = (a: Job, b: Job) => a.at < b.at || (a.at === b.at && a.n < b.n);
  function push(job: Job) {
    let i = heap.push(job) - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (!before(heap[i], heap[p])) break; [heap[i], heap[p]] = [heap[p], heap[i]]; i = p; }
  }
  function pop(): Job {
    const top = heap[0], last = heap.pop()!;
    if (heap.length) {
      heap[0] = last;
      for (let i = 0; ;) {
        let k = 2 * i + 1;
        if (k >= heap.length) break;
        if (k + 1 < heap.length && before(heap[k + 1], heap[k])) k++;
        if (!before(heap[k], heap[i])) break;
        [heap[i], heap[k]] = [heap[k], heap[i]]; i = k;
      }
    }
    return top;
  }
  const at = (when: number, fn: () => void): Job => { const job = { at: when, n: n++, fn, off: false }; push(job); return job; };
  return {
    get time() { return time; },
    random,
    machine(offset = 1000, drift = 0) {
      const speed = 1 + drift / 1e6;
      const env: NetEnv = {
        now: () => offset + time * speed,
        after(ms, fn) { const job = at(time + Math.max(0, ms) / speed, fn); return () => { job.off = true; }; },
        every(ms, fn) {
          let job: Job;
          const again = () => { job = at(time + ms / speed, () => { again(); fn(); }); };
          job = at(time + (ms / speed) * random(), () => { again(); fn(); });       // ticks of different machines are not in step
          return () => { job.off = true; };
        },
        random,
      };
      return env;
    },
    async run(ms) {
      const end = time + ms, settle = async () => { for (let i = 0; i < 30; i++) await null; };
      await settle();
      while (heap.length && heap[0].at <= end) {
        const job = pop();
        if (job.off) continue;
        time = job.at; job.fn();
        await null; await null;                          // lets promises that depend on it go on
      }
      time = end;
      await settle();
    },
  };
}

export const LOOK: Appearance = { who: 0, gear: 0, shirt: 0xeeddcc, pants: 0x334455, helmet: 0xdd5522, shoes: 0x886644, skin: 0xcc9966, hair: 0x332211, board: 1, wheels: 0xff6633 };

export interface Person {
  name: string; mp: Multiplayer; env: NetEnv; line: HubClient;
  /** Everything that was told, in order. */
  log: { ev: keyof MultiplayerEvents; arg: any }[];
  heard(ev: keyof MultiplayerEvents): any[];
}

/** A number of people around one simulated relay. */
export function createParty(world: World, o: Omit<HubOptions, 'env'> = {}) {
  const hub = createMemoryHub({ env: world.machine(0), ...o });
  return {
    hub,
    person(name: string, clock: { offset?: number; drift?: number } = {}, opts: MultiplayerOptions = {}): Person {
      const env = world.machine(clock.offset ?? 1000 + world.random() * 5e6, clock.drift ?? (world.random() - 0.5) * 100);
      const line = hub.transport(env), mp = createMultiplayer({ transport: line, env, ...opts });
      const log: Person['log'] = [];
      for (const ev of ['status', 'players', 'joined', 'left', 'race', 'finish', 'emote', 'action', 'notice'] as const)
        mp.on(ev, ((...args: unknown[]) => { log.push({ ev, arg: ev === 'emote' || ev === 'action' ? args : args[0] }); }) as never);
      return { name, mp, env, line, log, heard: (ev) => log.filter((l) => l.ev === ev).map((l) => l.arg) };
    },
    async join(world: World, people: Person[], room = 'test', gap = 300) {
      for (const p of people) { void p.mp.join(room, { name: p.name, look: LOOK }); await world.run(gap); }
    },
  };
}

/** Calls `frame` like a 60 Hz display would, at slightly uneven moments, until the returned function is called. */
export function frames(world: World, env: NetEnv, frame: (now: number) => void, hz = 60): () => void {
  let on = true;
  const loop = () => { if (!on) return; frame(env.now()); env.after(1000 / hz + (world.random() - 0.5) * 2, loop); };
  env.after(world.random() * 16, loop);
  return () => { on = false; };
}

export const blank = (): RiderNetState => ({ t: 0, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, yaw: 0, board: 0, lean: 0, crouch: 0, slide: 0, steer: 0, s: 0, flags: 0, score: 0 });

/** Where a rider is at race clock t (ms) who weaves down a road at `speed` m/s in bends of `radius` metres. */
export function weave(t: number, speed = 25, radius = 35, lane = 0, out = blank()): RiderNetState {
  // Heading swings like a clothoid road: curvature is a sine along the way, at most 1 / radius.
  const s = speed * Math.max(0, t) / 1000, wave = 140, k = (2 * Math.PI) / wave, amp = 1 / (radius * k);
  const heading = (u: number) => amp * (1 - Math.cos(k * u)) - amp;
  // Position by Simpson's rule in steps short enough to be exact to a hundredth of a millimetre.
  const a = cached(speed, radius, s, heading);
  const yaw = heading(s), moving = t > 0 ? speed : 0;
  Object.assign(out, blank());
  out.t = t; out.x = a.x + lane; out.z = a.z; out.y = 200 - 0.08 * s;
  out.vx = moving * Math.sin(yaw); out.vz = moving * Math.cos(yaw); out.vy = moving * -0.08;
  out.yaw = yaw; out.s = s; out.lean = Math.sin(k * s); out.crouch = 0.5;
  return out;
}
const tables = new Map<string, { x: number; z: number }[]>();
const STEP = 0.25;
function cached(speed: number, radius: number, s: number, heading: (u: number) => number) {
  const key = `${speed}:${radius}`, table = tables.get(key) ?? [{ x: 0, z: 0 }];
  tables.set(key, table);
  const add = (from: { x: number; z: number }, u: number, h: number) => {
    const f = [heading(u), heading(u + h / 2), heading(u + h)];
    return {
      x: from.x + (h / 6) * (Math.sin(f[0]) + 4 * Math.sin(f[1]) + Math.sin(f[2])),
      z: from.z + (h / 6) * (Math.cos(f[0]) + 4 * Math.cos(f[1]) + Math.cos(f[2])),
    };
  };
  const i = Math.floor(s / STEP);
  while (table.length <= i) table.push(add(table[table.length - 1], (table.length - 1) * STEP, STEP));
  return add(table[i], i * STEP, s - i * STEP);
}

export const percentile = (list: number[], p: number): number => [...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(list.length * p))];
