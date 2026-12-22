import { describe, expect, it } from 'vitest';
import { MAX_AHEAD, MAX_DELAY, MIN_DELAY, createPlayback } from '../../src/net/playback.ts';
import type { HubOptions } from '../../src/net/transport-local.ts';
import type { RiderNetState } from '../../src/net/types.ts';
import { blank, createParty, createWorld, frames, percentile, weave } from './sim.ts';

const QUICK = 5000;

/** Straight on at 25 m/s for 12 s, then a fall that ends at rest 0.6 s later. */
function fall(t: number): RiderNetState {
  const u = Math.min(0.6, Math.max(0, t - 12000) / 1000), z = 25 * Math.max(0, Math.min(t, 12000)) / 1000 + 25 * u - 25 / 1.2 * u * u;
  return { ...blank(), t, z, s: z, vz: t > 0 ? 25 * (1 - u / 0.6) : 0, flags: u ? 2 : 0 };
}

/** A rides, B watches at 60 frames a second. Errors in centimetres against where A really was, or is. */
async function watch(net: Omit<HubOptions, 'env'>, o: { lead?: boolean; radius?: number; seconds?: number } = {}) {
  const world = createWorld(5), party = createParty(world, net);
  const a = party.person('A'), b = party.person('B', {}, { lead: o.lead });
  await party.join(world, [a, b]);
  await world.run(1500);
  a.mp.startRace();
  frames(world, a.env, (now) => { if (a.mp.race.phase !== 'lobby') a.mp.sendState(weave(now - a.mp.race.startAt, 25, o.radius ?? 70)); });
  const there: number[] = [], now_: number[] = [], late: number[] = [], out = blank();
  frames(world, b.env, (now) => {
    const s = b.mp.sample(a.mp.selfId, now, out), clock = now - b.mp.race.startAt;
    if (!s || b.mp.race.phase !== 'racing' || clock < 2000) return;
    const was = weave(s.t, 25, o.radius ?? 70), is = weave(clock, 25, o.radius ?? 70);
    there.push(100 * Math.hypot(s.x - was.x, s.y - was.y, s.z - was.z));
    now_.push(100 * Math.hypot(s.x - is.x, s.z - is.z));
    late.push(clock - s.t);
  });
  await world.run(5000 + 1000 * (o.seconds ?? 25));
  return { there, now: now_, late };
}
const cm = (l: number[]) => `${percentile(l, 0.5).toFixed(1)} cm in the middle, ${percentile(l, 0.99).toFixed(1)} cm at 99 %, ${Math.max(...l).toFixed(1)} cm at worst`;

describe('remote riders at 25 m/s through 70 m bends', () => {
  it('are drawn on their line within half a centimetre', { timeout: 30000 }, async () => {
    for (const [name, net] of [
      ['60 ms, 15 ms jitter', { latency: 30, jitter: 15 }], ['100 ms, 30 ms jitter, 2 % loss', { latency: 50, jitter: 30, loss: 0.02 }],
      ['200 ms, 40 ms jitter, 10 % loss', { latency: 100, jitter: 40, loss: 0.1 }],
    ] as [string, Omit<HubOptions, 'env'>][]) {
      const r = await watch(net);
      console.log(`[riders] ${name}: off the line ${cm(r.there)}; shown ${percentile(r.late, 0.5).toFixed(0)} ms late`);
      expect(r.there.length).toBeGreaterThan(1000);
      expect(Math.max(...r.there)).toBeLessThan(0.5);
      expect(Math.max(...r.late)).toBeLessThan(200 + 40 + MAX_DELAY);
    }
  });

  it('stay on it in a bend no one could hold', { timeout: 30000 }, async () => {
    const r = await watch({ latency: 30, jitter: 15 }, { radius: 35 });
    console.log(`[riders] same through 35 m bends: ${cm(r.there)}`);
    expect(Math.max(...r.there)).toBeLessThan(0.5);
  });

  it('can be drawn where they are right now instead', { timeout: 30000 }, async () => {
    for (const [name, net, limit] of [
      ['60 ms, 15 ms jitter', { latency: 30, jitter: 15 }, 5], ['100 ms, 30 ms jitter, 2 % loss', { latency: 50, jitter: 30, loss: 0.02 }, 10],
    ] as [string, Omit<HubOptions, 'env'>, number][]) {
      const plain = await watch(net), lead = await watch(net, { lead: true });
      console.log(`[riders] ${name}, predicted: ${cm(lead.now)} from the true place now; without prediction ${(percentile(plain.now, 0.5) / 100).toFixed(1)} m behind it`);
      expect(percentile(lead.now, 0.99)).toBeLessThan(limit);
    }
  });
});

describe('a predicted rider who falls', () => {
  it('slides back less than a metre', { timeout: 30000 }, async () => {
    for (const lead of [false, true]) {
      const world = createWorld(3), party = createParty(world, { latency: 30, jitter: 15 }), a = party.person('A'), b = party.person('B', {}, { lead }), out = blank();
      await party.join(world, [a, b]);
      await world.run(1500);
      a.mp.startRace();
      frames(world, a.env, (now) => { if (a.mp.race.phase !== 'lobby') a.mp.sendState(fall(now - a.mp.race.startAt)); });
      let furthest = 0, back = 0, off = 0;
      frames(world, b.env, (now) => {
        const s = b.mp.sample(a.mp.selfId, now, out), clock = now - b.mp.race.startAt;
        if (!s || b.mp.race.phase !== 'racing') return;
        furthest = Math.max(furthest, s.z); back = Math.max(back, furthest - s.z);
        if (clock > 11000) off = Math.max(off, Math.abs(s.z - fall(clock).z));
      });
      await world.run(20000);
      console.log(`[riders] a fall from 25 m/s to rest in 0.6 s, 60 ms away, ${lead ? 'predicted' : 'shown late'}: slides back ${back.toFixed(2)} m, at most ${off.toFixed(2)} m from the true place`);
      expect(back).toBeLessThan(lead ? 0.8 : 0.03);
      expect(out.z).toBeCloseTo(fall(20000).z, 1);
      if (lead) expect(off).toBeLessThan(0.8);
    }
  });
});

describe('playback', () => {
  const at = (t: number, over: Partial<RiderNetState> = {}): RiderNetState => ({ ...blank(), t, z: 20 * t / 1000, vz: 20, s: 20 * t / 1000, ...over });
  /** Feeds states every 50 ms up to `end`, on a line at 20 m/s. */
  const fed = (end: number, make = at) => { const p = createPlayback(); for (let t = 0; t <= end; t += 50) { p.push([make(t)], 1000 + t); p.sample(1000 + t, blank()); } return p; };

  it('goes on for 250 ms without news and then comes to rest', { timeout: QUICK }, () => {
    const p = fed(2000), out = blank(), z: number[] = [];
    for (let t = 2000; t <= 5000; t += 10) { p.sample(1000 + t, out); z.push(out.z); }
    const steps = z.slice(1).map((v, i) => v - z[i]);
    expect(Math.min(...steps)).toBeGreaterThanOrEqual(-1e-6);                 // never backwards
    expect(Math.max(...steps)).toBeLessThan(0.23);                             // never faster than it rode
    const end = z[z.length - 1];
    expect(end - 40).toBeGreaterThan(20 * MAX_AHEAD / 1000);
    expect(end - 40).toBeLessThan(20 * (MAX_AHEAD + 200) / 1000);
    expect(Math.hypot(out.vx, out.vy, out.vz)).toBeLessThan(0.01);
    expect(p.sample(1000 + 9000, out)).toBeNull();                             // and is not drawn for ever
  });

  it('slides back onto the line when news comes, without a jump', { timeout: QUICK }, () => {
    const p = fed(2000), out = blank();
    let last = NaN, biggest = 0;
    for (let t = 2000; t <= 4000; t += 10) {
      if (t >= 2600 && t % 50 === 0) p.push([at(t)], 1000 + t);
      p.sample(1000 + t, out);
      if (!Number.isNaN(last)) biggest = Math.max(biggest, Math.abs(out.z - last));
      last = out.z;
    }
    expect(biggest).toBeLessThan(0.8);
    expect(Math.abs(out.z - 20 * out.t / 1000)).toBeLessThan(0.02);
  });

  it('turns angles the short way', { timeout: QUICK }, () => {
    const spin = (t: number) => at(t, { yaw: Math.PI - 0.1 + 0.004 * t > Math.PI ? 0.004 * t - Math.PI - 0.1 : Math.PI - 0.1 + 0.004 * t });
    const p = fed(200, spin), out = blank();
    for (let t = 200; t < 420; t += 5) { p.sample(1000 + t, out); expect(Math.abs(out.yaw)).toBeGreaterThan(2); }
  });

  it('cuts when a rider is put back on the road, near or far', { timeout: QUICK }, () => {
    for (const x of [8, 500]) for (const zero of [undefined, 1000]) for (const lost of [false, true]) {
      const p = createPlayback(), out = blank(), place = (t: number) => at(t, { x: t < 1000 ? 0 : x });
      for (let t = 0; t <= 2000; t += 10) {
        if (t % 50 === 0 && !(lost && t === 1000)) p.push([place(t), place(t - 50)], 1040 + t);
        if (!p.sample(1040 + t, out, zero)) continue;
        expect(out.x < 0.01 || out.x > x - 0.01).toBe(true);                   // never anywhere in between
      }
      expect(out.x).toBeCloseTo(x, 3);
    }
  });

  it('corrects a wrong guess without a jolt', { timeout: QUICK }, () => {
    // Straight on at 20 m/s, then within a tenth of a second the board goes sideways and the wheels bite. Seen 80 ms later.
    const slide = (t: number) => { const u = Math.max(0, t - 3000) / 1000; return at(t, { z: 0.02 * t - 3 * u * u, vz: 20 - 6 * u, board: 0.9 * Math.min(1, u / 0.1), lean: Math.min(1, u / 0.2) }); };
    const p = createPlayback(), out = blank(), was = { z: NaN, v: NaN, board: 0, lean: 0 }, most = { jolt: 0, board: 0, lean: 0, off: 0 };
    for (let i = 0; i < 300; i++) {
      const t = i * 1000 / 60;
      if (i % 3 === 0) p.push([slide(t), slide(t - 50)], 1080 + t);
      const clock = t + 80;
      if (!p.sample(1000 + clock, out, 1000)) continue;
      const v = (out.z - was.z) * 60;
      if (clock > 2000) {
        most.jolt = Math.max(most.jolt, Math.abs(v - was.v)); most.off = Math.max(most.off, Math.abs(out.z - slide(clock).z));
        most.board = Math.max(most.board, Math.abs(out.board - was.board)); most.lean = Math.max(most.lean, Math.abs(out.lean - was.lean));
      }
      Object.assign(was, { z: out.z, v, board: out.board, lean: out.lean });
    }
    expect(most.jolt).toBeLessThan(0.5);                                       // m/s from one picture to the next, while 0.8 have to go
    expect(most.board).toBeLessThan(0.15);                                     // rad, as fast as the board really turned
    expect(most.lean).toBeLessThan(0.1);
    expect(most.off).toBeLessThan(0.1);
    expect(out.z).toBeCloseTo(slide(out.t).z, 1);
  });

  it('stops soon when a rider ran into something, instead of sinking into it', { timeout: QUICK }, () => {
    // Into a car at 20 m/s and thrown back at 2.5. The first news of that is 120 ms old, so by then he is drawn 2.7 m too far.
    const hit = (t: number) => { const u = Math.min(0.39, (t - 3010) / 1000); return u < 0 ? at(t) : at(t, { z: 60.2 - 2.5 * u + 3.2 * u * u, vz: -2.5 + 6.4 * u }); };
    const p = createPlayback(), out = blank();
    let furthest = 0, off = 0;
    for (let i = 0; i < 300; i++) {
      const t = i * 1000 / 60, clock = t + 80;
      if (i % 3 === 0) p.push([hit(t), hit(t - 50)], 1080 + t);
      if (!p.sample(1000 + clock, out, 1000)) continue;
      furthest = Math.max(furthest, out.z);
      if (clock > 3130 + 150) off = Math.max(off, Math.abs(out.z - hit(clock).z));
    }
    expect(furthest).toBeLessThan(20 * 3.13 + 0.35);
    expect(off).toBeLessThan(0.5);
  });

  it('makes good a lost update with the older state of the next', { timeout: QUICK }, () => {
    const p = createPlayback(), out = blank(), wave = (t: number) => at(t, { x: 0.3 * Math.sin(t / 90), vx: 300 / 90 * Math.cos(t / 90) });
    let worst = 0;
    for (let t = 0; t <= 4000; t += 10) {
      if (t % 100 === 0) p.push([wave(t), wave(t - 50)], 1000 + t);            // every second one is missing
      if (p.sample(1000 + t, out) && t > 1000) worst = Math.max(worst, Math.abs(out.x - 0.3 * Math.sin(out.t / 90)));
    }
    expect(worst).toBeLessThan(0.02);
  });

  it('keeps its delay between 90 and 220 ms', { timeout: QUICK }, () => {
    const world = createWorld(3);
    for (const jitter of [0, 30, 100, 400]) {
      const p = createPlayback();
      let now = 0;
      for (let t = 0; t < 20000; t += 50) { now = Math.max(now, 1000 + t + world.random() * jitter); p.push([at(t)], now); p.sample(now, blank()); }
      expect(p.delay).toBeGreaterThanOrEqual(MIN_DELAY);
      expect(p.delay).toBeLessThanOrEqual(MAX_DELAY);
      if (jitter === 0) expect(p.delay).toBeLessThan(100);
      if (jitter === 400) expect(p.delay).toBe(MAX_DELAY);
    }
  });

  it('starts over when the race clock does', { timeout: QUICK }, () => {
    const p = fed(3000), out = blank();
    for (let t = -4000; t <= -3000; t += 50) { p.push([at(t, { z: 5, vz: 0, s: 5 })], 9000 + t); p.sample(9000 + t, out); }
    expect(out.z).toBe(5);
    expect(out.t).toBeLessThan(0);
  });
});
