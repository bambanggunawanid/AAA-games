import { describe, expect, it } from 'vitest';
import type { HubOptions } from '../../src/net/transport-local.ts';
import { createParty, createWorld, frames, percentile, weave } from './sim.ts';

/** Starts a race among `n` people whose clocks began up to a day apart and run up to 100 ppm wrong, and returns the
 *  true moment, which only the simulation knows, at which every race clock reads zero. */
async function starts(seed: number, n: number, net: Omit<HubOptions, 'env'>): Promise<number[]> {
  const world = createWorld(seed), party = createParty(world, net);
  const people = Array.from({ length: n }, (_, i) => party.person(`P${i}`, { offset: 1000 + world.random() * 864e5, drift: (world.random() - 0.5) * 200 }));
  await party.join(world, people, 'test', 150);
  await world.run(1000);
  const host = people.find((p) => p.mp.isHost)!;
  host.mp.startRace();
  const zero = new Map<string, number>();
  for (const p of people) {
    p.mp.on('race', (r) => { if (r.phase === 'racing') zero.set(p.name, world.time - (p.env.now() - r.startAt)); });
    frames(world, p.env, (now) => { if (p.mp.race.phase !== 'lobby') p.mp.sendState(weave(now - p.mp.race.startAt)); });
  }
  await world.run(6000);
  expect(zero.size).toBe(n);
  expect(new Set(people.map((p) => p.mp.race.seed)).size).toBe(1);
  return [...zero.values()];
}
const spread = (list: number[]) => Math.max(...list) - Math.min(...list);

describe('countdown', () => {
  const cases: [string, Omit<HubOptions, 'env'>, number][] = [
    ['20 to 200 ms apart, 20 ms jitter', { latency: [10, 100], jitter: 20 }, 12],
    ['20 to 200 ms apart, 60 ms jitter, 5 % loss', { latency: [10, 100], jitter: 60, loss: 0.05 }, 25],
    ['20 to 200 ms apart, 30 ms jitter, one way up to 10 ms slower', { latency: [10, 100], jitter: 30, skew: 10 }, 25],
  ];
  for (const [name, net, limit] of cases) it(`lets six riders go together: ${name}`, { timeout: 30000 }, async () => {
    const all: number[] = [];
    for (let seed = 1; seed <= 10; seed++) all.push(spread(await starts(seed, 6, net)));
    console.log(`[countdown] ${name}: first to last rider ${percentile(all, 0.5).toFixed(1)} ms in the middle, ${Math.max(...all).toFixed(1)} ms at worst of 10 races`);
    expect(Math.max(...all)).toBeLessThan(limit);
  });

  it('holds for a full room of 12', { timeout: 30000 }, async () => {
    const apart = spread(await starts(77, 12, { latency: [10, 100], jitter: 30 }));
    console.log(`[countdown] 12 riders, 30 ms jitter: ${apart.toFixed(1)} ms`);
    expect(apart).toBeLessThan(20);
  });

  it('never jumps during the race, however much the estimate improves', { timeout: 30000 }, async () => {
    const world = createWorld(9), party = createParty(world, { latency: [40, 100], jitter: 120, skew: 40 });
    const a = party.person('A'), b = party.person('B');
    await party.join(world, [a, b]);
    a.mp.startRace();
    frames(world, a.env, (now) => a.mp.sendState(weave(now - a.mp.race.startAt)));
    let last = NaN, lastNow = 0, worst = 0;
    frames(world, b.env, (now) => {
      if (b.mp.race.phase !== 'racing') return;
      const clock = now - b.mp.race.startAt;
      b.mp.sendState(weave(clock));
      if (!Number.isNaN(last)) worst = Math.max(worst, Math.abs(clock - last - (now - lastNow)) / (now - lastNow));
      last = clock; lastNow = now;
    });
    await world.run(35000);
    expect(worst).toBeLessThan(0.05);                     // the race clock never runs more than a few percent off between two frames
  });
});
