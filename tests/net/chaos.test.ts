import { describe, expect, it } from 'vitest';
import { createParty, createWorld, frames, weave, type Person } from './sim.ts';

/** People come, go, lose their line, press buttons, all at random.  Whenever things have been quiet for a while,
 *  everybody has to agree on everything again. */
async function evening(seed: number, steps: number): Promise<number> {
  const world = createWorld(seed), party = createParty(world, { latency: [5, 100], jitter: 40, loss: 0.05, skew: 6 }), { random } = world;
  const pick = <T,>(list: T[]) => list[Math.floor(random() * list.length)];
  const here: Person[] = [], cut = new Map<Person, number>();
  let count = 0, races = 0;
  const come = async () => {
    const p = party.person(`P${++count}`);
    here.push(p);
    frames(world, p.env, (now) => { if (p.mp.status !== 'offline' && p.mp.race.phase !== 'lobby') p.mp.sendState(weave(now - p.mp.race.startAt)); }, 30);
    await party.join(world, [p], 'test', 300 + random() * 400);
  };
  await come(); await come(); await come();
  for (let step = 0; step < steps; step++) {
    for (let k = 1 + Math.floor(random() * 3); k > 0; k--) {
      const act = random(), p = pick(here), host = here.find((q) => q.mp.isHost);
      if (act < 0.2 && here.length < 8) await come();
      else if (act < 0.35 && here.length > 2) { here.splice(here.indexOf(p), 1); cut.delete(p); await p.mp.leave(); }
      else if (act < 0.55 && p.mp.status === 'online') { p.line.plug(false); cut.set(p, world.time); }
      else if (act < 0.7) { host?.mp.startRace(); races++; }
      else if (act < 0.8) host?.mp.backToLobby();
      else if (act < 0.9) p.mp.finish(p.env.now() - p.mp.race.startAt);
      else p.mp.setReady(random() < 0.5);
      await world.run(random() * 3000);
    }
    for (const p of cut.keys()) p.line.plug(true);
    cut.clear();
    await world.run(9000);
    const why = `seed ${seed}, step ${step}, ${Math.round(world.time)} ms`, [first] = here;
    const facts = (p: Person) => {
      const { phase, id, seed: s, settings, entrants } = p.mp.race;
      return { status: p.mp.status, players: [...p.mp.players.values()].map((v) => [v.id, v.name, v.status, v.isHost, v.finishMs]), phase, id, s, settings, entrants };
    };
    expect(here.filter((p) => p.mp.isHost).length, why).toBe(1);
    expect([...first.mp.players.keys()].sort(), why).toEqual(here.map((p) => p.mp.selfId).sort());
    for (const p of here) expect(facts(p), `${why}, ${p.name} against ${first.name}`).toEqual(facts(first));
    if (first.mp.race.phase === 'racing') {
      const zero = here.map((p) => world.time - (p.env.now() - p.mp.race.startAt));
      expect(Math.max(...zero) - Math.min(...zero), why).toBeLessThan(25);
    }
  }
  for (const p of here) await p.mp.leave();
  return races;
}

describe('a long evening', () => {
  it('with people coming and going never leaves them disagreeing', { timeout: 60000 }, async () => {
    let races = 0;
    for (let seed = 1; seed <= 12; seed++) races += await evening(seed, 12);
    expect(races).toBeGreaterThan(20);
  });
});
