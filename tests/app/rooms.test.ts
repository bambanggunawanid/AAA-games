/** Whole games of three players in one room (party.ts), every one with a clock of its own, when a phone falls asleep for a moment or a line is late. A ride takes a clock that jumps back for a new start, so the time of
 *  a race must never go back: once, a nap of two seconds of the host's phone threw everybody else from the middle of the race back to the start. */
import { AsyncLocalStorage } from 'node:async_hooks';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { RiderFlags } from '../../src/net/types.ts';
const w0 = vi.hoisted(() => ({ als: null as any, lag: new Map<string, number>(), frozen: new Map<string, number>() }));
vi.mock('../../src/net/env.ts', () => {
  const now = (id: string) => w0.frozen.get(id) ?? performance.now() - (w0.lag.get(id) ?? 0), bound = (id: string) => ({
    now: () => now(id), random: Math.random,
    after(ms: number, fn: () => void) { let t: any; const go = () => { if (w0.frozen.has(id)) t = setTimeout(go, 20); else w0.als.run(id, fn); }; t = setTimeout(go, ms); return () => clearTimeout(t); },
    every(ms: number, fn: () => void) { const t = setInterval(() => { if (!w0.frozen.has(id)) w0.als.run(id, fn); }, ms); return () => clearInterval(t); },
  }), all = new Map<string, any>();
  return { get browserEnv() { const id = w0.als?.getStore() ?? ''; if (!all.has(id)) all.set(id, bound(id)); return all.get(id); } };
});
import { type Player, globals, party, track } from './party.ts';
const by = <T,>(n: string, fn: () => T): T => w0.als.run(n, fn), rider = (p: Player) => p.game.state.ride.rider;
beforeAll(() => { w0.als = new AsyncLocalStorage(); globals(); }); afterAll(() => { vi.useRealTimers(); });
/** Ada has opened the room, Bert and Cleo have joined, and they have been riding for a minute. */
async function room() {
  w0.lag.clear(); w0.frozen.clear(); const late = { ms: 0 }, w = await party(), as = <T,>(n: string, fn: () => T): T => w0.als.run(n, fn), clock = (n: string) => performance.now() - (w0.lag.get(n) ?? 0);
  // what Bert hears goes through a queue: `late.ms` on top of the way, never out of order
  const plain = w.hub.transport.bind(w.hub); let made = 0; (w.hub as any).transport = (env: any) => { const t: any = plain(env); if (++made !== 2) return t; return { ...t, plug: t.plug, async open(r: string) { const l: any = await t.open(r), seen = new Map(l.peers()), fns = new Set<any>(); let due = 0; l.onPeers((c: any) => { const news = [...c.joined, ...c.updated].map((id: string) => [id, l.peers().get(id)] as const); due = Math.max(due, performance.now() + late.ms); setTimeout(() => { for (const [id, p] of news) if (p) seen.set(id, p); for (const id of c.left) seen.delete(id); as('Bert', () => { for (const f of fns) f(c); }); }, due - performance.now()); }); return { ...l, peers: () => seen, onPeers: (f: any) => { fns.add(f); return () => fns.delete(f); }, connected: l.connected, onConnection: l.onConnection }; } }; };
  const make = (n: string) => as(n, () => { const p = w.player(n), f = p.frame, step = p.game.step; p.game.step = (_: number, dt: number) => step(clock(n), dt); p.frame = () => { if (!w0.frozen.has(n)) as(n, f); }; return p; });
  const all: Player[] = ['Ada', 'Bert', 'Cleo'].map(make), [a, b, c] = all; await w.run(0.5); as('Ada', () => a.game.actions.createRoom(0, true, 0)); await w.run(1.5); for (const p of [b, c]) as(p.name, () => p.game.actions.joinRoom(a.game.state.net.room)); await w.run(2); expect(a.game.state.net.isHost).toBe(true); expect(a.game.state.net.players.size).toBe(3); as('Ada', () => a.game.actions.start()); await w.run(60);
  return { w, all, late, sleep(n: string) { w0.frozen.set(n, clock(n)); }, wake(n: string) { w0.lag.set(n, performance.now() - w0.frozen.get(n)!); w0.frozen.delete(n); } };
}

describe('a race in a room', () => {
  /** Goes on for some seconds and says how far anybody has been thrown back, in metres, and how far the clock of a race has ever gone back, in ms. After a fall one is put back by up to `FALL` metres. */
  const FALL = 80, watch = async (r: Awaited<ReturnType<typeof room>>, seconds: number) => {
    const most = r.all.map(p => [rider(p).s, p.game.state.clock]), back = [0, 0]; await r.w.run(seconds, () => { r.all.forEach((p, i) => { if (w0.frozen.has(p.name)) return; for (const [k, v] of [rider(p).s, p.game.state.clock].entries()) { back[k] = Math.max(back[k], most[i][k] - v); most[i][k] = Math.max(most[i][k], v); } }); }); return back;
  };
  it.each([2, 4.5])('goes on for everybody when the phone of the host sleeps for %f s', async nap => {
    const r = await room(), points = r.all.map(p => rider(p).score); r.sleep('Ada'); await r.w.run(nap); r.wake('Ada'); const [metres, ms] = await watch(r, 9); expect(metres).toBeLessThan(FALL); expect(ms).toBeLessThan(1); r.all.forEach((p, i) => { expect(rider(p).s).toBeGreaterThan(800); expect(rider(p).score).toBeGreaterThanOrEqual(points[i]); });
    const clocks = r.all.map(p => p.game.state.clock); await r.w.run(nap * 10); const later = r.all.map(p => p.game.state.clock); expect(Math.max(...later) - Math.min(...later)).toBeLessThan(100); expect(Math.min(...clocks)).toBeGreaterThan(60000);                                        // and in the end all clocks agree again
  }, 90000);
  it('goes on for everybody when that phone sleeps for half a minute, and the server in it as well, so that nobody hears anything', async () => {
    const r = await room(), points = r.all.map(p => rider(p).score), [, b, c] = r.all; r.sleep('Ada'); await r.w.run(7); for (const p of [b, c]) by(p.name, () => p.line.plug(false)); await r.w.run(23); r.wake('Ada'); for (const p of [b, c]) by(p.name, () => p.line.plug(true));
    const [metres, ms] = await watch(r, 12); expect(metres).toBeLessThan(FALL); expect(ms).toBeLessThan(1); r.all.forEach((p, i) => { expect(p.model.screen).toBe('ride'); expect(rider(p).s).toBeGreaterThan(800); expect(rider(p).score).toBeGreaterThanOrEqual(points[i]); });
  }, 90000);
  it.each([[1.6, 2.5], [3, 2.5]])('goes on for a guest who hears everything %f s late for %f s', async (lag, spell) => { const r = await room(); r.late.ms = lag * 1000; const a = await watch(r, spell); r.late.ms = 0; const b = await watch(r, 9); expect(Math.max(a[0], b[0])).toBeLessThan(FALL); expect(Math.max(a[1], b[1])).toBeLessThan(1); expect(rider(r.all[1]).s).toBeGreaterThan(800); }, 90000);
  it('leaves everybody the time of the finish, whatever phone sleeps afterwards', async () => {
    const r = await room(), b = r.all[1]; by('Bert', () => { b.game.state.ride.put(track.finish - 40, 0, 16); }); await r.w.run(5); const time = b.game.state.ride.finished; expect(time).toBeGreaterThan(55000);
    r.sleep('Ada'); await r.w.run(2); r.wake('Ada'); await r.w.run(6); expect(b.game.state.ride.finished).toBe(time); for (const p of [r.all[0], r.all[2]]) by(p.name, () => { p.game.state.ride.put(track.finish - 40, 0, 16); }); await r.w.run(14);
    for (const p of [r.all[0], b]) { expect(p.model.screen).toBe('results'); const rows = p.model.results!.rows; expect(rows[0].name).toBe('Bert'); expect(rows[0].timeMs! / 1000).toBeCloseTo(time / 1000, 1); }
  }, 90000);
  it('keeps the rivals out of reach of a changed client where skills and rockets are off', async () => {
    const w = await party(), a = w.player('Ada'), b = w.player('Bert'); await w.run(0.5); a.game.actions.createRoom(0, true, 0); await w.run(1.5); b.game.actions.joinRoom(a.game.state.net.room); await w.run(2); a.game.actions.raceSettings({ skills: false, rockets: false }); await w.run(1); a.game.actions.start(); await w.run(20);
    const s = a.game.state.ride, was = s.bots.map((q: any) => q.state.s); expect(s.bots.length).toBeGreaterThan(1); for (let i = 0; i < 3; i++) { for (let bot = 0; bot < 3; bot++) b.game.state.net.knock({ bot, t: Math.round(b.game.state.clock), hits: 1 }); await w.run(1.7); for (const q of s.bots) expect(q.state.flags & RiderFlags.Struck).toBe(0); }
    s.bots.forEach((q: any, i: number) => { expect(q.state.s - was[i]).toBeGreaterThan(50); });
  }, 60000);
});
