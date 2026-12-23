/** Stand-in for the `room` capability of a hosted page, with the habits its documentation describes: patches merge field
 *  by field and null takes a field away, lists and unchanged peers keep their identity, handlers run on frames and never
 *  in a hidden tab, the others show up one by one after joining, and a room that ends tells each listener once.
 *  All pages also share the base room, whose peers show up one by one after a page starts to listen or to speak. */
import type { RoomCapability } from '../../src/net/transport-artifact.ts';
import type { World } from './sim.ts';

type Presence = Record<string, unknown>;
interface Peer { peer: string; by: null; isMe: boolean; sameTab: boolean; kind: 'viewer' | 'agent'; guest: boolean; presence: Readonly<Presence>; updatedAt: number }
interface Listener { fn: (arg: never) => void; error?: (e: { code: string; message: string }) => void }
interface Seat {
  id: string; name: string; mine: Presence; seen: Map<string, Peer>; list: readonly Peer[] | null;
  on: boolean; hidden: boolean; over: string; framed: boolean; queued: boolean; onPeers: Set<Listener>; onConnection: Set<Listener>;
}

export interface SiteTab {
  room: RoomCapability;
  presence(): Presence;                                  // what this page has told the site, merged
  hide(on: boolean): void;
  drop(ms: number): void;                                // the site loses its connection for a while
  end(code: string): void;                               // the site gives up on the room
  refuse: string;                                        // next joins are rejected with this code, '' for none
  joins: number;
  froze: boolean;                                        // the page no longer gets a word out, but the site has not noticed
  close(): void;                                         // the page is closed
  base(): Presence;                                      // what it says in the room that everybody on the page shares
}

const fail = (code: string) => Promise.reject({ code, message: code });

export function createSite(world: World, o: { answer?: [number, number]; travel?: [number, number] } = {}) {
  const clock = world.machine(0), rooms = new Map<string, Set<Seat>>();
  const [a0, a1] = o.answer ?? [100, 1200], [t0, t1] = o.travel ?? [20, 80];
  const some = (lo: number, hi: number) => lo + world.random() * (hi - lo);
  const later = (ms: number) => new Promise<void>((done) => { clock.after(ms, done); });
  interface Base { said: Presence; seen: Set<string>; patches: number }
  const lobby = new Map<string, Base>();
  let count = 0;

  function touch(s: Seat): void {
    s.list = null;
    if (s.framed || s.hidden) return;
    s.framed = true;
    clock.after(16, () => { s.framed = false; if (!s.hidden && !s.over) for (const l of [...s.onPeers]) l.fn({ peers: list(s) } as never); });
  }
  const list = (s: Seat): readonly Peer[] => s.list ??= Object.freeze([...s.seen.values()]);
  function show(from: Seat, to: Seat, kind: Peer['kind'] = 'viewer'): void {
    if (to.over || (!to.on && to !== from) || !rooms.get(from.name)?.has(from)) return;
    to.seen.set(from.id, Object.freeze({
      peer: from.id, by: null, isMe: from === to, sameTab: from === to, kind, guest: false, presence: Object.freeze(structuredClone(from.mine)), updatedAt: clock.now(),
    }));
    touch(to);
  }
  const others = (s: Seat) => [...rooms.get(s.name) ?? []].filter((n) => n !== s);
  function relay(s: Seat): void {
    if (s.queued) return;
    s.queued = true;
    clock.after(33, () => {
      s.queued = false;
      if (s.on && !s.over) for (const to of others(s)) clock.after(some(t0, t1), () => { if (to.seen.has(s.id)) show(s, to); });
    });
  }
  function remove(s: Seat): void {
    rooms.get(s.name)?.delete(s);
    for (const to of rooms.get(s.name) ?? []) if (to.seen.delete(s.id)) touch(to);
  }

  return {
    /** Something else that sits in the room, such as a helper of the site. */
    agent(name: string): void {
      const s: Seat = { id: 'helper', name, mine: { v: 1, t: 1 }, seen: new Map(), list: null, on: true, hidden: true, over: '', framed: false, queued: false, onPeers: new Set(), onConnection: new Set() };
      rooms.set(name, (rooms.get(name) ?? new Set()).add(s));
      for (const to of others(s)) show(s, to, 'agent');
    },
    tab(): SiteTab {
      const id = `tab-${++count}`;
      const mine: Base = { said: {}, seen: new Set(), patches: 0 };
      lobby.set(id, mine);
      const meet = () => { for (const [k, b] of lobby) { clock.after(some(a0, a1), () => mine.seen.add(k)); clock.after(some(t0, t1), () => b.seen.add(id)); } };
      let seat: Seat | null = null, pending: ReturnType<RoomCapability['join']> | null = null;
      const tab: SiteTab = {
        refuse: '', joins: 0,
        presence: () => seat?.mine ?? {},
        hide(on) { if (seat) { seat.hidden = on; if (!on) touch(seat); } },
        drop(ms) {
          const s = seat!;
          const set = (on: boolean) => { s.on = on; for (const l of [...s.onConnection]) l.fn(on as never); };
          set(false);
          clock.after(ms, () => { if (s.over) return; set(true); for (const n of others(s)) { show(n, s); show(s, n); } });
        },
        end(code) {
          const s = seat!, all = [...s.onPeers, ...s.onConnection];
          remove(s); s.over = code; s.on = false; seat = pending = null;
          s.seen = new Map([...s.seen].filter(([k]) => k === s.id)); s.list = null; s.onPeers.clear(); s.onConnection.clear();
          for (const l of all) l.error?.({ code, message: code });
        },
        froze: false,
        close() { if (seat) remove(seat); lobby.delete(id); for (const b of lobby.values()) b.seen.delete(id); },
        base: () => mine.said,
        room: {
          async presence(patch: Presence) {
            if (tab.froze) return;
            const next = Object.fromEntries(Object.entries({ ...mine.said, ...patch }).filter(([, v]) => v !== null));
            mine.said = JSON.parse(JSON.stringify(next)); mine.patches++; meet();
          },
          peers: () => [...mine.seen].filter((k) => lobby.has(k)).map((k) => ({ peer: k, by: null, isMe: k === id, sameTab: k === id, kind: 'viewer' as const, guest: false, presence: lobby.get(k)!.said, updatedAt: 0 })),
          onPeers() { meet(); return () => {}; },
          async join(name) {
            tab.joins++;
            if (!/^[a-z0-9][a-z0-9_.-]{0,47}$/.test(name)) return fail('invalid_argument');
            if (tab.refuse) { await later(50); return fail(tab.refuse); }
            if (pending) return pending;
            return pending = (async () => {
              await later(some(40, 120));
              const s: Seat = seat = { id, name, mine: {}, seen: new Map(), list: Object.freeze([]), on: true, hidden: false, over: '', framed: false, queued: false, onPeers: new Set(), onConnection: new Set() };
              rooms.set(name, (rooms.get(name) ?? new Set()).add(s));
              clock.after(30, () => show(s, s));
              for (const n of others(s)) { clock.after(some(a0, a1), () => show(n, s)); clock.after(some(t0, t1), () => show(s, n)); }
              const listen = (set: Set<Listener>, fn: Listener['fn'], error: Listener['error'], first: () => void) => {
                const l = { fn, error };
                set.add(l); clock.after(1, () => { if (set.has(l)) first(); });
                return () => { set.delete(l); };
              };
              return Object.freeze({
                presence(patch: Presence) {
                  if (s.over) return fail(s.over);
                  const next = Object.fromEntries(Object.entries({ ...s.mine, ...patch }).filter(([, v]) => v !== null));
                  if (new TextEncoder().encode(JSON.stringify(next)).length > 4096) return fail('invalid_argument');
                  s.mine = structuredClone(next); show(s, s); relay(s);
                  return Promise.resolve();
                },
                peers: () => list(s),
                onPeers: (fn: Listener['fn'], error?: Listener['error']) => listen(s.onPeers, fn, error, () => touch(s)),
                connected: () => s.on,
                onConnection: (fn: Listener['fn'], error?: Listener['error']) => listen(s.onConnection, fn, error, () => fn(s.on as never)),
                async leave() { if (s.over) return; s.over = 'invalid_argument'; remove(s); if (seat === s) seat = pending = null; },
              });
            })();
          },
        },
      };
      return tab;
    },
  };
}
