/** Rooms without a server: between tabs of one browser over BroadcastChannel, and inside one page for tests. */
import { browserEnv, type NetEnv } from './env.ts';
import { SEND_GAP, randomId, signal, throttle, type Announcement, type NetLink, type NetTransport, type PeerChange, type Presence } from './link.ts';
import type { Transport } from './types.ts';

/* ---------- tabs ---------- */

const LOBBY = 'duskline~open', PATIENCE = 150;           // no room code has a ~ in it
const ASK = 3000;                                        // ms of silence before asking a tab whether it is still there

type TabMessage = { t: 'hi' | 'set' | 'ask' | 'bye'; id: string; p?: Presence };

export function createTabTransport(o: { env?: NetEnv } = {}): NetTransport {
  const env = o.env ?? browserEnv;
  return {
    kind: 'local',
    /** Asks all tabs: whoever hosts an open room answers, and a tab that is gone does not. */
    async rooms() {
      if (typeof BroadcastChannel !== 'function') return [];
      const channel = new BroadcastChannel(LOBBY), found: unknown[] = [];
      channel.onmessage = ({ data }: MessageEvent) => { if (data?.t === 'here' && found.length < 200) found.push(data.o); };
      channel.postMessage({ t: 'who' });
      await new Promise<void>((done) => env.after(PATIENCE, done));
      channel.close();
      return found;
    },
    async open(room) {
      if (typeof BroadcastChannel !== 'function') throw new Error('This browser cannot connect its tabs. Play on your own or start the game server.');
      const channel = new BroadcastChannel(`duskline-${room}`), selfId = randomId(env);
      const peers = new Map<string, Presence>(), heard = new Map<string, { at: number; asked: number }>();
      const changed = signal<PeerChange>(), connection = signal<boolean>();
      let mine: Presence = {}, open = true;
      const post = (t: TabMessage['t'], p?: Presence) => { if (open) channel.postMessage({ t, id: selfId, p } satisfies TabMessage); };
      const send = throttle(env, SEND_GAP, () => post('set', mine));
      const drop = (id: string) => { heard.delete(id); if (peers.delete(id)) changed.emit({ joined: [], left: [id], updated: [] }); };
      const bye = () => post('bye');
      let offer: Announcement | null = null, lobby: BroadcastChannel | null = null;
      function announce(next: Announcement | null): void {
        offer = open ? next : null;
        if (!offer) { lobby?.close(); lobby = null; return; }
        if (lobby) return;
        const l = lobby = new BroadcastChannel(LOBBY);
        l.onmessage = ({ data }: MessageEvent) => { if (data?.t === 'who' && offer) l.postMessage({ t: 'here', o: offer }); };
      }

      channel.onmessage = ({ data }: MessageEvent<TabMessage>) => {
        const id = data?.id;
        if (typeof id !== 'string' || id === selfId) return;
        if (data.t === 'bye') return drop(id);
        heard.set(id, { at: env.now(), asked: 0 });
        // Answers come from the message handler, so tabs in the background, whose timers sleep, answer too.
        if (data.t === 'hi' || data.t === 'ask') post('set', mine);
        if (data.t === 'ask' || typeof data.p !== 'object' || data.p === null) return;
        const known = peers.has(id);
        peers.set(id, data.p);
        changed.emit({ joined: known ? [] : [id], left: [], updated: known ? [id] : [] });
      };
      if (typeof addEventListener === 'function') addEventListener('pagehide', bye);
      post('hi', mine);
      await new Promise<void>((done) => env.after(200, done));        // the others answer within a few ms

      const link: NetLink = {
        selfId,
        set(presence) {
          mine = presence; send.call();
          const now = env.now();
          let ask = false;
          for (const [id, h] of heard) {
            if (now - h.at < ASK) continue;
            if (!h.asked) { h.asked = now; ask = true; } else if (now - h.asked > ASK) drop(id);
          }
          if (ask) post('ask');
        },
        peers: () => peers,
        onPeers: changed.on,
        connected: () => open,
        onConnection: connection.on,
        announce,
        async close() {
          if (!open) return;
          announce(null); send.stop(); bye();
          open = false; peers.clear();
          if (typeof removeEventListener === 'function') removeEventListener('pagehide', bye);
          channel.close();
        },
      };
      return link;
    },
  };
}

/* ---------- one page, for tests ---------- */

export interface HubOptions {
  env: NetEnv;                                           // the hub's own clock
  latency?: number | [number, number];                   // ms one way between a client and the hub, or a range to draw from
  jitter?: number;                                       // up to this many ms on top, new for every message and leg
  loss?: number;                                         // 0..1 share of updates that never arrive
  skew?: number;                                         // a client's way up takes up to this many ms longer or shorter than its way down
}
export interface HubClient extends Transport {
  readonly latency: number;
  /** Cuts or restores the connection of this client, as a network failure would. */
  plug(on: boolean): void;
}

/** A relay with the habits of a real one: the newest presence wins, stale ones are dropped, a lost update is made
 *  good by the next one or by a repeat a little later, and people who are cut off stay listed for `hold` ms. */
export function createMemoryHub(o: HubOptions) {
  const { env, jitter = 0, loss = 0 } = o, hold = 20000;
  type Member = {
    id: string; room: string; latency: number; tilt: number; up: boolean; wired: boolean; gone: () => void;
    p: Presence; sent: number; seq: number;              // latest presence at the hub, number of the last one sent and of that one
    peers: Map<string, Presence>; seen: Map<string, number>;
    changed: ReturnType<typeof signal<PeerChange>>; connection: ReturnType<typeof signal<boolean>>;
  };
  const members = new Set<Member>();
  const trip = (m: Member, up: boolean) => m.latency + (up ? m.tilt / 2 : -m.tilt / 2) + env.random() * jitter;
  const near = (m: Member) => [...members].filter((n) => n !== m && n.room === m.room);

  function deliver(from: Member, to: Member): void {
    const seq = from.seq, p = from.p;
    env.after(Math.max(0, trip(to, false)), () => {
      if (!members.has(to) || !to.up || !members.has(from) || (to.seen.get(from.id) ?? -1) >= seq) return;
      const known = to.peers.has(from.id);
      to.seen.set(from.id, seq); to.peers.set(from.id, p);
      to.changed.emit({ joined: known ? [] : [from.id], left: [], updated: known ? [from.id] : [] });
    });
  }
  function relay(from: Member): void {
    const seq = from.seq;
    for (const to of near(from)) {
      if (env.random() >= loss) deliver(from, to);
      else env.after(250, () => { if (from.seq === seq) deliver(from, to); });
    }
  }
  /** The room as the hub has it when the call comes in, told to the member one trip later. */
  async function enter(m: Member): Promise<Map<string, Presence>> {
    const travel = (up: boolean) => new Promise<void>((done) => { env.after(Math.max(0, trip(m, up)), done); });
    await travel(true);
    const all = near(m).map((n) => ({ id: n.id, p: n.p, seq: n.seq }));
    members.add(m); m.seen.clear();
    await travel(false);
    const peers = new Map(all.map((n) => [n.id, n.p]));
    for (const n of all) if ((m.seen.get(n.id) ?? -1) < n.seq) m.seen.set(n.id, n.seq); else peers.set(n.id, m.peers.get(n.id)!);
    return peers;
  }
  function remove(m: Member): void {
    if (!members.delete(m)) return;
    for (const to of near(m)) env.after(Math.max(0, trip(to, false)), () => { if (to.peers.delete(m.id)) to.changed.emit({ joined: [], left: [m.id], updated: [] }); });
  }

  return {
    members: () => members.size,
    /** A way in for one client with its own clock and its own distance from the hub. */
    transport(own: NetEnv = env): HubClient {
      const l = o.latency ?? 0, latency = typeof l === 'number' ? l : l[0] + env.random() * (l[1] - l[0]);
      const tilt = (env.random() * 2 - 1) * (o.skew ?? 0);
      let member: Member | null = null;
      return {
        kind: 'local', latency,
        plug(on) {
          const m = member;
          if (!m || m.wired === on) return;
          m.wired = on; m.gone();
          if (!on) { m.up = false; m.gone = env.after(hold, () => { remove(m); }); m.connection.emit(false); return; }
          void enter(m).then((all) => {
            if (!m.wired || !members.has(m)) return;
            const ids = [...all.keys()], had = new Set(m.peers.keys());
            m.up = true; m.peers = all; m.seq = ++m.sent;
            m.connection.emit(true);
            m.changed.emit({ joined: ids.filter((id) => !had.has(id)), left: [...had].filter((id) => !all.has(id)), updated: ids.filter((id) => had.has(id)) });
            relay(m);
          });
        },
        async open(room) {
          const m: Member = member = {
            id: randomId(env), room, latency, tilt, up: true, wired: true, gone: () => {}, p: {}, sent: 0, seq: 0,
            peers: new Map(), seen: new Map(), changed: signal(), connection: signal(),
          };
          m.peers = await enter(m); relay(m);
          const send = throttle(own, SEND_GAP, () => {
            const p = structuredClone(latest), n = ++m.sent;
            env.after(Math.max(0, trip(m, true)), () => { if (m.up && members.has(m) && n > m.seq) { m.p = p; m.seq = n; relay(m); } });
          });
          let latest: Presence = {};
          const link: NetLink = {
            selfId: m.id,
            set(presence) { latest = presence; if (m.up) send.call(); },
            peers: () => m.peers,
            onPeers: m.changed.on,
            connected: () => m.up,
            onConnection: m.connection.on,
            async close() { send.stop(); remove(m); },
          };
          return link;
        },
      };
    },
  };
}
