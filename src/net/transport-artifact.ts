/** Rooms of a hosted page: the site around it offers a `room` capability with exactly the presence this layer needs.
 *  Only named rooms and presence are used, no topics, so nothing has to be opened up when the page is published. */
import { browserEnv, type NetEnv } from './env.ts';
import { signal, type NetLink, type PeerChange, type Presence } from './link.ts';
import type { Transport } from './types.ts';

/* The part of the capability used here. */
interface RoomPeer { readonly peer: string; readonly sameTab: boolean; readonly kind: string; readonly presence: Readonly<Presence> }
type OnError = (e: { code: string }) => void;
interface NamedRoom {
  presence(patch: Presence): Promise<void>;
  peers(): readonly RoomPeer[];
  onPeers(handler: () => void, onError?: OnError): () => void;
  connected(): boolean;
  onConnection(handler: (on: boolean) => void, onError?: OnError): () => void;
  leave(): Promise<void>;
}
export interface RoomCapability { join(name: string): Promise<NamedRoom> }
type Host = { use(name: string): Promise<unknown> };

const FLICKER = 2000;                                    // the platform refreshes its connection now and then, shorter gaps mean nothing
const FINAL = ['not_permitted', 'revoked', 'not_granted', 'capability_disabled', 'capability_removed', 'transform_error'];
export const NO_ROOMS = 'Playing together is not available in this view. Sign in and open the page again to ride with friends.';
const BUSY = 'The room did not open. Try again in a moment.';

const host = (): Host | undefined => {
  const h = (globalThis as { claude?: Host }).claude;
  return typeof h?.use === 'function' ? h : undefined;
};
export const isHosted = (): boolean => host() !== undefined;

let asked: Promise<RoomCapability | null> | null = null;
/** The capability, or null when this viewer cannot have it. The site may take a minute to say so, hence the patience. */
export function roomCapability(patience = 8000): Promise<RoomCapability | null> {
  const h = host();
  if (!h) return Promise.resolve(null);
  asked ??= h.use('room').then((r) => (r as RoomCapability | null) ?? null, () => null);
  return Promise.race([asked, new Promise<null>((done) => { setTimeout(done, patience, null); })]);
}

/* Joining a room twice gives the same room, and leaving it once ends both. So only the latest user of a name may leave
 * it, or somebody who presses "leave" and "join" in a hurry would be thrown out by the first attempt's clean-up. */
const users = new WeakMap<RoomCapability, Map<string, symbol>>();

export function createArtifactTransport(o: { env?: NetEnv; room?: RoomCapability } = {}): Transport {
  const env = o.env ?? browserEnv, pause = (ms: number) => new Promise<void>((done) => { env.after(ms, done); });
  return {
    kind: 'artifact',
    async open(code) {
      const cap = o.room ?? await roomCapability();
      if (!cap) throw new Error(NO_ROOMS);
      const name = `dk-${code}`, ticket = Symbol(name), names = users.get(cap) ?? new Map<string, symbol>();
      users.set(cap, names.set(name, ticket));
      const leave = async () => { if (names.get(name) === ticket) { names.delete(name); await room.leave().catch(() => {}); } };
      let room: NamedRoom;
      for (const begun = env.now();;) {
        try { room = await cap.join(name); break; } catch (e) {
          if (FINAL.includes((e as { code: string })?.code)) throw new Error(NO_ROOMS);
          if (env.now() - begun > 5000) throw new Error(BUSY);
          await pause(400 + 400 * env.random());         // right after the page has loaded the site may not be ready yet
        }
      }

      // The others answer one by one during the first second or two, and until then this looks like an empty room.
      const own = () => room.peers().find((p) => p.sameTab)?.peer, from = env.now();
      for (let size = 0, grew = from, now = from; now - from < 4000 && !(own() && (size > 1 ? now - grew >= 600 : now - from >= 2200));) {
        await pause(50);
        now = env.now();                                 // counting the pauses would not do: a hidden tab gets one a second
        if (room.peers().length !== size) { size = room.peers().length; grew = now; }
      }
      const selfId = own();
      if (!selfId) { void leave(); throw new Error(BUSY); }

      const changed = signal<PeerChange>(), connection = signal<boolean>(), ended = signal<string>();
      const peers = new Map<string, Presence>();
      let snapshot: readonly RoomPeer[] | null = null, mine: Presence = {}, up = true, open = true;
      let cancelDoubt = () => {}, stops: (() => void)[] = [];

      function scan(): void {
        const all = room.peers();
        if (!open || all === snapshot) return;
        snapshot = all;
        const joined: string[] = [], updated: string[] = [], seen = new Set<string>();
        for (const p of all) {
          if (p.sameTab || p.kind === 'agent') continue;
          seen.add(p.peer);
          if (!peers.has(p.peer)) joined.push(p.peer); else if (peers.get(p.peer) !== p.presence) updated.push(p.peer);
          peers.set(p.peer, p.presence);
        }
        const left = [...peers.keys()].filter((id) => !seen.has(id) && peers.delete(id));
        if (joined.length + updated.length + left.length) changed.emit({ joined, left, updated });
      }

      function online(on: boolean): void {
        cancelDoubt();
        if (on === up) return;
        const settle = () => { up = on; connection.emit(on); if (on) scan(); };
        if (on) settle(); else cancelDoubt = env.after(FLICKER, settle);
      }

      /** This room ended under us. The platform only does that when it could not bring us back by itself. */
      async function reenter(e: { code: string }): Promise<void> {
        for (const stop of stops.splice(0)) stop();
        if (!open) return;
        online(false);
        for (let wait = 500, code = e.code; open; wait = Math.min(8000, wait * 2)) {
          if (FINAL.includes(code)) { open = false; cancelDoubt(); ended.emit('This view was disconnected from the room.'); return; }
          await pause(wait * (0.5 + env.random() / 2));
          try { room = await cap!.join(name); break; } catch (err) { code = (err as { code: string })?.code; }
        }
        if (!open) return void leave();
        snapshot = null; say(mine, {}); listen(); online(room.connected());
      }
      function listen(): void {
        let first = true;
        const lost: OnError = (e) => { if (first) { first = false; void reenter(e); } };        // every listener hears it, once is enough
        stops = [room.onPeers(scan, lost), room.onConnection(online, lost)];
      }

      /** The platform merges patches field by field, so fields that are gone have to be taken away by name. */
      function say(next: Presence, last: Presence): void {
        const patch: Presence = { ...next };
        for (const k of Object.keys(last)) if (!(k in next)) patch[k] = null;
        room.presence(patch).catch(() => {});             // cut off or refused: the next one carries everything again
      }

      scan(); listen();
      const link: NetLink = {
        selfId,
        set(presence) {
          if (!open) return;
          say(presence, mine); mine = presence;
          scan();                                        // a hidden tab gets no notice of changes, because those come with its frames
        },
        peers: () => peers,
        onPeers: changed.on,
        connected: () => open && up,
        onConnection: connection.on,
        onEnd: ended.on,
        async close() {
          if (!open) return;
          open = false; cancelDoubt();
          for (const stop of stops.splice(0)) stop();
          peers.clear();
          await leave();
        },
      };
      return link;
    },
  };
}
