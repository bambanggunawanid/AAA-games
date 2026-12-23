/** Small parts shared by the transports. */
import type { NetEnv } from './env.ts';
import type { Link, OpenRoom, Transport } from './types.ts';

/** What our own links can tell beyond the contract.  The room logic works without either. */
export interface NetLink extends Link {
  latency?(): number;                                   // ms round trip to the relay, -1 unknown
  onEnd?(fn: (reason: string) => void): () => void;     // over for good, with a sentence for the player
  /** Puts this room on the list of open ones, or takes it off. The host repeats it every second. Our own server needs no
   *  telling, it reads the presence of the host. */
  announce?(room: Announcement | null): void;
}
export type Announcement = OpenRoom & { v: number };    // v: protocol version, others cannot join
export interface NetTransport extends Transport {
  /** Rooms that let everybody in, as others describe them: not to be trusted, see cleanOpenRooms. */
  rooms?(): Promise<unknown>;
}

export type PeerChange = { joined: string[]; left: string[]; updated: string[] };
export type Presence = Record<string, unknown>;

export const SEND_GAP = 33;                              // ms between two sends of one client, about 30 a second

export function signal<T>() {
  const fns = new Set<(v: T) => void>();
  return {
    on(fn: (v: T) => void): () => void { const own = (v: T) => fn(v); fns.add(own); return () => { fns.delete(own); }; },
    emit(v: T): void { for (const fn of [...fns]) fn(v); },
  };
}

/** Runs `fn` at once, but at most once per `gap` ms: calls in between are folded into one at the end of the gap. */
export function throttle(env: NetEnv, gap: number, fn: () => void) {
  let last = -Infinity, cancel: (() => void) | null = null;
  const run = () => { cancel = null; last = env.now(); fn(); };
  return {
    call(): void {
      if (cancel) return;
      const wait = last + gap - env.now();
      if (wait <= 0) run(); else cancel = env.after(wait, run);
    },
    stop(): void { cancel?.(); cancel = null; },
  };
}

const LETTERS = 'abcdefghijkmnpqrstuvwxyz23456789';
export const randomId = (env: NetEnv, length = 8): string =>
  Array.from({ length }, () => LETTERS[Math.floor(env.random() * LETTERS.length)]).join('');
