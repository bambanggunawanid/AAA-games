/** Riding together inside the Android app: in a room on this phone, in one on another phone on the same Wi-Fi or hotspot, or over a server on the internet. Knows where the next room lies,
 *  keeps the list of rooms nearby fresh while somebody looks at it, and says in plain words what is in the way. In a browser there is none of this, see openNative(). */
import { cleanRoomCode, makeRoomCode } from '../net/codes.ts';
import { browserEnv, patiently } from '../net/env.ts';
import type { NetTransport } from '../net/link.ts';
import type { Native, PhoneState } from '../net/native-socket.ts';
import { PROTOCOL, cleanOpenRooms } from '../net/protocol.ts';
import { createServerTransport } from '../net/transport-server.ts';
import type { NearbyModel, NearbyRoom } from '../ui/types.ts';
import { wordFor, type AskTimes } from './times.ts';

export interface Nearby {
  /** For createMultiplayer: opens rooms wherever the player is going. */
  readonly transport: NetTransport;
  readonly model: NearbyModel;
  /** What friends without the app type into their browser, for a room on this phone: '' while it is on no Wi-Fi. null when the room is somewhere else. */
  readonly phone: { address: string } | null;
  /** The address of a server on the internet, '' for the one this build is made for, if there is one. Gives back what is worth remembering: only what a person has typed, as the next build may lead elsewhere. */
  server(address: string): string;
  /** Where the next room is: on another phone, with '' on the server on the internet, with null on this phone, whose server stands when this is done. */
  to(at: string | null, name: string): Promise<void>;
  /** The code of the room on this phone. The same for half a day, so that whoever got lost finds back. */
  code(): string;
  /** What to send to a friend: the page with this room in its address. '' while nobody could reach it. */
  link(room: string): string;
  /** The room is left. The server on this phone goes on for as long as anybody else is in it. */
  leave(): void;
  /** Notes in which room the player is, '' for none, so that a page that starts again by itself finds back. In a browser the address of the page does that. */
  keep(room: string): void;
  back(): { at: string | null; room: string } | null;
  /** Every frame. Looks around while the friends screen is up. */
  step(screen: string, now: number): void;
  look(): void;
  share(text: string): void;
  /** The fastest times of wherever one rides: of the phone with the room, or of the server on the internet. */
  times: AskTimes;
}

const NEAR = /^(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254)(?:\.\d{1,3}){2,3}(?::\d+)?$/;
/** Whether this address only means something in one's own network, where nobody has a certificate. One in brackets (IPv6) cannot be typed, it comes from the app, which goes nowhere else anyway. */
export const isNear = (at: string): boolean => at[0] === '[' || (NEAR.test(at) && at.split(':')[0].split('.').length === 4);

/** Whatever a person types or pastes as the address of a server: a name, a number, a whole link. `room` is the code in the link, if there is one. null: that is no address. */
export function cleanAddress(raw: unknown): { at: string; room: string } | null {
  const text = typeof raw === 'string' ? raw.trim() : '', room = /[?&#](?:room|join|r)=/i.test(text) ? cleanRoomCode(text) : ''; if (!text || text.length > 400 || /\s/.test(text)) return null;
  let u: URL; try { u = new URL(`https://${text.replace(/^(?:https?|wss?):\/\//i, '')}`); } catch { return null; }
  const host = u.hostname.toLowerCase(), number = /^\d+\.\d+\.\d+\.\d+$/.test(host); if (u.username || u.password || !(number || /^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*[a-z0-9]$/.test(host))) return null;
  const near = isNear(host), path = near ? '' : u.pathname.replace(/\/(?:index\.html|ws)?$/, ''), port = u.port || (near ? '8787' : ''); if (!/^(?:\/[\w.~-]+)*$/.test(path)) return null;
  return { at: host + (port && `:${port}`) + path, room };
}

/** A build for a server of one's own knows its address from the start: VITE_SERVER=ride.example.com npm run build. */
const BUILT_FOR = cleanAddress(import.meta.env?.VITE_SERVER)?.at ?? '';

/** ms between two questions to a phone that answers, and to one that does not; between two looks at the own address; of patience at first, and with this phone when it opens a room; that a code is kept; after which nobody waits in a room any more. */
const ASK = 2500, SILENT = 6000, STATE = 2000, FIRST = 3500, OPENING = 8000, KEEP = 12 * 3600e3, AWAY = 3 * 60e3, ROOM = 'duskline.room', BACK = 'duskline.back';
interface Phone { at: string; rooms: NearbyRoom[]; strange: boolean; asked: number; busy: boolean; misses: number; found: number }

/** `where` remembers the code of the room on this phone. */
export function createNearby(native: Native, where: Pick<Storage, 'getItem' | 'setItem'> | null = store(), now = () => performance.now()): Nearby {
  const phones = new Map<string, Phone>(), model: NearbyModel = { wifi: true, rooms: [], looking: true, note: '', server: '', answers: null };
  let target: string | null = '', looking = false, began = -Infinity, refreshed = -Infinity;                     // null: this phone
  const own = () => `127.0.0.1:${native.state.port}`;
  const here = () => { const s = native.state; return target === null ? { address: s.addresses.length && s.port ? `http://${s.addresses[0]}:${s.port}` : '' } : null; };

  function heard(s: PhoneState): void {
    const at = now(), all = s.found.map((f) => f.at); if (s.port) all.push(own());                              // a room on this phone that was left while others are still in it
    for (const a of all) { const p = phones.get(a); if (p) p.found = at; else phones.set(a, { at: a, rooms: [], strange: false, asked: -Infinity, busy: false, misses: 0, found: at }); }
    show();
  }
  function show(): void {
    const t = now(), s = native.state;
    // Phones come and go without a goodbye. One that still answers stays, whatever the search says about it.
    for (const p of phones.values()) if (t - p.found > SILENT && (p.misses > 1 || p.asked === -Infinity)) phones.delete(p.at);
    const rooms = [...phones.values()].flatMap((p) => p.rooms).sort((a, b) => b.riders - a.riders || Number(a.phase !== 'lobby') - Number(b.phase !== 'lobby') || (a.at + a.code < b.at + b.code ? -1 : 1));
    if (JSON.stringify(rooms) !== JSON.stringify(model.rooms)) model.rooms = rooms;
    model.wifi = s.addresses.length > 0; model.looking = !rooms.length && t - began < FIRST;
    model.note = s.problem || (!model.wifi ? 'This phone is on no Wi-Fi. Join one, or switch on its hotspot and let your friends join that.' : [...phones.values()].some((p) => p.strange)
      ? 'Somebody nearby has another version of Duskline. Everybody needs the same one.' : '');
  }
  async function ask(p: Phone): Promise<void> {
    p.busy = true; const answer = await native.ask(`http://${p.at}/rooms`); p.busy = false; p.asked = now();
    let raw: unknown = null; if (answer?.status === 200) try { raw = JSON.parse(answer.text)?.rooms; } catch { /* somebody else lives there */ }
    if (Array.isArray(raw)) { p.misses = 0; p.rooms = cleanOpenRooms(raw).map((r) => ({ ...r, at: p.at })); p.strange = raw.some((r) => Number.isInteger(r?.v) && r.v !== PROTOCOL); } else if (++p.misses > 1) { p.rooms = []; p.strange = false; }
    show();
  }
  native.onState(heard); native.refresh();

  /** Where a server is, for the browser or, in the own network, for the phone. */
  const line = (at: string) => (isNear(at) || at.startsWith('127.') ? { url: `ws://${at}/ws`, WebSocket: native.WebSocket } : { url: `wss://${at}/ws` });
  async function roomsAt(at: string): Promise<unknown> {
    if (!isNear(at)) return createServerTransport(line(at)).rooms!();
    const answer = await native.ask(`http://${at}/rooms`); if (answer?.status !== 200) throw new Error('nobody there'); return JSON.parse(answer.text)?.rooms;
  }

  /** Where one is going, or is by now. */
  const place = () => (target === null ? own() : target || model.server);

  return {
    model,
    get phone() { return here(); },
    transport: {
      kind: 'server',
      async open(room) {
        const at = place(); if (!at) throw new Error('First type the address of a server, or open a room on this phone.');
        try { return await createServerTransport(line(at)).open(room); } catch (e) { throw target && /does not answer/.test((e as Error).message) ? new Error('That phone does not answer any more.') : e; }
      },
      /** The open rooms of the server on the internet. Those nearby are in the model. */
      async rooms() {
        const at = model.server; if (!at) return [];
        let all: unknown, there = false; try { all = await roomsAt(at); there = Array.isArray(all); } catch { /* nobody there */ }
        if (at !== model.server) return [];                       // the player has chosen another one meanwhile
        model.answers = there; return there ? all : [];
      },
    },
    server(typed) { const at = typed || BUILT_FOR; if (at !== model.server) { model.server = at; model.answers = null; } return at === BUILT_FOR ? '' : at; },
    async to(at, name) {
      if (at !== null && at !== own()) { target = at; return; }
      native.host(name);
      const s = await new Promise<PhoneState>((done) => { const stop = native.onState((x) => { if (x.port || x.problem) end(x); }), late = patiently(browserEnv, OPENING, () => end(native.state)), end = (x: PhoneState) => { late(); stop(); done(x); }; });
      if (!s.port) throw new Error(s.problem || 'This phone could not open a room.'); target = null;
    },
    code() {
      try { const [code, at] = JSON.parse(where?.getItem(ROOM) ?? '[]'); if (typeof code === 'string' && code && cleanRoomCode(code) === code && Math.abs(Date.now() - at) < KEEP) return code; } catch { /* a new one then */ }
      const code = makeRoomCode(); try { where?.setItem(ROOM, JSON.stringify([code, Date.now()])); } catch { /* it lasts for this ride */ } return code;
    },
    link(room) {
      if (target === null) { const { address } = here()!; return address && `${address}/?room=${room}`; }
      const at = target || model.server; return at && `${isNear(at) ? 'http' : 'https'}://${at}/?room=${room}`;
    },
    leave() { target = ''; native.leave(); },
    keep(room) { try { where?.setItem(BACK, room && JSON.stringify([target, room, Date.now()])); } catch { /* then nobody finds back */ } },
    back() { try { const [at, room, when] = JSON.parse(where?.getItem(BACK) || '[]'); if (room && cleanRoomCode(room) === room && Math.abs(Date.now() - when) < AWAY && (at === null || at === '' || isNear(at))) return { at, room }; } catch { /* no note */ } return null; },
    step(screen, t) {
      const on = screen === 'friends'; if (on !== looking) { looking = on; if (on) began = t; else { phones.clear(); model.rooms = []; } native.look(on); refreshed = -Infinity; }
      if ((on || screen === 'lobby') && t - refreshed > STATE) { refreshed = t; native.refresh(); }
      if (on) for (const p of phones.values()) if (!p.busy && t - p.asked > (p.misses ? SILENT : ASK)) void ask(p);
    },
    look() { began = now(); native.look(true); native.refresh(); for (const p of phones.values()) p.asked = -Infinity; },
    share(text) { const app = (globalThis as { DusklineApp?: { share?(t: string): void } }).DusklineApp; if (app?.share) app.share(text); else void navigator.share?.({ text }).catch(() => {}); },
    async times(row) {
      const at = place(), far = target === '' && !isNear(at), me = wordFor(far ? `duskline.id@${at}` : 'duskline.id.near'), url = `${far ? 'https' : 'http'}://${at}/times`, body = row && JSON.stringify({ me, ...row }); if (!at) throw new Error('no list');
      // as plain text the browser asks nobody for leave first
      if (far) return body ? fetch(url, { method: 'POST', body }) : fetch(`${url}?me=${me}`, { cache: 'no-store' });
      const answer = await native.ask(body ? url : `${url}?me=${me}`, body); return new Response(answer?.text ?? '', { status: answer?.status ?? 503, headers: { 'content-type': 'application/json' } });
    },
  };
}
function store(): Storage | null { try { return localStorage; } catch { return null; } }
