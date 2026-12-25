/** The fastest times of everybody who plays this copy of the game. A hosted page keeps them in its own store, our server in a small file;
 *  where there is neither, the list stays empty and the interface leaves it out. Everything that comes in was written by other people. */
import { cleanName } from '../net/protocol.ts';

export interface BestTime { id: string; name: string; ms: number; color: number; self: boolean }
export interface TimeBoard {
  /** Fastest first, at most ten, and the player's own entry behind them if it is slower. */
  readonly top: readonly BestTime[];
  open(): Promise<void>;
  submit(name: string, color: number, ms: number): Promise<void>;
}
interface Row { id: string; name: string; ms: number; color: number }
interface Store { self: string; rows(): Row[]; put(r: Omit<Row, 'id'>): Promise<void>; refresh(): Promise<void> }

export const LIST = 10, FASTEST = 90_000, SLOWEST = 3_600_000;
const KEY = 'duskline.id';

/** A row from outside, or null when it is not one. */
export function cleanRow(id: unknown, raw: any): Row | null {
  if (typeof id !== 'string' || !/^[\w.~:@+-]{1,120}$/.test(id) || typeof raw !== 'object' || !raw) return null;
  const { ms, color } = raw; if (!Number.isFinite(ms) || ms < FASTEST || ms > SLOWEST) return null;
  return { id, name: cleanName(raw.name), ms: Math.round(ms), color: Number.isInteger(color) && color >= 0 && color <= 0xffffff ? color : 0xeee4d0 };
}

/** The store of a hosted page: one document per player, which only that player may write (rules in the page's declaration). */
async function hosted(host: { use(n: string): Promise<any> }, changed: () => void): Promise<Store | null> {
  const [db, user] = await Promise.all([host.use('db'), host.use('user')]); if (!db) return null;
  const self: string = (await user?.id?.()) ?? ''; let rows: Row[] = [], own: Row | null = null;
  const take = (snap: any) => { rows = snap.docs.map((d: any) => cleanRow(d.id, d.data())).filter(Boolean); changed(); }, mine = self ? db.doc(`times/${self}`) : null;
  void mine?.get().then((d: any) => { own ??= cleanRow(self, d.data()); changed(); }, () => {});
  await new Promise<void>(done => { const late = setTimeout(done, 6000), end = () => { clearTimeout(late); done(); }; db.collection('times').orderBy('ms').limit(60).onSnapshot((s: any) => { take(s); end(); }, end); });
  return { self, rows: () => (own && !rows.some(r => r.id === self) ? [...rows, own] : rows), refresh: async () => {}, async put(r) { if (!mine) return; const old = cleanRow(self, (await mine.get()).data()), ms = Math.min(r.ms, old?.ms ?? Infinity); if (!old || r.ms < old.ms || r.name !== old.name) await mine.set({ ...r, ms, at: Date.now() }); own = { id: self, ...r, ms }; } };
}

/** The random word by which a server knows this browser again, '' where nothing can be kept. Whoever knows it can write in one's name, so inside the app, where all pages are one, every server on the internet
 *  gets one of its own. Rooms on phones share one: a phone has another address every day. */
export function wordFor(key = KEY): string {
  try { let w = localStorage.getItem(key) ?? ''; if (!/^[a-z0-9]{16,40}$/.test(w)) localStorage.setItem(key, w = Array.from(crypto.getRandomValues(new Uint8Array(12)), b => b.toString(36).padStart(2, '0')).join('')); return w; } catch { return ''; }
}
/** Asks a server for its list, or gives it a new time first. */
export type AskTimes = (row?: { name: string; ms: number; color: number }) => Promise<Response>;
const ownServer: AskTimes = row => { const me = wordFor(); return row ? fetch('./times', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ me, ...row }) }) : fetch(`./times${me ? `?me=${me}` : ''}`, { cache: 'no-store' }); };

/** A server with server/times.mjs in it. `wanders`: in the app it is another one from ride to ride, or none, so nobody there does not mean nobody ever. */
export async function served(changed: () => void, ask = ownServer, wanders = false): Promise<Store | null> {
  let rows: Row[] = []; const take = async (r: Response) => { if (!r.ok || !/json/.test(r.headers.get('content-type') ?? '')) return false; const list = (await r.json())?.times; if (!Array.isArray(list)) return false; rows = list.slice(0, 200).map((x: any) => cleanRow(x?.id, x)).filter(Boolean) as Row[]; changed(); return true; };
  const again = async () => { try { return await take(await ask()); } catch { return false; } };
  if (!await again() && !wanders) return null;
  // the server never tells anybody the words of others, and marks the own row with the name `me`
  return { self: 'me', rows: () => rows, refresh: async () => { if (!await again() && wanders) { rows = []; changed(); } }, async put(r) { if (wordFor()) await take(await ask(r)); } };
}

export function createTimes(changed: () => void = () => {}, find: (changed: () => void) => Promise<Store | null> = c => { const host = (globalThis as any).claude; return typeof host?.use === 'function' ? hosted(host, c) : served(c); }): TimeBoard {
  let top: BestTime[] = [], store: Promise<Store | null> | null = null, now: Store | null = null, waiting: Omit<Row, 'id'> | null = null;
  const show = () => {
    if (!now) return; const all = now.rows().sort((a, b) => a.ms - b.ms), me = all.findIndex(r => r.id === now!.self), list = all.slice(0, LIST); if (me >= LIST) list.push(all[me]);
    top = list.map(r => ({ ...r, self: r.id === now!.self })); changed();
  };
  const open = () => store ??= find(() => show()).then(s => { now = s; show(); return s; }, () => null);
  return {
    get top() { return top; },
    async open() { const first = store === null, s = await open(); if (s && !first) await s.refresh(); },
    async submit(name, color, ms) { waiting = { name: cleanName(name), color, ms: Math.round(ms) }; const s = await open(), r = waiting; if (!s || !r || r.ms < FASTEST || r.ms > SLOWEST) return; waiting = null; try { await s.put(r); show(); } catch { /* people who may only look keep looking */ } },
  };
}
