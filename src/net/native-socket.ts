/** Inside the Android app the page may not open the plain address of another phone, because it came over https itself. The app opens such lines for it (android/…/Bridge.java, which also
 *  describes what the two say to each other), and here they come out as something that looks like `WebSocket`. In a browser none of this exists, and `openNative` says so at once. */
import { browserEnv, patiently } from './env.ts';
import { signal } from './link.ts';

/** What the phone knows about its surroundings. */
export interface PhoneState {
  port: number;                                          // of the room server on this phone, 0 while there is none
  addresses: string[];                                   // where others on the same Wi-Fi or hotspot find this phone, the best first; empty without either
  found: { name: string; at: string }[];                 // other phones that seem to have a server, as host:port
  problem: string;                                       // why no room could be opened here
}
export interface Native {
  /** For the transports: opens lines to servers in the same network, and to nothing else. */
  readonly WebSocket: typeof WebSocket;
  readonly state: PhoneState;
  onState(fn: (s: PhoneState) => void): () => void;
  /** Asks a server in the same network for something small. null: nobody answered. With `body` it is a POST. */
  ask(url: string, body?: string): Promise<{ status: number; text: string } | null>;
  /** Opens the room server on this phone and tells the others about it. */
  host(name: string): void;
  /** The server on this phone may end as soon as nobody is in it any more. */
  leave(): void;
  look(on: boolean): void;
  /** Tells `onState` how things are now. */
  refresh(): void;
}

const NONE: PhoneState = { port: 0, addresses: [], found: [], problem: '' };
const text = (v: unknown, most: number): string => (typeof v === 'string' ? v.slice(0, most) : '');
const list = (v: unknown): any[] => (Array.isArray(v) ? v : []);
const PLACE = /^(?:\d{1,3}(?:\.\d{1,3}){3}|\[[0-9a-f:.]+(?:%[\w.-]+)?\]):\d{1,5}$/i, NUMBER = /^(?:\d{1,3}(?:\.\d{1,3}){3}|[0-9a-f:.]+(?:%[\w.-]+)?)$/i;
/** Names of other phones are written by whoever holds them, so nothing is taken as it is. */
const cleanState = (s: any): PhoneState => ({
  port: Number.isInteger(s?.port) && s.port > 0 && s.port < 65536 ? s.port : 0, addresses: list(s?.addresses).filter((a) => NUMBER.test(text(a, 64))).slice(0, 4),
  found: list(s?.found).filter((f) => PLACE.test(text(f?.at, 80))).slice(0, 32).map((f) => ({ name: text(f.name, 64), at: f.at })), problem: text(s?.problem, 200),
});

export function createNative(port: MessagePort): Native {
  const sockets = new Map<number, NativeSocket>(), asked = new Map<number, (status: number, body: string) => void>(), told = signal<PhoneState>();
  let count = 0, state = NONE;
  const say = (...what: unknown[]) => port.postMessage(JSON.stringify(what));

  /** As much of `WebSocket` as text messages need. */
  class NativeSocket extends EventTarget {
    static readonly CONNECTING = 0; static readonly OPEN = 1; static readonly CLOSING = 2; static readonly CLOSED = 3;
    readonly CONNECTING = 0; readonly OPEN = 1; readonly CLOSING = 2; readonly CLOSED = 3;
    readonly url: string; readonly protocol = ''; readonly extensions = ''; binaryType: BinaryType = 'blob';
    readyState = 0; bufferedAmount = 0;
    onopen: ((e: Event) => void) | null = null; onmessage: ((e: MessageEvent) => void) | null = null; onclose: ((e: CloseEvent) => void) | null = null; onerror: ((e: Event) => void) | null = null;
    readonly #id = ++count;

    constructor(url: string | URL) { super(); this.url = String(url); sockets.set(this.#id, this); say('open', this.#id, this.url); }
    send(data: unknown): void {
      if (this.readyState === 0) throw new DOMException('Still connecting.', 'InvalidStateError');
      if (typeof data !== 'string') throw new TypeError('Only text goes over this line.');
      if (this.readyState === 1) say('send', this.#id, data);
    }
    close(code?: number, _reason?: string): void {
      if (code !== undefined && code !== 1000 && !(code >= 3000 && code <= 4999)) throw new DOMException(`${code} is not for pages.`, 'InvalidAccessError');
      if (this.readyState >= 2) return;
      this.readyState = 2; say('close', this.#id, code ?? 1005);
    }
    hear(kind: string, a: unknown, b: unknown): void {
      if (kind === 'open' && this.readyState === 0) { this.readyState = 1; this.#tell('onopen', new Event('open')); }
      else if (kind === 'text' && this.readyState === 1) this.#tell('onmessage', new MessageEvent('message', { data: a }));
      else if (kind === 'slow') this.bufferedAmount = Number(a) || 0;
      else if (kind === 'close') {
        const never = this.readyState === 0 || a === 1006; sockets.delete(this.#id); this.readyState = 3;
        if (never) this.#tell('onerror', new Event('error'));
        this.#tell('onclose', Object.assign(new Event('close'), { code: Number(a) || 1006, reason: text(b, 200), wasClean: !never }) as CloseEvent);
      }
    }
    #tell(on: 'onopen' | 'onmessage' | 'onclose' | 'onerror', e: Event): void { try { (this[on] as ((e: Event) => void) | null)?.(e); } catch (err) { console.error(err); } this.dispatchEvent(e); }
  }

  port.onmessage = ({ data }) => {
    let all: unknown; try { all = JSON.parse(data); } catch { return; }
    for (const e of list(all)) {
      const [kind, id, a, b] = list(e);
      if (kind === 'state') { state = cleanState(id); told.emit(state); }
      else if (kind === 'mark') say('seen', id);                       // everything before it has been dealt with
      else if (kind === 'said') { const done = asked.get(id); asked.delete(id); done?.(Number(a) || 0, text(b, 1 << 20)); }
      else sockets.get(id)?.hear(String(kind), a, b);
    }
  };
  return {
    WebSocket: NativeSocket as unknown as typeof WebSocket,
    get state() { return state; }, onState: told.on,
    ask: (url, body) => new Promise((done) => { const id = ++count; asked.set(id, (status, answer) => done(status ? { status, text: answer } : null)); say('ask', id, body === undefined ? 'GET' : 'POST', url, body ?? ''); }),
    host: (name) => say('host', name), leave: () => say('leave'), look: (on) => say('look', on), refresh: () => say('state'),
  };
}

const HELLO = 'duskline-nearby';
/** The way into the app, or null where there is none. The app hands over one end of a channel, so that nothing the two say waits for the picture. A slow phone may take seconds for that
 *  while it starts, and whoever is told "null" stays without friends until the next start; the world takes as long to load, so nobody waits for this. */
export function openNative(patience = 12000): Promise<Native | null> {
  const door = (globalThis as { DusklineNearby?: { open?: () => void } }).DusklineNearby;
  if (typeof door?.open !== 'function') return Promise.resolve(null);
  return new Promise((done) => {
    const end = (n: Native | null) => { late(); removeEventListener('message', hear); done(n); };
    const hear = (e: MessageEvent) => { if (e.data === HELLO && e.ports[0]) end(createNative(e.ports[0])); };
    const late = patiently(browserEnv, patience, () => end(null));
    addEventListener('message', hear); door.open!();
  });
}
