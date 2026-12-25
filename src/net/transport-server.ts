/** Rooms on our own server; server/rooms.mjs is the other end.
 *
 *  Only fields that changed travel, both ways.  The connection comes back by itself, under the same id: the server
 *  keeps a cut off client in its room for 20 s, and after that, or after a server restart, takes it in again. */
import { browserEnv, type NetEnv } from './env.ts';
import { SEND_GAP, signal, throttle, type NetLink, type NetTransport, type PeerChange, type Presence } from './link.ts';

export interface ServerOptions {
  url?: string;                                          // default: /ws on the page's own server
  env?: NetEnv;
  WebSocket?: typeof WebSocket;
}

const PING_GAP = 2000, DEAF = 7000;                      // ms between pings, and of silence before the line counts as dead
const WELCOME = 6000, STEP = 250;                        // ms for connecting and joining, and how they are counted
const ACK_GAP = 400;
const RETRY = 250, RETRY_MAX = 8000;
const CLOGGED = 16384;                                   // unsent bytes: wait and send only the newest state later
const LEAVING = 1000, BACK_SOON = 4100;                  // close codes: the server keeps the place only for the second

function serverAddress(): string | null {
  if (typeof location === 'undefined' || !/^https?:$/.test(location.protocol)) return null;
  if ('DusklineApp' in globalThis) return null;          // the page of our Android app comes out of the phone itself, there is nobody at its address
  return `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`;
}
const parse = (data: unknown): Record<string, any> | null => {
  try { const m = JSON.parse(String(data)); return typeof m === 'object' ? m : null; } catch { return null; }
};
const entries = (v: unknown): [string, any][] => (typeof v === 'object' && v !== null ? Object.entries(v) : []);
const list = (v: unknown): string[] => (Array.isArray(v) ? v.filter((s) => typeof s === 'string') : []);

/** Calls `fn` once after `ms`. A slow device stands still for seconds while it draws its first pictures, and what has long arrived is only read after that. So a standstill counts as one step, however long it was. */
function patiently(env: NetEnv, ms: number, fn: () => void): () => void {
  let left = ms, cancel = () => {};
  const step = () => { const wait = Math.min(STEP, left); left -= wait; if (wait > 0) cancel = env.after(wait, step); else fn(); };
  step(); return () => cancel();
}

/** True if one of our servers answers there in time. */
export function probeServer(o: ServerOptions = {}, patience = WELCOME): Promise<boolean> {
  const env = o.env ?? browserEnv, url = o.url ?? serverAddress(), Socket = o.WebSocket ?? globalThis.WebSocket;
  if (!url || !Socket) return Promise.resolve(false);
  return new Promise((done) => {
    let ws: WebSocket;
    try { ws = new Socket(url); } catch { return done(false); }
    const finish = (ok: boolean) => {
      giveUp();
      ws.onmessage = ws.onclose = ws.onerror = null;
      ws.close(); done(ok);
    };
    const giveUp = patiently(env, patience, () => finish(false));
    ws.onmessage = (e) => finish(parse(e.data)?.t === 'hello');
    ws.onclose = ws.onerror = () => finish(false);
  });
}

export function createServerTransport(o: ServerOptions = {}): NetTransport {
  return {
    kind: 'server',
    open: (room) => openLink(room, o),
    /** The list lies beside the socket: wss://ride.example.com/ws and https://ride.example.com/rooms. */
    async rooms() {
      const ws = o.url ?? serverAddress();
      if (!ws) return [];
      const answer = await fetch(new URL('rooms', ws).href.replace(/^ws/, 'http'), { signal: AbortSignal.timeout(4000) });
      return answer.ok ? (await answer.json())?.rooms : [];
    },
  };
}

function openLink(room: string, o: ServerOptions): Promise<NetLink> {
  const env = o.env ?? browserEnv, url = o.url ?? serverAddress(), Socket = o.WebSocket ?? globalThis.WebSocket;
  if (!url || !Socket) return Promise.reject(new Error('There is no game server behind this page.'));
  return new Promise((resolve, reject) => {
    const changed = signal<PeerChange>(), connection = signal<boolean>(), ended = signal<string>();
    const peers = new Map<string, Presence>();
    let ws: WebSocket | null = null, cancelTimer = () => {};
    let selfId = '', key = '', opened = false, up = false, over = false, tries = 0, upSince = 0;
    let mine: Presence = {}, seq = 0, acked = 0, ackedAt = -Infinity;
    const sent = new Map<string, string>();              // what the server has of me, as JSON per field
    let heardAt = 0, checkedAt = 0, pingAt = 0, rtt = -1;

    /** Fields that differ from what the server has, as the inside of a JSON message. */
    function changes(): string {
      const on: string[] = [], off: string[] = [];
      for (const [k, v] of Object.entries(mine)) {
        const json = JSON.stringify(v);
        if (json !== undefined && sent.get(k) !== json) { sent.set(k, json); on.push(`${JSON.stringify(k)}:${json}`); }
      }
      for (const k of [...sent.keys()]) if (!(k in mine)) { sent.delete(k); off.push(k); }
      return on.length + off.length ? `"p":{${on}}${off.length ? `,"x":${JSON.stringify(off)}` : ''}` : '';
    }
    const send = throttle(env, SEND_GAP, () => {
      if (!ws || !up || ws.bufferedAmount > CLOGGED) return;
      const what = changes();
      if (what) { ws.send(`{"t":"set","q":${seq},${what}}`); acked = seq; ackedAt = env.now(); }
    });

    function connect(): void {
      cancelTimer();
      let socket: WebSocket;
      try { socket = ws = new Socket(url!); } catch { return lost(); }
      cancelTimer = patiently(env, WELCOME, lost);
      socket.onopen = () => {
        sent.clear();
        const resume = key ? `,"id":"${selfId}","key":"${key}"` : '', what = changes();
        socket.send(`{"t":"join","room":${JSON.stringify(room)}${resume}${what && ','}${what}}`);
      };
      socket.onmessage = (e) => receive(e.data);
      socket.onclose = socket.onerror = lost;
    }

    /** The line is gone or as good as gone. Close handshakes can take minutes on a dead network, so nobody waits for one. */
    function lost(): void {
      const old = ws, was = up;
      cancelTimer(); ws = null; up = false; rtt = -1;
      if (old) { old.onopen = old.onmessage = old.onclose = old.onerror = null; old.close(BACK_SOON); }
      if (over) return;
      if (!opened) { over = true; stop(); return reject(new Error('The game server does not answer. Try again in a moment.')); }
      if (was && env.now() - upSince > 5000) tries = 0;
      cancelTimer = env.after(Math.min(RETRY_MAX, RETRY * 2 ** tries++) * (0.5 + env.random() / 2), connect);
      if (was) connection.emit(false);
    }

    function receive(data: unknown): void {
      const m = parse(data), now = env.now();
      heardAt = now;
      if (!m) return;
      if (typeof m.q === 'number') seq = m.q;
      if (m.t === 'room') welcome(m, now);
      else if (m.t === 'peers') update(m);
      else if (m.t === 'pong' && typeof m.c === 'number') { const s = Math.max(0, now - m.c); rtt = rtt < 0 ? s : rtt + (s - rtt) * 0.25; }
      else if (m.t === 'no' && m.again && opened) lost();                // too many lines at once after an outage, they clear by themselves
      else if (m.t === 'no') refuse(typeof m.text === 'string' ? m.text.slice(0, 200) : 'The game server said no.');
      // Tells the server how far behind this client is, so that it never queues old news for a slow one.
      if (ws && up && seq !== acked && now - ackedAt > ACK_GAP) { acked = seq; ackedAt = now; ws.send(`{"t":"ack","q":${seq}}`); }
    }

    function welcome(m: Record<string, any>, now: number): void {
      const all = new Map(entries(m.p)), before = [...peers.keys()];
      const joined = [...all.keys()].filter((id) => !peers.has(id)), left = before.filter((id) => !all.has(id));
      peers.clear();
      for (const [id, p] of all) peers.set(id, { ...p });
      if (up) return changed.emit({ joined, left, updated: before.filter((id) => all.has(id)) });     // caught up after being slow
      selfId = String(m.id); key = String(m.key);
      cancelTimer(); up = true; upSince = checkedAt = now; pingAt = -Infinity;
      if (!opened) { opened = true; return resolve(link); }
      send.call();
      connection.emit(true);
      changed.emit({ joined, left, updated: before.filter((id) => all.has(id)) });
    }

    function update(m: Record<string, any>): void {
      const joined: string[] = [], updated: string[] = [];
      for (const [id, fields] of entries(m.p)) {
        (peers.has(id) ? updated : joined).push(id);
        const p = { ...peers.get(id), ...fields };
        for (const k of list(m.x?.[id])) delete p[k];
        peers.set(id, p);
      }
      changed.emit({ joined, left: list(m.g).filter((id) => peers.delete(id)), updated });
    }

    function refuse(text: string): void {
      over = true; stop(); lost();
      if (opened) ended.emit(text); else reject(new Error(text));
    }

    /* Networks come back, laptops open again: no reason to sit out the rest of the waiting time. */
    const hurry = () => { if (!over && !ws && opened && (typeof document === 'undefined' || !document.hidden)) { tries = 0; connect(); } };
    const hide = () => { ws?.close(LEAVING); lost(); cancelTimer(); };
    const watch = (on: boolean) => {
      if (typeof addEventListener !== 'function' || typeof document === 'undefined') return;
      const set = on ? addEventListener : removeEventListener;
      set('online', hurry); set('pageshow', hurry); set('pagehide', hide);
      (on ? document.addEventListener : document.removeEventListener).call(document, 'visibilitychange', hurry);
    };
    function stop(): void { watch(false); send.stop(); cancelTimer(); }

    const link: NetLink = {
      get selfId() { return selfId; },
      set(presence) {
        mine = presence;
        const now = env.now();
        if (ws && up) {
          if (now - checkedAt > 3000) heardAt = now;      // this page slept, that says nothing about the line
          checkedAt = now;
          if (now - heardAt > DEAF) return lost();
          if (now - pingAt > PING_GAP) { pingAt = now; ws.send(`{"t":"ping","c":${Math.round(now * 10) / 10}}`); }
        }
        send.call();
      },
      peers: () => peers,
      onPeers: changed.on,
      connected: () => up,
      onConnection: connection.on,
      onEnd: ended.on,
      latency: () => rtt,
      async close() {
        if (over) return;
        over = true; stop();
        ws?.close(LEAVING);
        lost(); peers.clear();
      },
    };
    watch(true);
    connect();
  });
}
