/** The Android app has the same rooms in Java, for friends on one Wi-Fi: android/.../duskline/Rooms.java. Whoever changes this file changes that one as well; `npm run test:phone` tells whether it still fits.
 *
 *  Rooms over WebSocket.  The server knows next to nothing about the game: it keeps the latest presence of every client,
 *  one flat JSON object, and tells the others in the room which fields changed, at most 30 times a second.
 *  Only for the list of open rooms it reads what a host says, see `list` below and src/net/protocol.ts.
 *
 *  Client to server                                       Server to client
 *    join  room, p, and id + key to come back               hello  v
 *    set   p changed fields, x removed fields               room   id, key, p everybody's presence
 *    ping  c                                                peers  p changed fields, x removed fields, g ids that left
 *    ack   (q is in every message)                          pong   c
 *                                                           ask    wants an ack
 *                                                           no     text, then the connection closes
 *  q numbers what a client was sent and comes back in what it sends. */
import { randomBytes, timingSafeEqual } from 'node:crypto';
import { WebSocketServer } from 'ws';

export const LIMITS = {
  message: 4096, presence: 3500, fields: 32, depth: 6,   // bytes, bytes, count, nesting
  perRoom: 16, rooms: 500, perAddress: 48,
  rate: 45, burst: 300,                                  // messages a second, and at once after the network held them back
  joinRate: 0.5, joinBurst: 40,                          // new connections a second per address, and at once
  flush: 33, hold: 20000, joinWait: 8000, beat: 5000,    // ms
  lag: 2500, stuck: 25000, buffer: 262144,               // ms behind, ms until dropped, bytes
  listed: 50, listFor: 1000, silent: 5000,               // open rooms shown, ms the list is kept, ms without a word until a host does not count
};

const ROOM = /^[a-z0-9](?:[a-z0-9-]{0,14}[a-z0-9])?$/, /* rivals are called bot0, bot1 ... */ ID = /^(?!bot)[a-z0-9]{8}$/, KEY = /^[a-z0-9]{24}$/, FIELD = /^[A-Za-z][A-Za-z0-9_]{0,15}$/;
const fits = (v, shape) => typeof v === 'string' && shape.test(v);        // test() alone would turn ["abc"] into "abc"
const LETTERS = 'abcdefghijkmnpqrstuvwxyz23456789';
const random = (length) => Array.from(randomBytes(length), (b) => LETTERS[b % 32]).join('');
const depth = (v, most) => (typeof v !== 'object' || v === null ? true : most > 0 && Object.values(v).every((w) => depth(w, most - 1)));
const REPLACED = 4001, REFUSED = 4003, BAD = 4004, TOO_FAST = 4008, RESTART = 1012;

/** With IPv6 a home line has many thousand addresses, so everything under one /48 counts as one. */
function network(address) {
  const a = String(address).replace(/^::ffff:(?=\d+\.)/i, '');
  if (!a.includes(':')) return a;
  const [head, tail] = a.split('%')[0].toLowerCase().split('::').map((s) => s.split(':').filter(Boolean));
  const all = tail ? [...head, ...Array(Math.max(0, 8 - head.length - tail.length)).fill('0'), ...tail] : head;
  return all.slice(0, 3).join(':');
}

export function createRooms({ trustProxy = 0, limits: given = {} } = {}) {
  const limits = { ...LIMITS, ...given }, clock = () => performance.now();
  const rooms = new Map(), addresses = new Map(), sockets = new Set();
  const wss = new WebSocketServer({ noServer: true, clientTracking: false, maxPayload: limits.message, perMessageDeflate: false });
  let players = 0, closing = false, hinted = false;

  /* ---------- sending ---------- */

  /** Never queues old news for a slow client.  The operating system hides seconds of unsent data, so what counts is
   *  how long ago the client confirmed.  A client that is behind gets nothing, and the whole room once it caught up. */
  function deliver(c, now, body) {
    if (!c.ws || (!body && !c.behind)) return;
    if (c.acked >= c.mark) { c.mark = c.seq + 1; c.markAt = now; }
    if (now - c.markAt > limits.lag || c.ws.bufferedAmount > limits.buffer) {
      if (!c.behind) { c.behind = now; c.ws.send(`{"t":"ask","q":${c.seq}}`); }     // perhaps it only had no reason to confirm yet
      return;
    }
    if (c.behind) { c.behind = 0; return welcome(c); }
    c.ws.send(`{"t":"peers","q":${++c.seq},${body}}`);
  }

  const wrap = (c) => `"${c.id}":{${[...c.fields].map(([k, json]) => `"${k}":${json}`)}}`;
  function welcome(c) {
    const others = [...c.room.clients.values()].filter((o) => o !== c).map(wrap);
    c.ws.send(`{"t":"room","q":${++c.seq},"id":"${c.id}","key":"${c.key}","p":{${others}}}`);
  }

  function flush(room) {
    room.timer = null; room.flushed = clock();
    const news = [];
    for (const c of room.clients.values()) {
      if (!c.dirty.size && !c.fresh) continue;
      const on = [], off = [];
      for (const k of c.dirty) if (c.fields.has(k)) on.push(`"${k}":${c.fields.get(k)}`); else off.push(k);
      news.push({ id: c.id, set: `"${c.id}":{${on}}`, cut: off.length ? `"${c.id}":${JSON.stringify(off)}` : '' });
      c.dirty.clear(); c.fresh = false;
    }
    const gone = room.gone.splice(0).filter((id) => !room.clients.has(id)), g = gone.length ? `,"g":${JSON.stringify(gone)}` : '';
    for (const to of room.clients.values()) {
      const mine = news.filter((n) => n.id !== to.id), cut = mine.filter((n) => n.cut).map((n) => n.cut);
      deliver(to, room.flushed, mine.length || g ? `"p":{${mine.map((n) => n.set)}}${cut.length ? `,"x":{${cut}}` : ''}${g}` : '');
    }
  }
  function changed(room) {
    if (!closing) room.timer ??= setTimeout(flush, Math.max(0, room.flushed + limits.flush - clock()), room);
  }

  /* ---------- presence ---------- */

  function update(c, p, x) {
    if (typeof p !== 'object' || p === null || Array.isArray(p) || !depth(p, limits.depth)) return false;
    const next = new Map(c.fields);
    if (Array.isArray(x)) for (const k of x) next.delete(k);
    for (const [k, v] of Object.entries(p)) { if (!FIELD.test(k)) return false; next.set(k, JSON.stringify(v)); }
    let bytes = 2;
    for (const [k, json] of next) bytes += k.length + 4 + Buffer.byteLength(json);
    if (bytes > limits.presence || next.size > limits.fields) return false;
    for (const k of new Set([...c.fields.keys(), ...next.keys()])) if (next.get(k) !== c.fields.get(k)) c.dirty.add(k);
    c.fields = next;
    if (c.dirty.size) changed(c.room);
    return true;
  }

  /* ---------- coming and going ---------- */

  function refuse(c, text, again) { c.ws.send(JSON.stringify({ t: 'no', text, again })); c.ws.close(REFUSED, 'refused'); }

  function join(c, m) {
    if (!fits(m.room, ROOM)) return refuse(c, 'That does not look like a room code.');
    let room = rooms.get(m.room);
    if (!room && rooms.size >= limits.rooms) return refuse(c, 'The server is full right now. Try again later.');
    const known = fits(m.id, ID) && fits(m.key, KEY), old = known ? room?.clients.get(m.id) : undefined;
    const back = old && timingSafeEqual(Buffer.from(old.key), Buffer.from(m.key));
    if (room && !back && room.clients.size >= limits.perRoom) {
      const ghost = [...room.clients.values()].find((o) => !o.ws);         // someone who lost the connection gives way
      if (!ghost) return refuse(c, 'This room is full.');
      remove(ghost);
    }
    // After a restart of the server, or a long absence, a client gets the id it had if nobody else has it.
    [c.id, c.key] = known && (back || !old) ? [m.id, m.key] : [random(8), random(24)];
    room ??= { name: m.room, clients: new Map(), gone: [], timer: null, flushed: -Infinity };
    rooms.set(m.room, room);
    c.room = room; c.fresh = true;
    if (back) {
      c.fields = old.fields; c.dirty = old.dirty; c.fresh = old.fresh;
      const ws = old.ws;
      old.ws = old.room = null; if (ws) { ws.close(REPLACED, 'came back on another connection'); setTimeout(() => ws.terminate(), 1000).unref(); }     // a dead line must not count against the address for long
    } else players++;
    room.clients.delete(c.id); room.clients.set(c.id, c);
    clearTimeout(c.waiting);
    if (m.p !== undefined && !update(c, m.p, back ? [...old.fields.keys()].filter((k) => !Object.hasOwn(Object(m.p), k)) : undefined)) c.ws.close(BAD, 'bad presence');
    welcome(c); changed(room);
  }

  function remove(c) {
    const room = c.room;
    if (!room) return;
    c.room = null; players--;
    room.clients.delete(c.id); room.gone.push(c.id);
    if (room.clients.size) changed(room); else { clearTimeout(room.timer); rooms.delete(room.name); }
  }

  function connect(ws, address) {
    const now = clock();
    const c = {
      ws, room: null, id: '', key: '', fields: new Map(), dirty: new Set(), fresh: false, heldUntil: 0,
      seq: 0, acked: 0, mark: 0, markAt: now, behind: 0, tokens: limits.burst, tokensAt: now, alive: 2, waiting: null,
    };
    address.open++; sockets.add(ws);
    ws.on('error', () => {});                              // 'close' follows
    ws.on('pong', () => { c.alive = 2; });
    ws.on('close', (code) => {
      address.open--; sockets.delete(ws); clearTimeout(c.waiting);
      if (c.ws !== ws) return;
      c.ws = null;
      // Left on purpose, or the page was closed: gone. Anything else may be back in a moment.
      if (code === 1000 || code === 1001 || closing) remove(c); else c.heldUntil = clock() + limits.hold;
    });
    /** What goes wrong with one message costs its sender the connection, and never the program. */
    ws.on('message', (data, binary) => { try { hear(data, binary); } catch (e) { console.error(e); ws.close(BAD, 'not understood'); } });
    function hear(data, binary) {
      if (ws.readyState !== ws.OPEN) return;
      const t = clock();
      c.tokens = Math.min(limits.burst, c.tokens + (t - c.tokensAt) * limits.rate / 1000) - 1; c.tokensAt = t; c.alive = 2;
      if (c.tokens < 0) return ws.close(TOO_FAST, 'too many messages');
      let m;
      try { m = binary ? null : JSON.parse(data); } catch { m = null; }
      if (typeof m !== 'object' || m === null) return ws.close(BAD, 'not JSON');
      if (Number.isInteger(m.q) && m.q <= c.seq) c.acked = Math.max(c.acked, m.q);
      if (m.t === 'ping') ws.send(`{"t":"pong","c":${Number.isFinite(m.c) ? m.c : 0}}`);
      else if (m.t === 'join') { if (c.room) ws.close(BAD, 'joined already'); else join(c, m); }
      else if (m.t === 'set' && c.room && !update(c, m.p ?? {}, m.x)) ws.close(BAD, 'bad presence');
      if (c.behind && c.room) deliver(c, t, '');
    }
    ws.send('{"t":"hello","v":1}');
    if (address.open > limits.perAddress) return refuse(c, 'Too many connections from your network.', true);
    c.waiting = setTimeout(() => ws.close(BAD, 'join first'), limits.joinWait);
  }

  /* ---------- open rooms ---------- */

  const PHASES = ['lobby', 'countdown', 'racing', 'results'];
  const read = (c, field) => (c.fields.has(field) ? JSON.parse(c.fields.get(field)) : undefined);
  /** What the host of this room says about it, or null when it is not open or nobody hosts it any more. */
  function describe(room, now) {
    let host = null, term = 0, riders = 0;
    for (const c of room.clients.values()) {
      if (!c.ws) continue;
      riders++;
      const h = now - c.tokensAt < limits.silent ? read(c, 'h') : 0;                // a host says something every second
      if (typeof h === 'number' && h > term) { term = h; host = c; }               // anybody can say anything about himself
    }
    const race = host && Object(read(host, 'r'));
    if (race?.o !== true) return null;
    const v = read(host, 'v'), name = read(host, 'n');
    return {
      v: Number.isInteger(v) ? v : 0, code: room.name, host: typeof name === 'string' ? name.slice(0, 64) : '', riders,
      mode: race.m === 1 ? 1 : 0, time: race.n === 1 ? 1 : 0, phase: PHASES.includes(race.p) ? race.p : 'lobby',
    };
  }
  let listed = '', listedAt = -Infinity;
  /** The open rooms as JSON, fullest first. Made at most once a second, however many ask. */
  function list() {
    const now = clock();
    if (now - listedAt >= limits.listFor) {
      listedAt = now;
      listed = JSON.stringify({ rooms: [...rooms.values()].map((room) => describe(room, now)).filter(Boolean).sort((a, b) => b.riders - a.riders).slice(0, limits.listed) });
    }
    return listed;
  }

  let beats = 0;
  const pulse = setInterval(() => {
    const now = clock(), ping = ++beats % Math.max(1, Math.round(limits.beat / 1000)) === 0;
    for (const room of rooms.values()) for (const c of room.clients.values()) {
      if (!c.ws) { if (now > c.heldUntil) remove(c); continue; }
      if (c.behind) deliver(c, now, '');
      if (c.behind && now - c.behind > limits.stuck) { c.ws.terminate(); continue; }
      if (ping && c.alive-- <= 0) c.ws.terminate(); else if (ping) c.ws.ping();
    }
    for (const [name, a] of addresses) if (!a.open && now - a.at > limits.joinBurst / limits.joinRate * 1000) addresses.delete(name);
  }, 1000);
  pulse.unref();

  /** The nearest proxy appends the address it sees at the end of the list, everything before that anyone can invent. */
  function addressOf(req) {
    const list = String(req.headers['x-forwarded-for'] ?? ''), hops = trustProxy > 0 ? list.split(',').map((s) => s.trim()).filter(Boolean) : [];
    if (list && !trustProxy && !hinted) { hinted = true; console.warn('Visitors come through a proxy. Set TRUST_PROXY=1, or all of them together count as one address.'); }
    return network(hops[hops.length - trustProxy] || req.socket.remoteAddress || '?');
  }

  return {
    addressOf, list,
    upgrade(req, socket, head) {
      const name = addressOf(req), now = clock();
      let a = addresses.get(name);
      if (!a) addresses.set(name, a = { open: 0, tokens: limits.joinBurst, at: now });
      a.tokens = Math.min(limits.joinBurst, a.tokens + (now - a.at) * limits.joinRate / 1000); a.at = now;
      if (closing || a.tokens < 1 || a.open > 2 * limits.perAddress) return socket.end('HTTP/1.1 429 Too Many Requests\r\nConnection: close\r\n\r\n');
      a.tokens--;
      wss.handleUpgrade(req, socket, head, (ws) => connect(ws, a));
    },
    stats: () => ({ rooms: rooms.size, players }),
    async close() {
      closing = true; clearInterval(pulse);
      for (const room of rooms.values()) clearTimeout(room.timer);
      const open = [...sockets];
      for (const ws of open) ws.close(RESTART, 'the server restarts');
      let late;
      await Promise.race([Promise.all(open.map((ws) => new Promise((done) => { ws.once('close', done); }))), new Promise((done) => { late = setTimeout(done, 1000); })]);
      clearTimeout(late);
      for (const ws of open) ws.terminate();
      wss.close();
    },
  };
}
