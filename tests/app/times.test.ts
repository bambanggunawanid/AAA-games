import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanRow, createTimes as createBoard } from '../../src/app/times.ts';
import { createTimes as createServerTimes, type Times } from '../../server/times.mjs';

describe('the list on our own server', () => {
  let dir = '', http: Server, times: Times, base = '', kept: Record<string, string> = {};
  const start = async () => { times = createServerTimes({ file: join(dir, 'data/times.json') }); http = createServer((q, r) => void times.serve(q, new URL(q.url!, 'http://x'), 'me', (s, b) => { r.writeHead(s, { 'content-type': 'application/json' }); r.end(JSON.stringify(b)); })); await new Promise<void>(d => { http.listen(0, d); }); base = `http://127.0.0.1:${(http.address() as AddressInfo).port}`; };
  const stop = async () => { await times.close(); await new Promise(d => { http.close(d); http.closeAllConnections(); }); };
  beforeEach(async () => { dir = mkdtempSync(join(tmpdir(), 'duskline-times-')); kept = {}; await start(); const real = globalThis.fetch; vi.stubGlobal('fetch', (u: string, o?: RequestInit) => real(new URL(u, base), o)); vi.stubGlobal('localStorage', { getItem: (k: string) => kept[k] ?? null, setItem: (k: string, v: string) => { kept[k] = v; } }); });
  afterEach(async () => { vi.unstubAllGlobals(); await stop(); rmSync(dir, { recursive: true, force: true }); });
  const post = (body: unknown) => fetch(`${base}/times`, { method: 'POST', body: typeof body === 'string' ? body : JSON.stringify(body) });

  it('keeps the best time of each browser, fastest first, and survives a restart', async () => {
    await post({ me: 'a'.repeat(16), name: 'Mira', ms: 201000, color: 1 }); await post({ me: 'b'.repeat(16), name: 'Teo', ms: 199000, color: 2 }); await post({ me: 'a'.repeat(16), name: 'Mira', ms: 230000, color: 1 }); await stop(); await start();
    const { times: list } = await (await fetch(`${base}/times?me=${'a'.repeat(16)}`)).json(); expect(list.map((r: any) => [r.name, r.ms])).toEqual([['Teo', 199000], ['Mira', 201000]]); expect(list[1].id).toBe('me'); expect(JSON.stringify(list)).not.toContain('b'.repeat(16));
  });
  it('turns nonsense away', async () => {
    for (const bad of ['', '{', 'null', { me: 'short', ms: 200000 }, { me: 'c'.repeat(16), ms: 'fast' }, { me: 'c'.repeat(16), ms: 5 }, { me: 'c'.repeat(16), ms: 1e12 }, 'x'.repeat(2000)]) expect(await post(bad).then(r => r.status, () => 400)).toBe(400);
    expect((await fetch(`${base}/times`, { method: 'DELETE' })).status).toBe(405); expect(times.count()).toBe(0);
  });
  it('strips names and limits how often one visitor writes', async () => { const r = await (await post({ me: 'd'.repeat(16), name: '<b>\u202eMira\u0000 the very long one', ms: 210000, color: -4 })).json(); expect(r.times[0].name).toBe('bMira the very l'); expect(r.times[0].color).toBe(0xeee4d0); let last = 200; for (let i = 0; i < 25; i++) last = (await post({ me: 'd'.repeat(16), name: 'x', ms: 210000 })).status; expect(last).toBe(429); });
  it('lets a full room in from one address, but not a flood of invented players', async () => { const now = Date.now(); let t = now; const own = createServerTimes({ now: () => (t += 61_000) }), ask = (me: string) => new Promise<number>(done => { const body = JSON.stringify({ me, name: 'x', ms: 210000 }), req: any = { method: 'POST', setEncoding() {}, destroy() {}, on(e: string, f: any) { if (e === 'data') queueMicrotask(() => f(body)); if (e === 'end') setTimeout(f); return req; } }; void own.serve(req, new URL('http://x/times'), 'home', s => done(s)); }); const got: number[] = []; for (let i = 0; i < 24; i++) got.push(await ask(`${i}`.padStart(16, 'z'))); expect(got.filter(s => s === 200).length).toBe(20); expect(got.slice(-4)).toEqual([429, 429, 429, 429]); expect(await ask('0'.padStart(16, 'z'))).toBe(200); });
  it('starts fresh from a broken file', async () => { await stop(); writeFileSync(join(dir, 'broken.json'), '{'); const t = createServerTimes({ file: join(dir, 'broken.json') }); await t.loaded; expect(t.count()).toBe(0); await start(); });
  it('works through the game: open, ride, see the own row', async () => {
    const changed = vi.fn(), b = createBoard(changed); await b.open(); expect(b.top).toEqual([]); await b.submit('Mira', 0x112233, 205123.4); expect(b.top).toEqual([{ id: 'me', name: 'Mira', ms: 205123, color: 0x112233, self: true }]); expect(changed).toHaveBeenCalled();
    for (let i = 0; i < 14; i++) await post({ me: `${i}`.padStart(16, 'k'), name: `R${i}`, ms: 190000 + i, color: 0 }); await b.open(); expect(b.top.length).toBe(11); expect(b.top[10].self).toBe(true); expect(readFileSync(join(dir, 'data/times.json'), 'utf8')).toContain('Mira');
  });
});

it('hangs on the real server, next to the game and the rooms', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'duskline-site-')); writeFileSync(join(dir, 'index.html'), '<!doctype html><title>x</title>'); const { startServer } = await import('../net/serve.ts');
  const s = await startServer({ port: 0, host: '127.0.0.1', dist: dir, data: join(dir, 'data'), warm: false }), at = `http://127.0.0.1:${s.port}/times`;
  try { expect((await (await fetch(at)).json()).times).toEqual([]); const r = await fetch(at, { method: 'POST', body: JSON.stringify({ me: 'e'.repeat(20), name: 'Mira', ms: 201000, color: 7 }) }); expect([r.status, r.headers.get('access-control-allow-origin')]).toEqual([200, '*']); expect((await r.json()).times[0].id).toBe('me'); expect((await fetch(`http://127.0.0.1:${s.port}/`)).status).toBe(200); } finally { await s.close(); }
  expect(readFileSync(join(dir, 'data/times.json'), 'utf8')).toContain('201000'); rmSync(dir, { recursive: true, force: true });
});

describe('the list of a hosted page', () => {
  function host(id: string | null, docs: Record<string, any> = {}, writable = true) {
    let tell: (s: any) => void = () => {}; const snap = () => ({ docs: Object.entries(docs).map(([k, v]) => ({ id: k, data: () => v })) });
    const db = { doc: (p: string) => ({ get: async () => ({ data: () => docs[p.slice(6)] }), set: async (v: any) => { if (!writable) throw { code: 'invalid_argument' }; docs[p.slice(6)] = v; tell(snap()); } }), collection: () => ({ orderBy: () => ({ limit: () => ({ onSnapshot: (n: any) => { tell = n; queueMicrotask(() => n(snap())); return () => {}; } }) }) }) };
    return { docs, use: async (n: string) => (n === 'db' ? db : n === 'user' ? { id: async () => id } : null) };
  }
  afterEach(() => vi.unstubAllGlobals());
  it('writes only the own document and only when it is better', async () => { const h = host('u1', { u2: { name: 'Teo', ms: 200500, color: 3 }, evil: { name: 7, ms: 'x' } }); vi.stubGlobal('claude', h); const b = createBoard(); await b.submit('Mira', 1, 220000); await b.submit('Mira', 1, 240000); expect(h.docs.u1.ms).toBe(220000); expect(b.top.map(r => [r.name, r.self])).toEqual([['Teo', false], ['Mira', true]]); });
  it('shows the own row when more than sixty are faster', async () => { const many: Record<string, any> = {}; for (let i = 0; i < 60; i++) many[`p${i}`] = { name: `P${i}`, ms: 180000 + i, color: 0 }; const h = host('u1', many), full = h.use; h.use = async (n: string) => { const v: any = await full(n); return n !== 'db' ? v : { ...v, collection: () => ({ orderBy: () => ({ limit: (k: number) => ({ onSnapshot: (f: any) => { queueMicrotask(() => f({ docs: Object.entries(many).sort((a, b) => a[1].ms - b[1].ms).slice(0, k).map(([id, d]) => ({ id, data: () => d })) })); return () => {}; } }) }) }) }; }; vi.stubGlobal('claude', h); const b = createBoard(); await b.submit('Mira', 1, 250000); expect(b.top.at(-1)).toMatchObject({ name: 'Mira', self: true, ms: 250000 }); });
  it('stays quiet for people who may only look, and where there is no store', async () => { vi.stubGlobal('claude', host('u1', { u2: { name: 'Teo', ms: 200500 } }, false)); const b = createBoard(); await b.submit('Mira', 1, 210000); expect(b.top.length).toBe(1); vi.stubGlobal('claude', { use: async () => null }); const c = createBoard(); await c.submit('Mira', 1, 210000); expect(c.top).toEqual([]); });
});
it('takes no row on trust', () => { expect(cleanRow('a/b', { ms: 200000 })).toBeNull(); expect(cleanRow('a', { ms: 200000.6, name: '  \u200b ', color: 1.5 })).toEqual({ id: 'a', name: 'Rider', ms: 200001, color: 0xeee4d0 }); });
