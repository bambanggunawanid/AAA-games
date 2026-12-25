#!/usr/bin/env node
/** Duskline's server: the built game from dist/ and the rooms on /ws, those open to everybody listed
 *  on /rooms.  Needs Node 22.12 or newer and the ws package.
 *  PORT (8787), HOST (all interfaces), TRUST_PROXY (number of proxies in front, 0) and DATA (folder for the fastest times,
 *  server/data) come from the environment. */
import { realpathSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRooms } from './rooms.mjs';
import { createStatic } from './static.mjs';
import { createTimes } from './times.mjs';

export async function startServer({ port = 8787, host, dist = fileURLToPath(new URL('../dist', import.meta.url)), trustProxy = 0, limits, warm = true, data = '' } = {}) {
  const files = createStatic(dist), rooms = createRooms({ trustProxy, limits }), times = createTimes({ file: data && join(data, 'times.json') }), begun = Date.now();
  const answer = async (req, res) => {
    // Browsers give the graphics card to https pages only. Cloudflare tells how a visitor came; whoever came without https is sent there.
    if (trustProxy > 0 && req.headers.host && /"scheme":\s*"http"/.test(req.headers['cf-visitor'])) {
      return files.reply(res, 308, 'This game needs https.\n', { Location: `https://${req.headers.host.replace(/:\d+$/, '')}${req.url}` });
    }
    const path = req.url.split('?')[0];
    if (path === '/health') return files.reply(res, 200, JSON.stringify({ ok: true, seconds: Math.round((Date.now() - begun) / 1000), ...rooms.stats() }), { 'Content-Type': 'application/json' });
    if (path === '/rooms') {
      if (req.method !== 'GET' && req.method !== 'HEAD') return files.reply(res, 405, 'Only GET here.\n', { Allow: 'GET, HEAD' });
      // A game served from somewhere else, the Android app for example, may use the rooms here, so it may read the list as well. The same goes for the fastest times.
      return files.reply(res, 200, rooms.list(), { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
    }
    if (path === '/times') return times.serve(req, new URL(req.url, 'http://host'), rooms.addressOf(req), (status, body) => files.reply(res, status, JSON.stringify(body), { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' }));
    return files.serve(req, res);
  };
  /** What goes wrong with one request costs its own answer, and never the program. */
  const http = createServer((req, res) => {
    answer(req, res).catch((e) => {
      console.error(e);
      if (res.headersSent) res.destroy(); else files.reply(res, 500, 'Something went wrong.\n');
    });
  });
  http.on('upgrade', (req, socket, head) => {
    socket.on('error', () => {});
    if (req.url.split('?')[0] !== '/ws') return socket.end('HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n');
    try { rooms.upgrade(req, socket, head); } catch (e) { console.error(e); socket.destroy(); }
  });
  await new Promise((done, fail) => { http.once('error', fail); http.listen(port, host, done); });
  if (warm) void files.warm().catch((e) => console.error(e));
  let closed = null;
  return {
    port: http.address().port,
    stats: rooms.stats,
    /** Tells everyone, lets running downloads finish for a moment, then ends. */
    close: () => closed ??= (async () => {
      const done = new Promise((ok) => { http.close(ok); });
      await rooms.close();
      http.closeIdleConnections();
      const late = setTimeout(() => http.closeAllConnections(), 2000);
      await done; clearTimeout(late); await times.close();
    })(),
  };
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { PORT, HOST, TRUST_PROXY, DATA } = process.env;
  const trustProxy = /^(true|yes|on)$/i.test(TRUST_PROXY ?? '') ? 1 : Math.max(0, parseInt(TRUST_PROXY ?? '', 10) || 0);
  try {
    const server = await startServer({ port: PORT ? Number(PORT) : 8787, host: HOST || undefined, trustProxy, data: DATA ?? fileURLToPath(new URL('./data', import.meta.url)) });
    console.log(`Duskline is on http://localhost:${server.port}`);
    const stop = () => {
      console.log('Closing.');
      server.close().then(() => process.exit(0));
    };
    process.once('SIGTERM', stop); process.once('SIGINT', stop);
  } catch (e) {
    console.error(e.code === 'EADDRINUSE' ? `Port ${PORT || 8787} is taken. Set PORT to another one.` : e);
    process.exit(1);
  }
}
