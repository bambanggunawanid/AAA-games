#!/usr/bin/env node
/** Duskline's server: the built game from dist/ and the rooms on /ws.  Needs Node 20 or newer and the ws package.
 *  PORT (8787), HOST (all interfaces), TRUST_PROXY (number of proxies in front, 0) come from the environment. */
import { realpathSync } from 'node:fs';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createRooms } from './rooms.mjs';
import { createStatic } from './static.mjs';

export async function startServer({ port = 8787, host, dist = fileURLToPath(new URL('../dist', import.meta.url)), trustProxy = 0, limits, warm = true } = {}) {
  const files = createStatic(dist), rooms = createRooms({ trustProxy, limits }), begun = Date.now();
  const http = createServer((req, res) => {
    if (req.url?.split('?')[0] === '/health') {
      return files.reply(res, 200, JSON.stringify({ ok: true, seconds: Math.round((Date.now() - begun) / 1000), ...rooms.stats() }), { 'Content-Type': 'application/json' });
    }
    files.serve(req, res).catch((e) => {
      console.error(e);
      if (res.headersSent) res.destroy(); else files.reply(res, 500, 'Something went wrong.\n');
    });
  });
  http.on('upgrade', (req, socket, head) => {
    socket.on('error', () => {});
    if (req.url?.split('?')[0] === '/ws') rooms.upgrade(req, socket, head);
    else socket.end('HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n');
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
      await done; clearTimeout(late);
    })(),
  };
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { PORT, HOST, TRUST_PROXY } = process.env;
  const trustProxy = /^(true|yes|on)$/i.test(TRUST_PROXY ?? '') ? 1 : Math.max(0, parseInt(TRUST_PROXY ?? '', 10) || 0);
  try {
    const server = await startServer({ port: PORT ? Number(PORT) : 8787, host: HOST || undefined, trustProxy });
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
