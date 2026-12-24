/** The built game over HTTP.  Only files found in the folder beforehand are served, by exact name, so no request can
 *  name anything else.  Text, models and the like travel compressed; the compressed copy is made once and kept. */
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, readdir, stat } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { pipeline } from 'node:stream';
import { promisify } from 'node:util';
import { brotliCompress, constants, gzip } from 'node:zlib';

const TEXT = '; charset=utf-8';
const TYPES = {
  html: `text/html${TEXT}`, js: `text/javascript${TEXT}`, mjs: `text/javascript${TEXT}`, css: `text/css${TEXT}`, txt: `text/plain${TEXT}`,
  wgsl: `text/wgsl${TEXT}`, json: 'application/json', map: 'application/json', webmanifest: 'application/manifest+json', xml: 'application/xml',
  svg: 'image/svg+xml', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', avif: 'image/avif', gif: 'image/gif', ico: 'image/x-icon',
  glb: 'model/gltf-binary', gltf: 'model/gltf+json', bin: 'application/octet-stream', wasm: 'application/wasm', ktx2: 'image/ktx2', hdr: 'image/vnd.radiance',
  woff2: 'font/woff2', woff: 'font/woff', ttf: 'font/ttf',
  mp3: 'audio/mpeg', ogg: 'audio/ogg', opus: 'audio/ogg', m4a: 'audio/mp4', wav: 'audio/wav', webm: 'video/webm', mp4: 'video/mp4',
};
const SHRINKS = new Set(['html', 'js', 'mjs', 'css', 'txt', 'wgsl', 'json', 'map', 'webmanifest', 'xml', 'svg', 'ico', 'glb', 'gltf', 'bin', 'wasm', 'hdr', 'ttf', 'wav']);
const MEMORY = 128 * 1024 * 1024, RESCAN = 2000;

/** The build writes its scripts and styles as app/name-<8 characters of hash>.ext (assetsDir in vite.config.ts), so these may be kept for good.
 *  All other files keep their names when they change and must be asked for again, unless the address ends in ?v=<start of the file's hash>:
 *  that is how the game asks for what lies under assets/, see tools/manifest.mjs. */
const isHashed = (path) => /^\/app\/[^/]+-[\w-]{8}\.\w+$/.test(path);

const squeeze = {
  br: (data) => promisify(brotliCompress)(data, { params: { [constants.BROTLI_PARAM_QUALITY]: data.length > 1e6 ? 5 : 9, [constants.BROTLI_PARAM_SIZE_HINT]: data.length } }),
  gzip: (data) => promisify(gzip)(data, { level: data.length > 1e6 ? 6 : 9 }),
};
const accepts = (header, coding) => header.toLowerCase().split(',').some((part) => {
  const [name, q] = part.split(';').map((s) => s.trim());
  return name === coding && !/^q=0(\.0*)?$/.test(q ?? '');
});

export function createStatic(root) {
  let files = new Map(), scanned = -Infinity, scanning = null, used = 0;

  async function walk(dir, path, out) {
    for (const e of await readdir(dir, { withFileTypes: true })) {
      if (e.name.startsWith('.')) continue;
      if (e.isDirectory()) await walk(join(dir, e.name), `${path}${e.name}/`, out);
      else if (e.isFile()) out.push([path + e.name, join(dir, e.name)]);     // links are left out, they could lead outside
    }
    return out;
  }
  async function scan() {
    const found = await walk(root, '/', []).catch(() => []), next = new Map();
    for (const [path, file] of found) next.set(path, files.get(path) ?? { path, file, ext: extname(path).slice(1).toLowerCase(), size: -1, time: 0, tag: null, small: new Map() });
    files = next; scanned = performance.now(); scanning = null;
  }
  const rescan = () => scanning ??= scan();

  async function find(path) {
    if (!files.has(path) && performance.now() - scanned > RESCAN) await rescan();
    const f = files.get(path);
    if (!f) return null;
    const s = await stat(f.file).catch(() => null);
    if (!s) { files.delete(path); return null; }
    if (s.size !== f.size || s.mtimeMs !== f.time) {
      for (const p of f.small.values()) p.then((b) => { used -= b?.length ?? 0; }, () => {});
      Object.assign(f, { size: s.size, time: s.mtimeMs, tag: null, small: new Map() });
    }
    return f;
  }

  const tagOf = (f) => f.tag ??= readFile(f.file).then((data) => `W/"${createHash('sha256').update(data).digest('base64url').slice(0, 22)}"`);

  /** The compressed file, or null when that is not worth it. */
  function pack(f, coding) {
    if (!SHRINKS.has(f.ext) || f.size < 512) return null;
    if (!f.small.has(coding)) f.small.set(coding, readFile(f.file).then(squeeze[coding]).then((small) => {
      if (small.length > f.size * 0.92 || used + small.length > MEMORY) return null;
      used += small.length;
      return small;
    }));
    return f.small.get(coding);
  }

  function reply(res, code, text, head = {}) {
    res.writeHead(code, { 'Content-Type': TYPES.txt, 'Content-Length': Buffer.byteLength(text), 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', ...head });
    res.end(res.req.method === 'HEAD' ? undefined : text);
  }

  return {
    reply,
    /** Answers GET and HEAD. */
    async serve(req, res) {
      if (req.method !== 'GET' && req.method !== 'HEAD') return reply(res, 405, 'Only GET here.\n', { Allow: 'GET, HEAD' });
      let path, version;
      try { const url = new URL(req.url, 'http://host'); path = decodeURIComponent(url.pathname); version = url.searchParams.get('v'); } catch { return reply(res, 400, 'Bad address.\n'); }
      const f = await find(path === '/' ? '/index.html' : path);
      if (!f) return path === '/' ? reply(res, 503, 'The game is not built yet. Run "npm run build", then reload.\n') : reply(res, 404, 'Not found.\n');
      const accepted = String(req.headers['accept-encoding'] ?? ''), shrinks = SHRINKS.has(f.ext);
      const tag = await tagOf(f), head = {
        'Content-Type': TYPES[f.ext] ?? 'application/octet-stream', ETag: tag, 'X-Content-Type-Options': 'nosniff',
        'Cache-Control': isHashed(path) || version === tag.slice(3, 13) ? 'public, max-age=31536000, immutable' : 'no-cache', ...(shrinks && { Vary: 'Accept-Encoding' }),
      };
      const known = String(req.headers['if-none-match'] ?? '').split(',').map((s) => s.trim());
      if (known.includes('*') || known.some((t) => t && t.replace(/^W\//, '') === head.ETag.slice(2))) { res.writeHead(304, head); return res.end(); }
      const coding = shrinks ? ['br', 'gzip'].find((c) => accepts(accepted, c)) : undefined, small = coding ? await pack(f, coding) : null;
      res.writeHead(200, { ...head, 'Content-Length': small?.length ?? f.size, ...(small && { 'Content-Encoding': coding }) });
      if (req.method === 'HEAD') return res.end();
      if (small) return res.end(small);
      pipeline(createReadStream(f.file), res, () => {});     // a visitor who goes away in the middle is no error
    },
    /** Compresses everything ahead of the first visitor, one file at a time. */
    async warm() {
      await rescan();
      for (const path of [...files.keys()]) { const f = await find(path); if (f) { await tagOf(f); await pack(f, 'br'); } }
      return files.size;
    },
  };
}
