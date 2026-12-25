import { randomBytes } from 'node:crypto';
import { mkdir, mkdtemp, rm, symlink, utimes, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { brotliDecompressSync, gunzipSync } from 'node:zlib';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { openFiles } from '../../src/engine/files.ts';
// @ts-ignore a plain script of the build
import { manifest } from '../../tools/manifest.mjs';
import config from '../../vite.config.ts';
import { JAVA, startServer, type RunningServer } from './serve.ts';

const LIMIT = 10000, SECRET = 'the key to the van', MARK = 'export const fresh = 1;';
const APP = config.build!.assetsDir!;                    // where the real build puts its hashed files, so that both cannot drift apart
let home = '', dist = '', server: RunningServer;
const text = 'fn main() -> f32 { return 1.0; }\n'.repeat(200), picture = randomBytes(5000), model = Buffer.concat([Buffer.alloc(6000, 7), randomBytes(500)]);

beforeAll(async () => {
  home = await mkdtemp(join(tmpdir(), 'dk-static-')); dist = join(home, 'dist');
  await mkdir(join(dist, 'assets/deep/folder'), { recursive: true }); await mkdir(join(dist, APP));
  await mkdir(join(dist, '.git'));
  const put = (path: string, data: string | Buffer) => writeFile(join(home, path), data);
  await put('secret.txt', SECRET);
  await put('dist/index.html', '<!doctype html><title>Duskline</title>');
  await put('dist/.env', SECRET); await put('dist/.git/config', SECRET);
  await put(`dist/${APP}/index-BxT3k9_a.js`, MARK.repeat(100)); await put(`dist/${APP}/licence.txt`, 'MIT');
  await put('dist/assets/rock-Boulder1.json', '{"a":1}');                         // looks like a hash, but is a plain name
  await put('dist/assets/deep/folder/oak-Ab3dEf7h.glb', model);
  await put('dist/assets/sky.webp', picture); await put('dist/assets/noise.bin', picture); await put('dist/assets/sea.wgsl', text);
  await put('dist/assets/gr\u00fcn 1.json', '{}'); await put('dist/assets/odd.xyz', 'x');
  await symlink(join(home, 'secret.txt'), join(dist, 'link.txt')); await symlink(home, join(dist, 'out'));
  server = await startServer({ port: 0, host: '127.0.0.1', dist });
});
afterAll(async () => { await server.close(); await rm(home, { recursive: true, force: true }); });

/** Exactly these bytes as the request line, since every proper client tidies up a path before it sends it. */
const rawly = (path: string, method = 'GET') => new Promise<{ status: number; body: string }>((done, fail) => {
  const s = connect(server.port, '127.0.0.1', () => s.write(`${method} ${path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`));
  let all = '';
  s.on('data', (d) => { all += d.toString('latin1'); }); s.on('error', fail);
  s.on('close', () => done({ status: Number(all.split(' ')[1]), body: all.slice(all.indexOf('\r\n\r\n') + 4) }));
});
const ask = (path: string, headers: Record<string, string> = {}) => new Promise<{ status: number; headers: Record<string, any>; body: Buffer }>((done, fail) => {
  get({ port: server.port, host: '127.0.0.1', path, headers }, (res) => {
    const parts: Buffer[] = [];
    res.on('data', (d) => parts.push(d)); res.on('end', () => done({ status: res.statusCode!, headers: res.headers, body: Buffer.concat(parts) }));
  }).on('error', fail);
});

describe('files', () => {
  it('leave the folder of the game under no name at all', { timeout: LIMIT }, async () => {
    const up = ['..', '%2e%2e', '.%2e', '%2E.', '..%00', '%c0%ae%c0%ae', '%252e%252e', '..;', '....'], slash = ['/', '%2f', '%5c', '\\', '%252f', '//'];
    const paths = up.flatMap((u) => slash.flatMap((s) => [`/${u}${s}secret.txt`, `/assets/${u}${s}${u}${s}secret.txt`, `/${u}${s}${u}${s}${u}${s}${u}${s}etc/passwd`]));
    paths.push('/.env', '/%2eenv', '/.git/config', '/link.txt', '/out/secret.txt', '/out/dist/index.html', '//etc/passwd', '/etc/passwd', `/${home}/secret.txt`, 'file:///etc/passwd', '/secret.txt',
      '/assets', '/assets/', '/assets/deep', '/__proto__', '/constructor', '/index.html/', '/index.html%00.js', '/index.html/..', '/Index.html', '/%', '/%zz', '/%e0%a4%a', '*', 'http://[', '?', '/?/../secret.txt', '/#/../secret.txt');
    for (const path of paths) {
      const { status, body } = await rawly(path);
      expect([path, body.includes(SECRET) || body.includes('root:')]).toEqual([path, false]);
      if (path[0] === '/' && path[1] !== '?' && path[1] !== '#') expect([path, [400, 404].includes(status) || body.includes('Duskline')]).toEqual([path, true]);
    }
    for (const method of ['POST', 'PUT', 'DELETE', 'OPTIONS']) expect((await rawly('/index.html', method)).status).toBe(405);
  });

  it('come with the right type', { timeout: LIMIT }, async () => {
    for (const [path, type] of [
      ['/', 'text/html; charset=utf-8'], ['/index.html', 'text/html; charset=utf-8'], [`/${APP}/index-BxT3k9_a.js`, 'text/javascript; charset=utf-8'], ['/assets/rock-Boulder1.json', 'application/json'],
      ['/assets/deep/folder/oak-Ab3dEf7h.glb', 'model/gltf-binary'], ['/assets/sky.webp', 'image/webp'], ['/assets/sea.wgsl', 'text/wgsl; charset=utf-8'], ['/assets/gr%C3%BCn%201.json', 'application/json'],
      ['/assets/odd.xyz', 'application/octet-stream'], ['/assets/sky.webp?v=2', 'image/webp'],
    ]) {
      const r = await ask(path);
      expect([path, r.status, r.headers['content-type'], r.headers['x-content-type-options']]).toEqual([path, 200, type, 'nosniff']);
      expect(r.body.length).toBe(Number(r.headers['content-length']));
    }
  });

  it('travel compressed where that helps', { timeout: LIMIT }, async () => {
    const best = JAVA ? 'gzip' : 'br', open = JAVA ? gunzipSync : brotliDecompressSync;       // Java has no Brotli
    const br = await ask('/assets/sea.wgsl', { 'Accept-Encoding': 'gzip, deflate, br, zstd' });
    expect([br.headers['content-encoding'], br.headers.vary]).toEqual([best, 'Accept-Encoding']);
    expect(open(br.body).toString()).toBe(text);
    const gz = await ask('/assets/sea.wgsl', { 'Accept-Encoding': 'gzip' });
    expect(gz.headers['content-encoding']).toBe('gzip');
    expect(gunzipSync(gz.body).toString()).toBe(text);
    expect(open((await ask('/assets/deep/folder/oak-Ab3dEf7h.glb', { 'Accept-Encoding': best })).body).equals(model)).toBe(true);
    for (const how of ['', 'identity', 'br;q=0, gzip;q=0', 'deflate']) {
      const plain = await ask('/assets/sea.wgsl', { 'Accept-Encoding': how });
      expect([how, plain.headers['content-encoding'], plain.body.toString() === text]).toEqual([how, undefined, true]);
    }
    for (const path of ['/assets/noise.bin', '/assets/sky.webp', '/assets/rock-Boulder1.json']) expect((await ask(path, { 'Accept-Encoding': best })).headers['content-encoding']).toBeUndefined();
    expect((await ask('/assets/noise.bin', { 'Accept-Encoding': best })).body.equals(picture)).toBe(true);
  });

  it('are kept for good only if their name changes with their content', { timeout: LIMIT }, async () => {
    const caching = async (path: string) => (await ask(path)).headers['cache-control'];
    expect(await caching(`/${APP}/index-BxT3k9_a.js`)).toBe('public, max-age=31536000, immutable');
    for (const path of ['/', `/${APP}/licence.txt`, '/assets/rock-Boulder1.json', '/assets/sea.wgsl', '/assets/deep/folder/oak-Ab3dEf7h.glb']) expect([path, await caching(path)]).toEqual([path, 'no-cache']);
    expect((await ask('/missing.js')).headers['cache-control']).toBe('no-store');
  });

  it('are kept for good when the game asks for the version it knows', { timeout: LIMIT }, async () => {
    const assets = join(dist, 'assets'), name = 'deep/folder/oak-Ab3dEf7h.glb';
    manifest(assets, true);
    const own = await startServer({ port: 0, host: '127.0.0.1', dist }), base = `http://127.0.0.1:${own.port}/assets/`;
    const caching = async (url: string) => { const r = await fetch(url); await r.arrayBuffer(); return r.headers.get('cache-control'); };
    const files = await openFiles(base), url = files.url(name);
    expect(url).toMatch(/\/oak-Ab3dEf7h\.glb\?v=[\w-]{10}$/);
    expect(Buffer.from(await files.bytes(name)).equals(model)).toBe(true);
    expect([files.progress(), files.has('sky.webp'), files.has('other.webp')]).toEqual([1, true, false]);
    expect(await caching(url)).toBe('public, max-age=31536000, immutable');
    expect(await caching(url.replace(/.$/, (c) => (c === 'x' ? 'y' : 'x')))).toBe('no-cache');      // a page from before an update must not keep the new file under the old version
    expect(await caching(files.url('manifest.json'))).toBe('no-cache');
    manifest(assets);                                                               // sizes only, for places that serve the files in their own way
    const plain = await openFiles(base);
    expect(plain.url(name)).toBe(base + name);
    expect(Buffer.from(await plain.bytes(name)).equals(model)).toBe(true);
    await rm(join(assets, 'manifest.json'));
    expect((await openFiles(base)).url(name)).toBe(base + name);
    await own.close();
  });

  it('are not sent again while they are the same', { timeout: LIMIT }, async () => {
    const first = await ask('/assets/sea.wgsl'), tag = first.headers.etag;
    expect(tag).toMatch(/^W\/"[\w-]{22}"$/);
    for (const known of [tag, tag.slice(2), `"other", ${tag}`, '*']) {
      const r = await ask('/assets/sea.wgsl', { 'If-None-Match': known, 'Accept-Encoding': 'br' });
      expect([known, r.status, r.body.length, r.headers.etag]).toEqual([known, 304, 0, tag]);
    }
    expect((await ask('/assets/sea.wgsl', { 'If-None-Match': 'W/"other"' })).status).toBe(200);
    // A new build while the server runs: changed files are seen at once, new ones after a moment.
    await writeFile(join(dist, 'assets/sea.wgsl'), `${text}// deeper\n`); await utimes(join(dist, 'assets/sea.wgsl'), new Date(), new Date(Date.now() + 5000));
    const next = await ask('/assets/sea.wgsl', { 'If-None-Match': tag, 'Accept-Encoding': 'gzip' });
    expect(next.status).toBe(200);
    expect(gunzipSync(next.body).toString()).toContain('deeper');
    await writeFile(join(dist, 'assets/new.json'), '{}');
    await new Promise((done) => { setTimeout(done, 2100); });
    expect((await ask('/assets/new.json')).status).toBe(200);
    await rm(join(dist, 'assets/new.json'));
    expect((await ask('/assets/new.json')).status).toBe(404);
  });

  it('answer HEAD without a body, and a folder that is not there with a hint', { timeout: LIMIT }, async () => {
    const { status, body } = await rawly('/assets/sea.wgsl', 'HEAD');
    expect([status, body]).toEqual([200, '']);
    const empty = await startServer({ port: 0, host: '127.0.0.1', dist: join(home, 'nothing') });
    try {
      const r = await fetch(`http://127.0.0.1:${empty.port}/`);
      expect([r.status, await r.text()]).toEqual([503, 'The game is not built yet. Run "npm run build", then reload.\n']);
      expect((await fetch(`http://127.0.0.1:${empty.port}/health`)).status).toBe(200);
    } finally { await empty.close(); }
  });
});
