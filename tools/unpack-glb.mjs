import { readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

/** One .glb into a .gltf whose buffer holds geometry and animation only, and one file per picture. */
export function unpack(path, dir) {
  const b = readFileSync(path), n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n).toString('utf8')), bin = b.subarray(28 + n, 28 + n + b.readUInt32LE(20 + n)), name = basename(path, '.glb');
  const pictures = new Set(); (j.images ?? []).forEach((im, i) => {
    if (im.bufferView === undefined) return; const v = j.bufferViews[im.bufferView], file = `${name}.${i}.${{ 'image/webp': 'webp', 'image/jpeg': 'jpg', 'image/png': 'png' }[im.mimeType]}`;
    writeFileSync(join(dir, file), bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength)); pictures.add(im.bufferView); delete im.bufferView; im.uri = file;
  });
  const parts = [], map = new Map(); let at = 0;
  j.bufferViews = j.bufferViews.filter((v, i) => { if (pictures.has(i)) return false; map.set(i, map.size); const d = bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), pad = (4 - (d.length & 3)) & 3; parts.push(d, Buffer.alloc(pad)); v.byteOffset = at; v.buffer = 0; at += d.length + pad; return true; });
  for (const a of j.accessors ?? []) { if (a.bufferView !== undefined) a.bufferView = map.get(a.bufferView); if (a.sparse) for (const k of ['indices', 'values']) a.sparse[k].bufferView = map.get(a.sparse[k].bufferView); }
  j.buffers = [{ byteLength: at, uri: `data:application/octet-stream;base64,${Buffer.concat(parts).toString('base64')}` }];
  writeFileSync(join(dir, `${name}.gltf`), JSON.stringify(j)); return j;
}
