"""Paints the far picture of a tree from its finest shape: colours, normals and roughness of the lowest quarter of its leaf pictures, for each of the six cards of LOD3. The outline (alpha) stays as it is.
cypress_b came without it: where its crowns should have been there were only the smeared edges of its twigs.
  python3 tools/far_paint.py public/assets/models/cypress_b.glb [--like public/assets/models/cypress_a.glb]        how dark a crown is inside, taken from another tree"""
import io, json, struct, sys
import numpy as np
from PIL import Image, ImageFilter

TYPES = {5120: ('i1', 127), 5121: ('u1', 255), 5122: ('<i2', 32767), 5123: ('<u2', 65535), 5125: ('<u4', 1), 5126: ('<f4', 1)}
WIDE = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

class Glb:
    def __init__(self, path):
        d = open(path, 'rb').read(); n = struct.unpack('<I', d[12:16])[0]; self.j = json.loads(d[20:20 + n]); b = d[28 + n:]
        self.views = [b[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']] for v in self.j['bufferViews']]
    def read(self, i):
        a = self.j['accessors'][i]; t, top = TYPES[a['componentType']]; k = WIDE[a['type']]; x = np.frombuffer(self.views[a['bufferView']], t, a['count'] * k, a.get('byteOffset', 0)).reshape(-1, k); return x / top if a.get('normalized') else x
    def picture(self, i): return Image.open(io.BytesIO(self.views[self.j['images'][i]['bufferView']]))
    def maps(self, material):
        m = self.j['materials'][material]; p = m['pbrMetallicRoughness']; src = lambda t: self.j['textures'][t['index']]; of = lambda t: src(t).get('source', src(t).get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
        return of(p['baseColorTexture']), of(m['normalTexture']), of(p['metallicRoughnessTexture'])
    def prims(self, lod):
        for p in self.j['meshes'][next(x for x in self.j['nodes'] if x['name'].endswith(lod))['mesh']]['primitives']: yield p['material'], {k: self.read(v) for k, v in p['attributes'].items()}, self.read(p['indices']).ravel().reshape(-1, 3)
    def write(self, path):
        out = b''
        for v, d in zip(self.j['bufferViews'], self.views): out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(d); out += d
        out += b'\0' * (-len(out) % 4); self.j['buffers'][0]['byteLength'] = len(out); t = json.dumps(self.j, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4)
        open(path, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(t) + len(out), len(t), 0x4E4F534A) + t + struct.pack('<II', len(out), 0x004E4942) + out)

unit = lambda x: x / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))

def cloud(g, many):
    """Points all over the finest shape with everything that is known there; holes between the leaves are left out."""
    rng = np.random.default_rng(1); out = []
    for mat, a, tri in g.prims('LOD0'):
        P, N, U, T = a['POSITION'], a['NORMAL'], a['TEXCOORD_0'], a['TANGENT']; e1, e2 = P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]; area = np.linalg.norm(np.cross(e1, e2), axis=1); t = tri[rng.choice(len(tri), many, p=area / area.sum())]
        r = np.sqrt(rng.random(many)); s = rng.random(many); w = np.stack([1 - r, r * (1 - s), r * s], 1)[..., None]; mix = lambda x: (x[t] * w).sum(1); uv = mix(U)
        base, normal, orm = (np.array(g.picture(i)) for i in g.maps(mat)); at = lambda m: m[(uv[:, 1] % 1 * m.shape[0]).astype(int) % m.shape[0], (uv[:, 0] % 1 * m.shape[1]).astype(int) % m.shape[1]]
        n, tan = unit(mix(N)), mix(T); tt = unit(tan[:, :3]); bt = np.cross(n, tt) * np.sign(tan[:, 3:]); b = at(normal)[:, :3] / 127.5 - 1; full = unit(tt * b[:, :1] + bt * b[:, 1:2] + n * b[:, 2:3]); c = at(base); keep = c[:, 3] > 115 if c.shape[1] > 3 else np.ones(many, bool); crown = c.shape[1] > 3
        out.append([x[keep] for x in (mix(P), full, c[:, :3].astype(float), at(orm)[:, :3].astype(float), np.full(many, crown))])
    return [np.concatenate(x) for x in zip(*out)]

def spread(img, known):
    """Fills what is not known from its neighbourhood, from fine to coarse."""
    levels = [(img * known[..., None], known.astype(float))]
    while min(levels[-1][1].shape) > 1: c, k = levels[-1]; h, w = k.shape[0] // 2, k.shape[1] // 2; levels.append((c[:h * 2, :w * 2].reshape(h, 2, w, 2, -1).sum((1, 3)), k[:h * 2, :w * 2].reshape(h, 2, w, 2).sum((1, 3))))
    c, k = levels[-1]; now = c / np.maximum(k, 1e-9)[..., None]
    for c, k in reversed(levels[:-1]): h, w = k.shape; up = now[np.minimum(np.arange(h) // 2, now.shape[0] - 1)][:, np.minimum(np.arange(w) // 2, now.shape[1] - 1)]; f = np.minimum(1, k)[..., None]; now = np.where(k[..., None] > 0, c / np.maximum(k, 1e-9)[..., None], up) * f + up * (1 - f)
    return now

def chunks(r):
    at, out = 12, []
    while at < len(r): n = struct.unpack('<I', r[at + 4:at + 8])[0]; out.append((r[at:at + 4], r[at + 8:at + 8 + n])); at += 8 + n + (n & 1)
    return out

def main(path, like):
    g = Glb(path); mat, a, tri = next(iter(g.prims('LOD3'))); ids = g.maps(mat); base = g.picture(ids[0]).convert('RGBA'); size = base.size[0]; P, N, C, O, crown = cloud(g, 6_000_000); shape = (size, size)
    colour, normal, orm, known, leafy = np.zeros((*shape, 3)), np.zeros((*shape, 3)), np.zeros((*shape, 3)), np.zeros(shape, bool), np.zeros(shape, bool)
    for q in range(0, len(a['POSITION']), 4):
        p, uv, n, tan = a['POSITION'][q:q + 4], a['TEXCOORD_0'][q:q + 4] * size, unit(a['NORMAL'][q]), a['TANGENT'][q]; right, up = p[1] - p[0], p[2] - p[0]; d = P - p[0]; u, v = d @ right / (right @ right), d @ up / (up @ up); ok = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        x = (uv[0, 0] + u[ok] * (uv[1, 0] - uv[0, 0])).astype(int); y = (uv[0, 1] + v[ok] * (uv[2, 1] - uv[0, 1])).astype(int); depth = d[ok] @ n; cell = y * size + x; order = np.lexsort((-depth, cell)); cell = cell[order]; first = np.r_[True, cell[1:] != cell[:-1]]; pick = np.flatnonzero(ok)[order[first]]; to = np.unravel_index(cell[first], shape)
        t = unit(tan[:3]); b = np.cross(n, t) * np.sign(tan[3]); m = N[pick]; m = np.where((m @ n)[:, None] < 0, m - 2 * (m @ n)[:, None] * n, m)            # leaves are seen from both sides
        colour[to] = C[pick]; normal[to] = np.stack([m @ t, m @ b, m @ n], 1); orm[to] = O[pick]; known[to] = True; leafy[to] = crown[pick]
    at = size * 3 // 4; line = np.array(base)[at:, :, 3] > 115; cover = (known[at:] & line).sum() / line.sum(); print(f'{path}: {cover:.0%} of the outline is painted, the rest from beside it')
    if like:
        o = Glb(like); m2 = o.maps(next(iter(o.prims('LOD3')))[0]); al = np.array(o.picture(m2[0]).convert('RGBA')); green = (al[..., 3] > 60) & (al[..., 1] > al[..., 0] + 8.0); green[:at] = False; theirs = np.array(o.picture(m2[2]).convert('RGB').resize(shape)); own = np.array(al[..., :3])
        orm[leafy, 0] *= theirs[green][:, 0].mean() / orm[leafy, 0].mean(); colour[leafy] *= own[green].mean(0) / colour[leafy].mean(0)
    done = []
    for i, m in zip(ids, (colour, normal * 127.5 + 127.5, orm)):
        im = g.picture(i); s = im.size[0]; old = np.array(im.convert('RGB')).astype(float); k = size // s; lo = at // k; part, kn = m[at:], known[at:].astype(float)
        if k > 1: h, w = part.shape[0] // k, s; part = (part * kn[..., None]).reshape(h, k, w, k, 3).sum((1, 3)); n = kn.reshape(h, k, w, k).sum((1, 3)); part = part / np.maximum(1, n)[..., None]; kn = (n > 0).astype(float)
        old[lo:] = np.clip(spread(part, kn), 0, 255); done.append(Image.fromarray(np.round(old).astype('uint8')))
    buf = io.BytesIO(); done[0].save(buf, 'WEBP', quality=93, method=6); fresh = dict(chunks(buf.getvalue()))[b'VP8 ']; view = lambda i: g.j['images'][i]['bufferView']
    body = b'WEBP' + b''.join(k + struct.pack('<I', len(d)) + d + b'\0' * (len(d) & 1) for k, d in ((k, fresh if k == b'VP8 ' else d) for k, d in chunks(g.views[view(ids[0])]))); g.views[view(ids[0])] = b'RIFF' + struct.pack('<I', len(body)) + body
    for i, im in zip(ids[1:], done[1:]): buf = io.BytesIO(); im.save(buf, 'JPEG', quality=93, subsampling=0); g.views[view(i)] = buf.getvalue()
    g.write(path)

args = sys.argv[1:]; like = args[args.index('--like') + 1] if '--like' in args else ''; main(args[0], like)
