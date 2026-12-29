"""Makes the far picture of a tree solid. The lowest quarter of a tree's leaf picture holds the whole tree seen from six sides, and some were stored half transparent: whoever cuts them out at 45 % sees loose dots.
Only the alpha of that quarter is stretched; the colours stay the very bytes they were.
  python3 tools/far_alpha.py [--write] public/assets/models/cypress_b.glb ..."""
import io, json, struct, sys
import numpy as np
from PIL import Image

def chunks(r):
    at, out = 12, []
    while at < len(r):
        n = struct.unpack('<I', r[at + 4:at + 8])[0]; out.append((r[at:at + 4], r[at + 8:at + 8 + n])); at += 8 + n + (n & 1)
    return out

def riff(cs):
    body = b'WEBP' + b''.join(k + struct.pack('<I', len(d)) + d + b'\0' * (len(d) & 1) for k, d in cs); return b'RIFF' + struct.pack('<I', len(body)) + body

def solid(raw):
    """The picture with a solid lowest quarter, or None if it is so already or holds something else."""
    cs = chunks(raw); im = Image.open(io.BytesIO(raw))
    if [k for k, _ in cs] != [b'VP8X', b'ALPH', b'VP8 ']: return None
    rgba = np.array(im.convert('RGBA')); a = rgba[..., 3]; at = a.shape[0] * 3 // 4; far = a[at:]; top = int(far.max())
    if not 40 < top < 250 or (far[far > 8] == top).mean() < 0.5: return None
    a = a.copy(); a[at:] = np.minimum(255, np.round(far * (255 / top))); rgba[..., 3] = a; buf = io.BytesIO(); Image.fromarray(rgba).save(buf, 'WEBP', quality=1, alpha_quality=100, method=6)
    out = riff([(k, dict(chunks(buf.getvalue()))[b'ALPH'] if k == b'ALPH' else d) for k, d in cs]); now = np.array(Image.open(io.BytesIO(out)))
    assert (now[..., 3] == a).all() and (now[..., :3] == np.array(im)[..., :3]).all(); return top, out

def main(args):
    write = '--write' in args
    for p in (x for x in args if x != '--write'):
        b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); data = b[28 + n:]; views = [data[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']] for v in j['bufferViews']]; hit = False
        if not any('LOD3' in x.get('name', '') for x in j['nodes']): continue
        for im in j.get('images', []):
            if im['mimeType'] != 'image/webp': continue
            done = solid(views[im['bufferView']])
            if done: hit = True; views[im['bufferView']] = done[1]; print(f"{p}: {im.get('name')} was {done[0]} of 255")
        if not (hit and write): continue
        out = b''
        for v, d in zip(j['bufferViews'], views):
            out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(d); out += d
        out += b'\0' * (-len(out) % 4); j['buffers'][0]['byteLength'] = len(out); t = json.dumps(j, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4)
        open(p, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(t) + len(out), len(t), 0x4E4F534A) + t + struct.pack('<II', len(out), 0x004E4942) + out)

main(sys.argv[1:])
