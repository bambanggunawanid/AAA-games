"""Ears for a machine without speakers: loudness, peaks, clicks, DC, spectral balance and a readable spectrogram.

    /opt/blenv/bin/python art/audio/look.py in.wav [more.wav ...] --out sheet.png [--t0 0 --t1 10] [--fmin 40 --fmax 18000]
"""
from __future__ import annotations
import argparse, os, wave
import numpy as np
from scipy import signal
from PIL import Image, ImageDraw, ImageFont

BANDS = ((20, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))


# ---------------------------------------------------------------- files
def read_wav(path):
    """Returns (float64 array [n, channels], sample rate). Reads 16/24-bit and 32-bit float files."""
    raw = open(path, "rb").read()
    pos, fmt, data = 12, None, b""
    while pos + 8 <= len(raw):
        tag, size = raw[pos:pos + 4], int.from_bytes(raw[pos + 4:pos + 8], "little")
        body = raw[pos + 8:pos + 8 + size]
        if tag == b"fmt ":
            fmt = (int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little"),
                   int.from_bytes(body[4:8], "little"), int.from_bytes(body[14:16], "little"), body)
        elif tag == b"data":
            data = body
        pos += 8 + size + (size & 1)
    kind, ch, sr, bits, body = fmt
    if kind == 0xFFFE:
        kind = int.from_bytes(body[24:26], "little")
    if kind == 3:
        x = np.frombuffer(data, "<f4").astype(np.float64)
    elif bits == 16:
        x = np.frombuffer(data, "<i2") / 32768.0
    elif bits == 24:
        b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8) / 8388608.0
    else:
        x = np.frombuffer(data, "<i4") / 2147483648.0
    return x[: len(x) // ch * ch].reshape(-1, ch), sr


def write_wav(path, x, sr=48000, bits=24):
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1]); w.setsampwidth(bits // 8); w.setframerate(sr)
        if bits == 16:
            w.writeframes(np.round(x * 32767).astype("<i2").tobytes())
        else:
            i = np.round(x * 8388607).astype("<i4").reshape(-1)
            w.writeframes(np.ascontiguousarray(i).view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


# ---------------------------------------------------------------- measures
def k_weight(x, sr):
    """BS.1770 pre-filter, designed for any sample rate."""
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr); vh = 10 ** (g / 20); vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a1 = [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr); a0 = 1 + k / q + k * k
    b2, a2 = [1, -2, 1], [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)


def _blocks(x, sr, win, hop):
    p = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), k_weight(x, sr) ** 2]), axis=0)
    n, h = int(win * sr), int(hop * sr)
    if len(x) < n:
        return np.array([p[-1].sum() / max(len(x), 1)]), np.array([len(x) / sr / 2])
    i = np.arange(0, len(x) - n + 1, h)
    return ((p[i + n] - p[i]) / n).sum(axis=1), (i + n / 2) / sr


def lufs(x, sr=48000):
    """Integrated loudness with the two gates."""
    x = x if x.ndim == 2 else x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    e, _ = _blocks(x, sr, 0.4, 0.1)
    l = -0.691 + 10 * np.log10(e + 1e-15)
    e = e[l > -70]
    if not len(e):
        return -120.0
    gate = -0.691 + 10 * np.log10(e.mean()) - 10
    e = e[-0.691 + 10 * np.log10(e) > gate]
    return float(-0.691 + 10 * np.log10(e.mean()))


def short_term(x, sr=48000, win=0.4, hop=0.05):
    x = x if x.ndim == 2 else x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    e, t = _blocks(x, sr, win, hop)
    return t, -0.691 + 10 * np.log10(e + 1e-12)


def true_peak(x):
    y = signal.resample_poly(x, 4, 1, axis=0) if len(x) < 48000 * 200 else x
    return float(20 * np.log10(max(np.abs(y).max(), np.abs(x).max()) + 1e-12))


def bands(x, sr=48000):
    m = x.mean(axis=1) if x.ndim == 2 else x
    f, p = signal.welch(m, sr, nperseg=min(8192, len(m)))
    tot = p.sum() + 1e-30
    return [10 * np.log10(p[(f >= a) & (f < b)].sum() / tot + 1e-12) for a, b in BANDS]


def clicks(x, sr=48000, k=9.0):
    """Sample steps that stand far out of their surroundings: returns times (s). Noise-like material rarely exceeds k = 9."""
    m = x if x.ndim == 1 else x[:, np.argmax(np.abs(x).max(axis=0))]
    d = np.abs(np.diff(m, 3))
    loc = np.sqrt(signal.fftconvolve(d * d, np.ones(961) / 961, "same").clip(1e-14))
    i = np.nonzero((d > k * loc) & (d > 2e-3))[0]
    if not len(i):
        return []
    keep = [i[0]]
    for j in i[1:]:
        if j - keep[-1] > sr * 0.004:
            keep.append(j)
    return [round(j / sr, 4) for j in keep]


def report(x, sr=48000, name=""):
    x = x if x.ndim == 2 else x[:, None]
    b = " ".join(f"{v:5.0f}" for v in bands(x, sr))
    c = clicks(x, sr)
    return (f"{name:<22} {len(x) / sr:6.2f}s  {lufs(x, sr):6.1f} LUFS  peak {true_peak(x):6.2f} dBTP  "
            f"dc {np.abs(x.mean(axis=0)).max():.1e}  bands {b}  steps {len(c)}{' at ' + str(c[:6]) if c else ''}")


# ---------------------------------------------------------------- picture
_STOPS = np.array([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97],
                   [254, 194, 135], [252, 253, 191]], float)


def colour(v):
    v = np.clip(v, 0, 1) * (len(_STOPS) - 1)
    i = np.minimum(v.astype(int), len(_STOPS) - 2)
    f = (v - i)[..., None]
    return (_STOPS[i] * (1 - f) + _STOPS[i + 1] * f).astype(np.uint8)


def _font(size=13):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def panel(x, sr=48000, title="", width=1500, height=420, fmin=40, fmax=18000, span=80, nfft=4096, top=None, marks=()):
    """Waveform strip, log-frequency spectrogram, long-term spectrum on the right, short-term loudness as a line."""
    x = x if x.ndim == 2 else x[:, None]
    m = x.mean(axis=1)
    right, left, wave_h = 210, 56, 56
    w, h = width - left - right, height - wave_h - 46
    hop = max(1, int(len(m) / w / 2) or 1)
    hop = min(hop, nfft // 2)
    f, t, s = signal.stft(m, sr, nperseg=nfft, noverlap=nfft - hop, window="hann", boundary="zeros")
    db = 20 * np.log10(np.abs(s) + 1e-9)
    fy = fmin * (fmax / fmin) ** (np.arange(h)[::-1] / (h - 1))
    fi = np.interp(fy, f, np.arange(len(f)))
    lo = np.clip(fi.astype(int), 0, len(f) - 2); a = (fi - lo)[:, None]
    g = db[lo] * (1 - a) + db[lo + 1] * a
    ti = np.clip(np.linspace(0, g.shape[1] - 1, w), 0, g.shape[1] - 1).astype(int)
    if g.shape[1] > w:                                             # keep short events visible when shrinking
        edges = np.linspace(0, g.shape[1], w + 1).astype(int)
        g = np.maximum.reduceat(g, np.minimum(edges[:-1], g.shape[1] - 1), axis=1)
    else:
        g = g[:, ti]
    top = np.percentile(g, 99.9) + 3 if top is None else top
    img = Image.new("RGB", (width, height), (16, 16, 20))
    d, font, small = ImageDraw.Draw(img), _font(14), _font(11)
    img.paste(Image.fromarray(colour((g - top + span) / span)), (left, wave_h + 24))
    e = np.linspace(0, len(m), w + 1).astype(int)
    hi, lo_ = np.maximum.reduceat(m, np.minimum(e[:-1], len(m) - 1)), np.minimum.reduceat(m, np.minimum(e[:-1], len(m) - 1))
    mid, amp = 24 + wave_h / 2, wave_h / 2 - 2
    for i in range(w):
        d.line((left + i, mid - hi[i] * amp, left + i, mid - lo_[i] * amp), fill=(120, 170, 220))
    d.text((left, 4), f"{title}   {lufs(x, sr):.1f} LUFS   peak {true_peak(x):.1f} dBTP", font=font, fill=(235, 235, 235))
    for fr in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if fmin <= fr <= fmax:
            y = wave_h + 24 + (h - 1) * (1 - np.log(fr / fmin) / np.log(fmax / fmin))
            d.line((left - 4, y, left, y), fill=(200, 200, 200)); d.line((left, y, left + w, y), fill=(60, 60, 70))
            d.text((6, y - 7), f"{fr // 1000}k" if fr >= 1000 else str(fr), font=small, fill=(200, 200, 200))
    dur = len(m) / sr
    step = next(q for q in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 60) if dur / q <= 16)
    for k in range(int(dur / step) + 1):
        xx = left + w * k * step / dur
        d.line((xx, wave_h + 24 + h, xx, wave_h + 28 + h), fill=(200, 200, 200))
        d.text((xx + 2, wave_h + 26 + h), f"{k * step:g}", font=small, fill=(200, 200, 200))
    for mk in marks:
        xx = left + w * mk / dur
        d.line((xx, 24, xx, wave_h + 24 + h), fill=(90, 220, 140))
    tt, st = short_term(x, sr, 0.1 if dur < 4 else 0.4, dur / w)
    pts = [(left + w * a_ / dur, wave_h + 24 + h * (1 - np.clip((b_ + 60) / 60, 0, 1))) for a_, b_ in zip(tt, st)]
    if len(pts) > 1:
        d.line(pts, fill=(110, 240, 255))
    ff, p = signal.welch(m, sr, nperseg=min(nfft * 2, len(m)))
    y3 = np.arange(h)
    lt = np.array([10 * np.log10(p[(ff >= c / 1.06) & (ff < c * 1.06 + ff[1])].mean() * c + 1e-14) for c in fy])   # per octave: pink is flat
    lt -= lt.max()
    x0 = left + w + 14
    for q in (0, -12, -24, -36, -48):
        xx = x0 + (right - 24) * (1 + q / 54)
        d.line((xx, wave_h + 24, xx, wave_h + 24 + h), fill=(50, 50, 58)); d.text((xx - 8, wave_h + 26 + h), str(q), font=small, fill=(150, 150, 150))
    d.line([(x0 + (right - 24) * (1 + np.clip(v, -54, 0) / 54), wave_h + 24 + yy) for yy, v in zip(y3, lt)], fill=(255, 200, 90), width=2)
    return img


def sheet(items, out, **kw):
    """items = [(title, array, sr) ...], stacked top to bottom."""
    ims = [panel(x, sr, title, **kw) for title, x, sr in items]
    img = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims)))
    y = 0
    for i in ims:
        img.paste(i, (0, y)); y += i.height
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    img.save(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("files", nargs="+"); a.add_argument("--out"); a.add_argument("--t0", type=float, default=0); a.add_argument("--t1", type=float, default=0)
    a.add_argument("--fmin", type=float, default=40); a.add_argument("--fmax", type=float, default=18000); a.add_argument("--span", type=float, default=80)
    a.add_argument("--nfft", type=int, default=4096); a.add_argument("--height", type=int, default=420); a.add_argument("--width", type=int, default=1500)
    o = a.parse_args()
    items = []
    for f in o.files:
        x, sr = read_wav(f)
        x = x[int(o.t0 * sr): int(o.t1 * sr) if o.t1 else None]
        items.append((os.path.basename(f), x, sr)); print(report(x, sr, os.path.basename(f)))
    if o.out:
        sheet(items, o.out, fmin=o.fmin, fmax=o.fmax, span=o.span, nfft=o.nfft, height=o.height, width=o.width)
