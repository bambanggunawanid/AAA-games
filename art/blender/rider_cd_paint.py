"""Paint for gloves, pads, wrist guards, shoes and socks of Otto and Pip: the finish of rider_a's gear with other colours, plus the new pieces."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw
import rider_gear as Gr, rider_skin as Sk, rider_cd_skin as Cs


def _hook(C):
    real = C.save; box = {}
    def keep(name, **kw): box.update(kw)
    C.save = keep; return real, box


def gloves(C, name, P, fr, otto):
    real, kw = _hook(C); Sk.paint_gloves(C, name, P, fr); X = C.X; ss = X.smoothstep; n1, n2, n3 = C.noise(1.6, 1), C.noise(7, 2, 2), C.noise(46, 3, 3); i = C.sel("hand", "strap", "strap2", "binding")
    lum = C.col[i].mean(1, keepdims=True)
    if otto:                                                           # brown work leather instead of black knit
        C.col[i] = np.clip(0.55 * C.col[i] + lum * np.array([1.28, 0.92, 0.62]) * 0.95, 0, 1); C.rough[i] = np.clip(C.rough[i] - 0.10, 0.4, 1); k = C.sel("hand"); C.col[k] *= (1 + 0.16 * n3[k])[:, None]
    else: C.col[i] = np.clip(C.col[i] * np.array([0.92, 1.0, 1.10]) * 1.15, 0, 1)
    k = C.sel("strap2")
    if len(k): u, v = C.st[k, 0], C.st[k, 1]; web = np.sin(u * 2 * np.pi * 110) * np.sin(v * 2 * np.pi * 9 + (np.floor(u * 220) % 2) * np.pi); C.col[k] = np.array([0.150, 0.155, 0.170]) * (1 + 0.12 * web + 0.10 * n2[k])[:, None]; C.h[k] += 0.00012 * web; C.rough[k] = 0.75; tab = ss(0.885, 0.890, u); C.h[k] += 0.0006 * tab; C.col[k] = C.col[k] * (1 - 0.85 * tab[:, None]) + 0.85 * tab[:, None] * np.array([0.90, 0.44, 0.38])
    for nm, col in (("plate", (0.165, 0.172, 0.190)), ("plate_back", (0.150, 0.158, 0.176))):
        k = C.sel(nm)
        if not len(k): continue
        u, v = C.st[k, 0], C.st[k, 1]; e = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)); scr = ss(0.1, 0.75, X.noise3(C.pos[k] * (1, 1, 0.12), 0.0040, 17, 3)) * (1.0 if nm == "plate" else 0.35) * ss(0.05, 0.25, e); C.col[k] = np.array(col) * (1 + 0.10 * n3[k])[:, None] * (1 - 0.55 * scr[:, None]) + 0.55 * scr[:, None] * np.array([0.46, 0.45, 0.44]); C.rough[k] = 0.42 + 0.30 * scr; C.h[k] += -0.00014 * scr + 0.0008 * (np.exp(-((np.abs(u - 0.5) - 0.20) / 0.035) ** 2)) * ss(0.12, 0.2, v) * ss(0.88, 0.8, v); C.ao[k] = 0.55 + 0.45 * ss(0.0, 0.10, e)
        for cy in (0.16, 0.84): d = np.hypot((u - 0.5) * 0.045, (v - cy) * 0.10); on = ss(0.0050, 0.0044, d); C.col[k] = C.col[k] * (1 - on[:, None]) + on[:, None] * np.array([0.60, 0.60, 0.60]); C.metal[k] = np.maximum(C.metal[k], 0.9 * on); C.rough[k] = C.rough[k] * (1 - on) + 0.35 * on; C.h[k] += 0.0008 * on
        if nm == "plate_back":                                         # coral bolt of lightning
            q = np.stack([(u - 0.5) * 0.62, (v - 0.5) * 1.5], 1); a = q[:, 1]; line = np.where(np.abs(a) < 0.05, 0.10 * np.sign(a) * 0, 0) + 0.10 * a + 0.05 * np.where(a > 0, 1, -1) * ss(0.02, 0.0, np.abs(a) - 0.03); w = 0.055 * (1 - np.abs(a) / 0.36); on = ss(0.004, -0.004, np.abs(q[:, 0] - line) - w) * (np.abs(a) < 0.36); C.col[k] = C.col[k] * (1 - on[:, None]) + on[:, None] * np.array([0.92, 0.40, 0.33]); C.rough[k] -= 0.05 * on
    k = C.sel("pad")
    if len(k):
        u, v = np.clip(C.st[k, 0], 0, 1), C.st[k, 1]; z = v * 0.168; rib = np.sin(u * 2 * np.pi * 95); band = ss(0.018, 0.0165, np.minimum(z, 0.168 - z)); C.col[k] = np.array([0.150, 0.150, 0.158]) * (1 + 0.10 * rib + 0.10 * n2[k] + 0.12 * n3[k])[:, None]; C.h[k] += 0.00030 * rib + 0.0010 * band; C.rough[k] = 0.92; C.ao[k] = 1
        for c in (0.036, 0.128): s = ss(0.0125, 0.0118, np.abs(z - c)); web = np.sin(u * 2 * np.pi * 160) * np.sin(z * 2 * np.pi / 0.0026); C.col[k] = C.col[k] * (1 - s[:, None]) + s[:, None] * (np.array([0.105, 0.105, 0.112]) * (1 + 0.14 * web)[:, None]); C.h[k] += 0.0011 * s + 0.0001 * web * s; ln = np.exp(-((np.abs(z - c) - 0.0085) / 0.0009) ** 2); C.col[k] = C.col[k] * (1 - 0.7 * ln[:, None]) + 0.7 * ln[:, None] * np.array([0.78, 0.46, 0.16])
    k = C.sel("cap")
    if len(k):
        x, y = (C.st[k, 0] - 0.5) * 2 / 0.97, (C.st[k, 1] - 0.5) * 2 / 0.97; r = (np.abs(x) ** 3.1 + np.abs(y) ** 3.1) ** (1 / 3.1); hard = ss(0.846, 0.838, r); foam = np.array([0.120, 0.118, 0.122]) * (1 + 0.12 * n1[k])[:, None]; shell = np.array([0.235, 0.232, 0.230]) * (1 + 0.08 * n3[k])[:, None]; stripe = ss(0.012, 0.0, np.abs(np.abs(y + 0.05) - 0.44) - 0.055); shell = shell * (1 - stripe[:, None]) + stripe[:, None] * np.array([0.86, 0.60, 0.16]); C.h[k] += hard * (0.0010 * ss(0.03, 0.0, np.abs(np.abs(y + 0.05) - 0.44) - 0.06) - 0.0012 * np.exp(-((np.abs(np.abs(y + 0.05) - 0.44) - 0.085) / 0.02) ** 2)); q = np.c_[x * 0.058, y * 0.080, 0 * x]; g = ss(-0.05, 0.60, X.noise3(q * (1, 0.10, 1), 0.0030, 41, 3)) * ss(0.70, 0.15, np.hypot(x, y * 0.9 + 0.12)) + 0.35 * ss(0.35, 0.8, X.noise3(q, 0.012, 43, 3)); g = np.clip(g, 0, 1); shell = shell * (1 - 0.62 * g[:, None]) + 0.62 * g[:, None] * np.array([0.58, 0.55, 0.50]); C.col[k] = foam * (1 - hard[:, None]) + shell * hard[:, None]; C.rough[k] = 0.92 * (1 - hard) + hard * (0.40 + 0.35 * g); C.h[k] += -0.00022 * g * hard + 0.00010 * n1[k] * (1 - hard); C.ao[k] = 1 - 0.55 * np.exp(-((r - 0.850) / 0.020) ** 2) - 0.3 * ss(0.93, 1.0, r)
        for sx in (-0.58, 0.58):
            for sy in (-0.70, 0.62): d = np.hypot((x - sx) * 0.058, (y - sy) * 0.080); on = ss(0.0048, 0.0042, d); C.col[k] = C.col[k] * (1 - on[:, None]) + on[:, None] * np.array([0.62, 0.60, 0.57]); C.metal[k] = np.maximum(C.metal[k], 0.9 * on); C.rough[k] = C.rough[k] * (1 - on) + 0.38 * on; C.h[k] += 0.0008 * on
    C.col = np.clip(C.col, 0, 1); C.metal = np.clip(C.metal, 0, 1); return real(name, tint=False, q_base=88, q_normal=85, q_orm=80, orm_size=512)


def shoes(C, name, otto):
    real, kw = _hook(C); Gr.paint_shoe(C, name); X = C.X; ss = X.smoothstep; n2, n3 = C.noise(7, 2, 2), C.noise(46, 3, 3); i = C.sel("wall"); lum = C.col[i].mean(1, keepdims=True) / 0.46; v = C.st[i, 1] / 0.9
    if otto: C.col[i] = np.clip(lum * np.array([0.215, 0.205, 0.200]), 0, 1); on = ss(0.52, 0.55, v) * ss(0.70, 0.67, v); C.col[i] = C.col[i] * (1 - 0.8 * on[:, None]) + 0.8 * on[:, None] * lum * np.array([0.66, 0.42, 0.15])
    else:
        C.col[i] = np.clip(lum * np.array([0.90, 0.875, 0.82]), 0, 1); on = ss(0.50, 0.53, v) * ss(0.66, 0.63, v); C.col[i] = C.col[i] * (1 - on[:, None]) + on[:, None] * lum * np.array([0.30, 0.62, 0.60])
        k = C.sel("upper"); road = (1 - C.alpha[k]) * (C.col[k].mean(1) > 0.6) * (np.abs(C.st[k, 1] - 0.4) < 0.42); C.col[k] = C.col[k] * (1 - 0.9 * road[:, None]) + 0.9 * road[:, None] * np.array([0.90, 0.40, 0.34]) * (0.95 + 0.08 * n2[k])[:, None]; C.rough[k] = np.clip(C.rough[k] - 0.18, 0.4, 1)
    k = C.sel("longsock"); u, v = C.st[k, 0], np.clip(C.st[k, 1], 0, 1); rib = np.abs(np.sin(u * np.pi * 96)); knit = np.sin(v * 2 * np.pi * (120 if otto else 150)); base = np.array([0.86, 0.835, 0.775] if otto else [0.93, 0.905, 0.85]); C.col[k] = base
    def ring(a, b, c): m = ss(a - 0.004, a + 0.004, v) * ss(b + 0.004, b - 0.004, v); C.col[k] = C.col[k] * (1 - m[:, None]) + m[:, None] * np.array(c)
    if otto: ring(0.80, 0.845, (0.58, 0.20, 0.13)); ring(0.865, 0.885, (0.80, 0.52, 0.16)); ring(0.905, 0.95, (0.58, 0.20, 0.13))
    else:
        for j in range(9): a = 0.12 + j * 0.092; ring(a, a + 0.046, [(0.20, 0.27, 0.45), (0.88, 0.40, 0.33), (0.27, 0.58, 0.56)][j % 3])
        ring(0.955, 1.0, (0.20, 0.27, 0.45))
    C.col[k] = np.clip(C.col[k] * (0.84 + 0.17 * rib + 0.03 * knit + 0.03 * n2[k])[:, None], 0, 1); C.h[k] += 0.00055 * rib + 0.00010 * knit; dirt = ss(0.26, 0.02, v) * (0.6 + 0.4 * ss(-0.3, 0.6, n3[k])); C.col[k] *= 1 - dirt[:, None] * np.array([0.22, 0.28, 0.36]); C.rough[k] = 0.94; C.ao[k] = 1; C.alpha[k] = 0
    k = C.sel("sockrim"); C.col[k] = np.array([0.58, 0.20, 0.13]) if otto else np.array([0.20, 0.27, 0.45]); C.alpha[k] = 0; C.rough[k] = 0.94; C.ao[k] = 0.6; k = C.sel("sock"); C.col[k] = 0.72 * base * (0.86 + 0.14 * np.abs(np.sin(C.st[k, 0] * 44 * np.pi)))[:, None]; C.col = np.clip(C.col, 0, 1)
    return real(name, q_base=88, q_normal=85, q_orm=80, orm_size=512)
