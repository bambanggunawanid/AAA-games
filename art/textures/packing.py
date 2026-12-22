"""Dropping discs on a wrapped tile without overlap."""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def pack_discs(radii, size, k, tries, seed):
    """Drops discs from the largest to the smallest where they fit (wrapping); distances of k * (r1 + r2) are allowed."""
    np.random.seed(seed)
    cell = 2 * radii.max() * k; ng = max(3, int(size / cell)); cell = size / ng
    head = -np.ones((ng, ng), np.int32); nxt = -np.ones(len(radii), np.int32)
    cx = np.zeros(len(radii)); cy = np.zeros(len(radii)); ok_ = np.zeros(len(radii), np.bool_)
    for q in range(len(radii)):
        r = radii[q]
        for t in range(tries):
            x = np.random.random() * size; y = np.random.random() * size
            gx = int(x / cell) % ng; gy = int(y / cell) % ng; ok = True
            for oy in range(-1, 2):
                for ox in range(-1, 2):
                    j = head[(gy + oy) % ng, (gx + ox) % ng]
                    while j >= 0 and ok:
                        dx = abs(x - cx[j]); dy = abs(y - cy[j]); dx = min(dx, size - dx); dy = min(dy, size - dy)
                        s = (r + radii[j]) * k
                        if dx * dx + dy * dy < s * s:
                            ok = False
                        j = nxt[j]
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                cx[q] = x; cy[q] = y; ok_[q] = True; nxt[q] = head[gy, gx]; head[gy, gx] = q
                break
    return cx, cy, ok_
