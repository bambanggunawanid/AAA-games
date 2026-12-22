/** Rock on either side of the road.  The frame does not tell, so the road's own description does (world/track.json, `flags`).
 *  Without that file everything simply stays open. */
interface Columns { x: ArrayLike<number>; z: ArrayLike<number>; flags: ArrayLike<number>; hwl?: ArrayLike<number>; hwr?: ArrayLike<number> }
export interface Rock { left: number; right: number; distance: number }

const CUT_LEFT = 8, CUT_RIGHT = 16, VERGE = 2.2;                                // m from the edge of the asphalt to the foot of the rock

export function createWalls(track: { cols: Columns } | null) {
  const c = track?.cols, n = c ? Math.min(c.x.length, c.z.length, c.flags.length) : 0, out: Rock = { left: 0, right: 0, distance: 6 };
  let at = 0;
  const d2 = (i: number, x: number, z: number) => (c!.x[i] - x) ** 2 + (c!.z[i] - z) ** 2;
  const search = (x: number, z: number, from: number, to: number, step: number) => {
    let best = -1, d = Infinity;
    for (let i = Math.max(0, from); i < Math.min(n, to); i += step) { const e = d2(i, x, z); if (e < d) { d = e; best = i; } }
    return best;
  };
  /** (x, z) = where the listener is, (fx, fz) = where they look. */
  return (x: number, z: number, fx: number, fz: number, dt: number): Rock => {
    if (!c || n < 2) return out;
    if (!(d2(at, x, z) < 60 * 60)) at = search(x, z, 0, n, 12);
    at = search(x, z, at - 14, at + 15, 1);
    const flags = c.flags[at], j = Math.min(n - 1, at + 1), i = j - 1, along = (c.x[j] - c.x[i]) * fx + (c.z[j] - c.z[i]) * fz >= 0;
    const l = +!!(flags & CUT_LEFT), r = +!!(flags & CUT_RIGHT), k = 1 - Math.exp(-dt / 0.25), near = d2(at, x, z) < 400 ? 1 : 0;
    out.left += ((along ? l : r) * near - out.left) * k; out.right += ((along ? r : l) * near - out.right) * k;
    out.distance = ((c.hwl?.[at] ?? 4) + (c.hwr?.[at] ?? 4)) / 2 + VERGE;
    return out;
  };
}
