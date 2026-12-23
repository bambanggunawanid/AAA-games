/** Which button a thumb means. No DOM in here. */
export type Zone = 'tuck' | 'slide' | 'brake';
export type Deed = 'skill' | 'shove' | 'fire';
export interface Spot<T> { what: T; x: number; y: number; r: number }

/** How far past its edge, in parts of its radius, a small button still takes the thumb. */
const SPILL = .3;
/** The three riding buttons share the whole half of the picture: the nearest edge wins, so slide and tuck are never missed.
 *  A deed has to be hit, or be touched just beside and closer than any riding button: a rocket must not go off by accident. */
export function meant(x: number, y: number, zones: readonly Spot<Zone>[], deeds: readonly Spot<Deed>[]): Zone | Deed {
  const off = (s: Spot<unknown>) => Math.hypot(x - s.x, y - s.y) - s.r;
  let zone = zones[0], least = Infinity;
  for (const z of zones) { const d = off(z); if (d < least) { least = d; zone = z; } }
  let deed: Spot<Deed> | null = null, best = least;
  for (const d of deeds) { const far = off(d); if (far < d.r * SPILL && far < best) { best = far; deed = d; } }
  return deed ? deed.what : zone.what;
}
