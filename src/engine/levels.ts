/** Which level of a model is drawn from where, in the light way. tools/bake-coarse.mjs has measured how many metres each level lies beside the finest one (Model.miss). So there is nothing to guess: that is so many
 *  pixels from here, and it saves so many triangles. The tool asks the same functions which levels are worth keeping. No clock and no graphics card in here.
 *  Distances are those of RANGES in scene.ts: metres, divided by the level of detail and the lens. */

export interface Step { tris: number; miss: number }
/** Something a metre beside its place, one unit away, is so many pixels off, and a metre has so many units: on a common phone, that is 720 lines, a lens of 0.95 and quality low. */
const PIXELS = 1484, UNITS = 2.12;
/** So many pixels nobody sees. Beyond that a level is only taken if there is none finer. */
const FREE = 1.3;
/** The side of what stands beside the road is hardly ever closer than this. */
const NEAREST = 8;

/** The coarsest level from `l` on that shows no difference `d` units away. */
export function levelAt(miss: readonly number[], l: number, d: number): number { while (l + 1 < miss.length && miss[l + 1] * PIXELS <= FREE * d) l++; return l; }

/** Which levels a standing thing takes, four at most, because each is a draw of its own and has to be worth it, and where each of them ends. `gone`: where it vanishes; `wide`: metres from its middle to its sides; `through`: one rides through it or over it. */
export function ladder(all: readonly Step[], gone: number, wide: number, through = false): { take: number[]; ends: number[] } {
  const R = wide * UNITS, at: number[] = []; for (let d = through ? 2 : R + NEAREST; d < gone; d *= 1.12) at.push(d); if (!at.length) at.push(gone * 0.9);
  // what a level costs at each of these distances, in triangles. The road leads past as many things far away as close by, but hills hide the far ones
  const cost = all.map(({ tris, miss }) => at.map(d => { const off = miss * PIXELS / Math.max(2, d - R); return (tris + (off > FREE ? 1e5 * off : 0)) * d / (1 + d / 300) ** 2; }));
  let best: number[] = [0], least = Infinity; const sum = (set: readonly number[]) => { let s = 0; for (let i = 0; i < at.length; i++) { let c = Infinity; for (const l of set) c = Math.min(c, cost[l][i]); s += c; } return s; };
  const go = (from: number, set: number[]) => { for (let l = from; l < all.length; l++) { set.push(l); const s = sum(set) * (1 + 0.015 * set.length); if (s < least) { least = s; best = [...set]; } if (set.length < 4) go(l + 1, set); set.pop(); } }; go(0, []);
  // each of them ends where the next one is worth more
  const take: number[] = [], ends: number[] = []; for (let i = 0, l = -1; i < at.length; i++) { let k = 0; for (let j = 1; j < best.length; j++) if (cost[best[j]][i] < cost[best[k]][i]) k = j; if (k > l) { if (l >= 0) ends.push(at[i]); take.push(best[k]); l = k; } } ends.push(gone);
  return { take, ends };
}
