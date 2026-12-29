/** Shadows of everything that stands still, worked out once (tools/bake-shade.mjs) and only read while riding, by the light way of drawing.
 *
 *  Sun and moon each stand in one place for ever, so for every spot of the ground one number says how much of their light arrives there: past hills, houses, trees and through the holes
 *  between leaves, soft as far shadows are. It lies in three layers around the lens, each four times as coarse and as wide as the one before. They wrap around: while the lens moves only
 *  the pages that come into them are written. And for what stands or rides there, the light that arrives in the air above the ground is kept at seven heights, coarser.
 *  Whoever moves asks the ground: a ray that passes him comes down farther along the shadows, and what lies there in the light has it all along the ray.
 *  Without the files everything is drawn as before, with all things in the shadow maps. */
import type { Files } from './files.ts';
import { type Gpu, type Slot, T } from './gpu.ts';
import { SUN } from './evening.ts';
import { F } from './wgsl/common.ts';
import type { V3 } from './math.ts';

const flat = Math.hypot(SUN[0], SUN[2]);
/** Level directions (x, z): the way shadows run, and across it. The moon stands above the same place as the sun, so there is one for both. */
export const AWAY: readonly [number, number] = [-SUN[0] / flat, -SUN[2] / flat], ACROSS: readonly [number, number] = [-AWAY[1], AWAY[0]];

/** A light this low draws every shadow long, and nothing in it changes quickly along its way: so the texels are four times as long as wide. */
export interface Level { /** Metres of a texel across and along. */ u: number; v: number; /** For the bake: points of the sun's disc, how finely things are drawn, how wide and high one point of what the sun sees is, and how often each point of the disc is asked. */ views: number; fine: 0 | 1 | 2; sharp: readonly [number, number]; looks: number; /** Metres of a texel of the air above. */ air: readonly [number, number] | null }
export const LEVELS: readonly Level[] = [
  { u: 1 / 16, v: 1 / 4, views: 32, fine: 0, sharp: [1 / 20, 0.03], looks: 1, air: null }, { u: 1 / 4, v: 1, views: 16, fine: 1, sharp: [1 / 8, 0.08], looks: 2, air: [1, 2] }, { u: 1, v: 4, views: 16, fine: 2, sharp: [1 / 2, 0.25], looks: 4, air: [4, 8] },
];
/** Texels of a page of ground, and of the air above it; the heights at which the air is known, metres. */
export const PAGE_U = 256, PAGE_V = 64, AIR_U = 64, AIR_V = 32, AIR = [1, 2.5, 4.5, 7, 10, 14, 20] as const;
/** Pages that a layer holds each way, how many shades there are between dark and light, and in what steps of them a file tells the difference to what was to be expected: so nothing is off by more than
 *  one shade, and the files are a third smaller. */
const SIDE = 4, SHADES = 64, STEP = 3;

/** What throws a baked shadow. Not what a rider can carry away, what turns in the wind, and what lies flat. */
export const stays = (name: string): boolean => !/^(cone|pebbles|leaf_litter)|_rotor$/.test(name);

/* ---------- the files ---------- */

const MAGIC = 0x48534b44, VERSION = 2, HEAD = 28;
export const keyOf = (level: number, i: number, j: number) => level << 20 | (i + 512) << 10 | (j + 512);
const soilSize = PAGE_U * PAGE_V, airSize = AIR_U * AIR_V * AIR.length;
/** Where in a file each page lies; those without bytes are all in the light. */
export interface Pages { fit: string; at: Map<number, readonly [from: number, bytes: number]>; file: Uint8Array }
export function openPages(b: ArrayBuffer): Pages {
  const d = new DataView(b); if (b.byteLength < HEAD || d.getUint32(0, true) !== MAGIC || d.getUint32(4, true) !== VERSION) throw new Error('these are no pages of shadows, or of another time'); const n = d.getUint32(8, true), at = new Map<number, [number, number]>(); let from = HEAD + n * 8;
  for (let i = 0; i < n; i++) { const bytes = d.getUint32(HEAD + i * 8 + 4, true); at.set(d.getUint32(HEAD + i * 8, true), [from, bytes]); from += bytes; } if (from !== b.byteLength) throw new Error('the pages of shadows are cut short'); return { fit: String.fromCharCode(...new Uint8Array(b, 12, 16)), at, file: new Uint8Array(b) };
}
/** What the texels to the left, above and above to the left let expect: the one or the other of the first two beyond an edge, and on a slope that it goes on. */
const expected = (a: number, b: number, c: number) => (c >= (a > b ? a : b) ? (a < b ? a : b) : c <= (a < b ? a : b) ? (a > b ? a : b) : a + b - c);
/** Puts pages into a file. `squeeze` packs bytes as a zlib stream; that is left to Node. */
export function packPages(fit: string, pages: { level: number; i: number; j: number; soil: Uint8Array; air: Uint8Array | null }[], squeeze: (b: Uint8Array) => Uint8Array): Uint8Array {
  const packed = pages.map(p => {
    const all = new Uint8Array(soilSize + (p.air ? airSize : 0)), top = SHADES - 1; let light = true; const put = (from: Uint8Array, at: number, wide: number, every: number, skip: number) => {
      const n = from.length / every, r = new Uint8Array(n); for (let k = 0; k < n; k++) {
        const v = Math.round(from[k * every + skip] / 255 * top), x = k % wide, a = x ? r[k - 1] : k ? r[k - wide] : 0, b = k >= wide ? r[k - wide] : a, e = expected(a, b, x && k >= wide ? r[k - wide - 1] : b), is = (s: number) => Math.max(0, Math.min(top, e + s * STEP)); if (v < top) light = false;
        let s = Math.round((v - e) / STEP); if ((v === 0 || v === top) && is(s) !== v) s += Math.sign(v - is(s)); r[k] = is(s); all[at + k] = s;                                                             // all of the light and none of it stay what they are
      }
    }; put(p.soil, 0, PAGE_U, 1, 0); if (p.air) for (let c = 0; c < AIR.length; c++) put(p.air, soilSize + c * AIR_U * AIR_V, AIR_U, AIR.length, c); return light ? new Uint8Array() : squeeze(all);
  }), out = new Uint8Array(HEAD + pages.length * 8 + packed.reduce((a, b) => a + b.length, 0)), d = new DataView(out.buffer); d.setUint32(0, MAGIC, true); d.setUint32(4, VERSION, true); d.setUint32(8, pages.length, true); for (let i = 0; i < 16; i++) out[12 + i] = fit.charCodeAt(i);
  let at = HEAD + pages.length * 8; pages.forEach((p, i) => { d.setUint32(HEAD + i * 8, keyOf(p.level, p.i, p.j), true); d.setUint32(HEAD + i * 8 + 4, packed[i].length, true); out.set(packed[i], at); at += packed[i].length; }); return out;
}
const inflate = async (b: Uint8Array): Promise<Uint8Array> => new Uint8Array(await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
const TONE = Uint8Array.from({ length: 256 }, (_, i) => Math.min(255, Math.round(i / (SHADES - 1) * 255)));
/** From steps beside what was expected back to shares of light, in place. */
function unfold(p: Uint8Array): void {
  const top = SHADES - 1, plane = (at: number, n: number, w: number) => {
    for (let y = at, end = at + n; y < end; y += w) { let a = y > at ? p[y - w] : 0, c = a; for (let k = y, stop = y + w; k < stop; k++) { const b = y > at ? p[k - w] : a, v = expected(a, b, y > at ? c : b) + (p[k] << 24 >> 24) * STEP; c = b; p[k] = a = v < 0 ? 0 : v > top ? top : v; } }
    for (let k = at, end = at + n; k < end; k++) p[k] = TONE[p[k]];
  }; plane(0, soilSize, PAGE_U); if (p.length > soilSize) for (let c = 0; c < AIR.length; c++) plane(soilSize + c * AIR_U * AIR_V, AIR_U * AIR_V, AIR_U);
}
/** One page as shares of light, 0 to 255: the ground, and the air above it, all heights of a place side by side. For tests and tools. */
export async function readPage(p: Pages, level: number, i: number, j: number): Promise<{ soil: Uint8Array; air: Uint8Array | null } | null> {
  const at = p.at.get(keyOf(level, i, j)); if (!at) return null; const airy = LEVELS[level].air !== null; if (!at[1]) return { soil: new Uint8Array(soilSize).fill(255), air: airy ? new Uint8Array(airSize).fill(255) : null };
  const a = await inflate(p.file.subarray(at[0], at[0] + at[1])); unfold(a); return { soil: a.subarray(0, soilSize), air: airy ? mixed(a) : null };
}
const mixed = (a: Uint8Array): Uint8Array => { const n = AIR_U * AIR_V, o = new Uint8Array(airSize); for (let k = 0; k < n; k++) for (let c = 0; c < AIR.length; c++) o[k * AIR.length + c] = a[soilSize + c * n + k]; return o; };

/* ---------- on the card ---------- */

/** Metres that each layer spans, and how much of that its edge takes to blend into the next one; texels of a layer; how many smaller pictures of itself it has, for far ground. */
const SPAN = LEVELS.map(l => SIDE * PAGE_U * l.u), SEAM = 1 / 32, WIDE = SIDE * PAGE_U, HIGH = SIDE * PAGE_V, MIPS = 7;
/** Where the middle of a layer lies before the lens, metres: what is behind the lens is of less use. */
const LEAD = [14, 40, 120], NOWHERE = [1e9, 1e9, -1e9, -1e9];

interface Tier {
  level: number; size: number; /** Which page lies at each place. */ held: Float64Array; /** First page of the piece around the lens that is wanted. */ i: number; j: number;
  /** What can be read now, and what is shown of it, first and last metre across and along: that grows steadily, so that nothing pops up. */ good: number[]; shown: number[];
  /** What lies on the card, for the finer layer where that has no page of its own. The air is in two pictures, four heights each: the lower ones, and the upper ones that begin with the last of them. */ soil: Uint8Array | null; air: readonly Uint8Array[] | null;
}
export interface Shade {
  /** The ground: three layers. The air above it: the two coarser ones. */ readonly soil: GPUTexture; readonly air: GPUTexture;
  /** Sunlight or moonlight, as soon as its file is there; until then it is as if there were none. */ light(name: 'sun' | 'moon'): Promise<void>; /** Gets that file, for later. */ fetch(name: 'sun' | 'moon'): Promise<Pages | null>;
  /** Once for every picture, before anything is drawn: writes a page at most, more after a leap, and tells the shaders in `frame` what they can read. */
  update(frame: Float32Array, eye: V3, ahead: V3, dt: number, leap: boolean): void;
  /** Pieces of ground, first and last metre across and along the shadows, that are better known than when this was last asked: whoever has painted the light onto something has to do it again there. */ news(): number[][];
  /** For whoever paints: what has arrived counts at once, instead of coming up slowly. */ sudden: boolean;
  /** Pages that are wanted and not there yet. */ readonly missing: number; /** For stills and tests: everything around the place of the last picture, at once. */ fill(): Promise<void>;
}

export function createShade(g: Gpu, files: Pick<Files, 'bytes'>, sun: Pages, clock = () => performance.now()): Shade {
  const D = g.device, soil = D.createTexture({ label: 'shade of the ground', size: [WIDE, HIGH, LEVELS.length], format: 'r8unorm', usage: T.sampled | T.copyDst, mipLevelCount: MIPS }), air = D.createTexture({ label: 'shade of the air', size: [SIDE * AIR_U, SIDE * AIR_V, 4], format: 'rgba8unorm', usage: T.sampled | T.copyDst });
  const tiers = LEVELS.map((l, level): Tier => ({ level, size: PAGE_U * l.u, held: new Float64Array(SIDE * SIDE).fill(-1), i: 1e9, j: 1e9, good: NOWHERE, shown: NOWHERE.slice(), soil: level ? new Uint8Array(WIDE * HIGH) : null, air: l.air ? [0, 1].map(() => new Uint8Array(SIDE * SIDE * AIR_U * AIR_V * 4)) : null }));
  const steps = Array.from({ length: MIPS }, (_, m) => new Uint8Array(soilSize >> 2 * m)), above = [0, 1].map(() => new Uint8Array(AIR_U * AIR_V * 4)), books = new Map<string, Promise<Pages | null>>([['sun', Promise.resolve(sun)]]); let book: Pages | null = null, now = '', fresh: number[][] = [], missing = 0, busy = 0, since = 0, last: [Float32Array, V3, V3] | null = null;
  /** Pages of the file that are being unpacked (null), or lie here ready to be written. */
  const ready = new Map<number, Uint8Array | null>(), at = (a: number) => (a % SIDE + SIDE) % SIDE, has = (t: Tier, i: number, j: number) => t.held[at(j) * SIDE + at(i)] === keyOf(t.level, i, j);

  function unpack(key: number, [from, bytes]: readonly [number, number]): void {
    const of = book!; busy++; ready.set(key, null); void inflate(of.file.subarray(from, from + bytes)).then(a => { if (book === of && ready.has(key)) ready.set(key, a); }, e => { console.warn('a page of shadows is broken:', String(e)); }).finally(() => { busy--; });
  }
  /** What the coarser layer knows about the ground and the air of a page. */
  function borrow(t: Tier, i: number, j: number): void {
    const S = tiers[t.level + 1].soil!, A = tiers[t.level + 1].air!, o = steps[0], u0 = i * PAGE_U / 4, v0 = j * PAGE_V / 4, wu = WIDE - 1, wv = HIGH - 1; for (let y = 0; y < PAGE_V; y++) {
      const v = v0 + (y + 0.5) / 4 - 0.5, b = Math.floor(v), q = Math.round((v - b) * 64), r0 = (b & wv) * WIDE, r1 = ((b + 1) & wv) * WIDE; for (let x = 0; x < PAGE_U; x++) { const u = u0 + (x + 0.5) / 4 - 0.5, a = Math.floor(u), p = Math.round((u - a) * 64), a0 = a & wu, a1 = (a + 1) & wu; o[y * PAGE_U + x] = ((S[r0 + a0] * (64 - p) + S[r0 + a1] * p) * (64 - q) + (S[r1 + a0] * (64 - p) + S[r1 + a1] * p) * q + 2048) >> 12; }
    }
    if (t.air) for (let y = 0; y < AIR_V; y++) for (let x = 0; x < AIR_U; x++) { const a = (i * AIR_U + x >> 2) & (SIDE * AIR_U - 1), b = (j * AIR_V + y >> 2) & (SIDE * AIR_V - 1); for (let e = 0; e < 2; e++) for (let c = 0; c < 4; c++) above[e][(y * AIR_U + x) * 4 + c] = A[e][(b * SIDE * AIR_U + a) * 4 + c]; }
  }
  /** Writes a page to its place, with the smaller ones. */
  function put(t: Tier, i: number, j: number, page: Uint8Array | 'light' | 'borrow'): void {
    const x = at(i), y = at(j), s = steps[0], layer = t.level; if (page === 'light') { s.fill(255); for (const a of above) a.fill(255); } else if (page === 'borrow') borrow(t, i, j); else { unfold(page); s.set(page.subarray(0, soilSize)); if (t.air) for (let e = 0, n = AIR_U * AIR_V; e < 2; e++) for (let c = 0; c < 4; c++) for (let k = 0, o = soilSize + (e * 3 + c) * n, a = above[e]; k < n; k++) a[k * 4 + c] = page[o + k]; }
    for (let m = 0, w = PAGE_U, h = PAGE_V; m < MIPS; m++, w >>= 1, h >>= 1) {
      if (m) { const a = steps[m - 1], b = steps[m], W = w * 2; for (let q = 0, k = 0; q < h; q++) for (let p = 0, o = q * 2 * W; p < w; p++, o += 2) b[k++] = (a[o] + a[o + 1] + a[o + W] + a[o + W + 1] + 2) >> 2; }
      g.queue.writeTexture({ texture: soil, mipLevel: m, origin: [x * w, y * h, layer] }, steps[m].buffer as ArrayBuffer, { offset: 0, bytesPerRow: w, rowsPerImage: h }, [w, h, 1]);
    }
    if (t.soil) for (let q = 0; q < PAGE_V; q++) t.soil.set(s.subarray(q * PAGE_U, (q + 1) * PAGE_U), (y * PAGE_V + q) * WIDE + x * PAGE_U);
    if (t.air) for (let e = 0, w = AIR_U * 4; e < 2; e++) { for (let q = 0; q < AIR_V; q++) t.air[e].set(above[e].subarray(q * w, (q + 1) * w), ((y * AIR_V + q) * SIDE + x) * w); g.queue.writeTexture({ texture: air, origin: [x * AIR_U, y * AIR_V, (layer - 1) * 2 + e] }, above[e].buffer as ArrayBuffer, { offset: 0, bytesPerRow: w, rowsPerImage: AIR_V }, [AIR_U, AIR_V, 1]); }
    t.held[y * SIDE + x] = keyOf(layer, i, j); const e = SPAN[layer] * SEAM; fresh.push([i * t.size - e, j * t.size - e, (i + 1) * t.size + e, (j + 1) * t.size + e]); if (fresh.length > 200) fresh.shift();
  }
  /** Pages of the coarser layer that one made of it needs: all around it, a texel beyond its edge. */
  const below = (i: number, j: number): [number, number][] => { const o: [number, number][] = []; for (let a = Math.floor(i / 4 - 0.01); a <= Math.floor((i + 1) / 4 + 0.01); a++) for (let b = Math.floor(j / 4 - 0.01); b <= Math.floor((j + 1) / 4 + 0.01); b++) o.push([a, b]); return o; };
  const never = (level: number, i: number, j: number): boolean => level >= LEVELS.length || (!book!.at.has(keyOf(level, i, j)) && (level === LEVELS.length - 1 || below(i, j).some(([a, b]) => never(level + 1, a, b))));
  /** Where a page can be had from: undefined when not yet, null when never. */
  function source(t: Tier, i: number, j: number): Uint8Array | 'light' | 'borrow' | null | undefined {
    const key = keyOf(t.level, i, j), own = book!.at.get(key); if (own) { if (!own[1]) return 'light'; if (!ready.has(key)) { if (busy < 8) unpack(key, own); return undefined; } return ready.get(key) ?? undefined; }
    if (never(t.level, i, j)) return null; return below(i, j).every(([a, b]) => has(tiers[t.level + 1], a, b)) ? 'borrow' : undefined;
  }
  /** The largest piece around the lens in which every page is there. */
  function survey(t: Tier, u: number, v: number): void {
    const there = (i: number, j: number) => i >= t.i && i < t.i + SIDE && j >= t.j && j < t.j + SIDE && has(t, i, j), all = (i0: number, i1: number, j0: number, j1: number) => { for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) if (!there(i, j)) return false; return true; };
    let a = Math.floor(u / t.size), b = Math.floor(v / t.size), c = a, d = b; if (!there(a, b)) { t.good = NOWHERE; return; }
    for (let more = true; more;) { more = false; if (all(c + 1, c + 1, b, d)) { c++; more = true; } if (all(a - 1, a - 1, b, d)) { a--; more = true; } if (all(a, c, d + 1, d + 1)) { d++; more = true; } if (all(a, c, b - 1, b - 1)) { b--; more = true; } } t.good = [a * t.size, b * t.size, (c + 1) * t.size, (d + 1) * t.size];
  }
  return {
    soil, air, sudden: false, get missing() { return missing; }, news() { const n = fresh; fresh = []; return n; },
    async light(name) {
      if (now === name) return; now = name; book = null; ready.clear(); missing = 0; for (const t of tiers) { t.held.fill(-1); t.good = NOWHERE; t.shown = NOWHERE.slice(); }
      const got = name === 'sun' ? sun : await this.fetch(name); if (now === name) { book = got; if (!got) now = ''; }
    },
    fetch(name) { let b = books.get(name); if (!b) books.set(name, b = files.bytes(`world/shade-${name}.bin`).then(openPages).catch(e => { console.warn('no baked shadows:', String(e)); books.delete(name); return null; })); return b; },
    async fill() { if (last) for (let n = 0; n < 400; n++) { this.update(...last, 0, true); if (!missing) return; await new Promise(ok => setTimeout(ok, 1)); } },
    update(frame, eye, ahead, dt, leap) {
      last = [frame, eye, ahead];
      const u = eye[0] * ACROSS[0] + eye[2] * ACROSS[1], v = eye[0] * AWAY[0] + eye[2] * AWAY[1], l = Math.hypot(ahead[0], ahead[2]) || 1, du = (ahead[0] * ACROSS[0] + ahead[2] * ACROSS[1]) / l, dv = (ahead[0] * AWAY[0] + ahead[2] * AWAY[1]) / l; since = leap ? 0 : since + dt; missing = 0;
      if (book) {
        for (const t of tiers) { // the piece moves by whole pages, and only when the lens has clearly left its middle
          const a = (u + du * LEAD[t.level]) / t.size - SIDE / 2, b = (v + dv * LEAD[t.level]) / t.size - SIDE / 2; if (Math.abs(a - t.i) > 0.7) t.i = Math.round(a); if (Math.abs(b - t.j) > 0.7) t.j = Math.round(b);
        }
        for (const key of ready.keys()) { const t = tiers[key >> 20], i = (key >> 10 & 1023) - 512, j = (key & 1023) - 512; if (i < t.i || i >= t.i + SIDE || j < t.j || j >= t.j + SIDE) ready.delete(key); }
        // the coarse layers first, because the fine ones lean on them, and what is close to the lens before what is far. While somebody rides there is one now and then; for a second after a leap there are many
        const until = clock() + (leap ? 14 : since < 1.5 ? 2.5 : 1); let left = leap ? 48 : since < 1.5 ? 4 : 1; for (let k = tiers.length - 1; k >= 0; k--) {
          const t = tiers[k], want: [number, number, number][] = []; for (let i = t.i; i < t.i + SIDE; i++) for (let j = t.j; j < t.j + SIDE; j++) if (!has(t, i, j)) want.push([i, j, Math.hypot((i + 0.5) * t.size - u, (j + 0.5) * t.size - v)]); want.sort((a, b) => a[2] - b[2]);
          for (const [i, j] of want) { const from = source(t, i, j); if (from === null) continue; if (from === undefined || left <= 0 || clock() > until) { missing++; continue; } put(t, i, j, from); ready.delete(keyOf(k, i, j)); left--; } survey(t, u, v);
        }
      }
      for (const t of tiers) {
        const { good, shown, size } = t, go = leap || this.sudden || shown[0] > shown[2] ? 1e9 : size * 3 * dt; if (good === NOWHERE) shown.splice(0, 4, ...NOWHERE); else for (let k = 0; k < 4; k++) shown[k] = k < 2 ? Math.max(good[k], shown[k] - go) : Math.min(good[k], shown[k] + go); frame.set(shown, F.shade + t.level * 4);
      }
    },
  };
}

/* ---------- in the shaders ---------- */

/** Heights of the air as the shaders need them: where each begins, one over the way to the next one, and how thick a layer stands for each of four. */
const vec = (i: number) => `vec3f(${[0, 1, 2].map(k => AIR[i + k].toFixed(1)).join(', ')})`, gaps = (i: number) => `vec3f(${[0, 1, 2].map(k => (1 / (AIR[i + k + 1] - AIR[i + k])).toFixed(5)).join(', ')})`;
const thick = (i: number) => [0, 1, 2, 3].map(k => { const n = i + k; return i && !k ? '0.0' : (((AIR[n + 1] ?? AIR[n] * 1.2) + AIR[n]) / 2 - (n ? (AIR[n - 1] + AIR[n]) / 2 : 0)).toFixed(2); }).join(', ');
const pair = (a: readonly [number, number]) => `vec2f(${a[0].toFixed(7)}, ${a[1].toFixed(7)})`;
/** Asks the layers. `soil` and `air` say where they are bound; `sun` and `land` are the names of sunvis and light.png, which know the rest of the land.
 *  Places on the ground are counted across and along the shadows here (`shadeXY`), because the layers lie that way. */
export const SHADE = (soil: string, air: string, sun: string, land: string) => /* wgsl */`
${soil} var shadeSoil: texture_2d_array<f32>;
${air} var shadeAir: texture_2d_array<f32>;
fn shadeXY(p: vec2f) -> vec2f { return vec2f(dot(p, ${pair(ACROSS)}), dot(p, ${pair(AWAY)})); }
// how much a layer counts here: all of it inside of what can be read, nothing outside
fn shadeIn(q: vec2f, k: i32) -> f32 { let r = frame.shade[k]; let m = min(q - r.xy, r.zw - q); return sat(min(m.x, m.y) * ${(1 / (SPAN[0] * SEAM)).toFixed(4)} * select(select(0.0625, 0.25, k == 1), 1.0, k == 0)); }
fn shadeFar(p: vec2f) -> f32 { if (max(abs(p.x), abs(p.y)) > 2046.0) { return 1.0; } let uv = p / 4096.0 + 0.5; return textureSampleLevel(${sun}, sLinear, uv, 0.0).r * (1.0 - 0.8 * textureSampleLevel(${land}, sLinear, uv, 0.0).g); }
// share of the light on the ground at q, averaged over the piece of it that a and b span
fn shadeOver(q: vec2f, a: vec2f, b: vec2f) -> f32 {
  var s = 0.0; let w0 = shadeIn(q, 0); if (w0 > 0.0) { let k = ${(1 / SPAN[0]).toFixed(8)}; s = w0 * textureSampleGrad(shadeSoil, sAniso, q * k, 0, a * k, b * k).r; } if (w0 >= 1.0) { return s; }
  let w1 = (1.0 - w0) * shadeIn(q, 1); if (w1 > 0.0) { let k = ${(1 / SPAN[1]).toFixed(8)}; s += w1 * textureSampleGrad(shadeSoil, sAniso, q * k, 1, a * k, b * k).r; } let r1 = 1.0 - w0 - w1; if (r1 <= 0.0) { return s; }
  let w2 = r1 * shadeIn(q, 2); if (w2 > 0.0) { let k = ${(1 / SPAN[2]).toFixed(8)}; s += w2 * textureSampleGrad(shadeSoil, sAniso, q * k, 2, a * k, b * k).r; } let r2 = r1 - w2; if (r2 <= 0.0) { return s; }
  return s + r2 * shadeFar(q.x * ${pair(ACROSS)} + q.y * ${pair(AWAY)});
}
// the light that arrives in the air, h metres above the ground at q. k: 0 the finer layer, 1 the coarser one
fn shadeHigh(q: vec2f, h: f32, k: i32) -> f32 {
  let up = h > ${AIR[3].toFixed(1)}; let t = textureSampleLevel(shadeAir, sAniso, q * select(${(1 / SPAN[2]).toFixed(8)}, ${(1 / SPAN[1]).toFixed(8)}, k == 0), k * 2 + select(0, 1, up), 0.0);
  let f = clamp((vec3f(h) - select(${vec(0)}, ${vec(3)}, up)) * select(${gaps(0)}, ${gaps(3)}, up), vec3f(0.0), vec3f(1.0)); return mix(mix(mix(mix(t.x, t.y, f.x), t.z, f.y), t.w, f.z), 1.0, sat((h - ${AIR[6].toFixed(1)}) * 0.1));
}
// x: share of the light on the ground below p, past everything that stands still: hills, houses, trees, rails. y: how high the shadow reaches above it, metres
fn shadeAt(p: vec3f) -> vec2f {
  let q = shadeXY(p.xz); let near = shadeIn(q, 1) > 0.0; var y = 0.0; if (near || shadeIn(q, 2) > 0.0) { let k = select(2, 0, near); let e = q * select(${(1 / SPAN[2]).toFixed(8)}, ${(1 / SPAN[1]).toFixed(8)}, near); y = dot(1.0 - textureSampleLevel(shadeAir, sAniso, e, k, 0.0), vec4f(${thick(0)})) + dot(1.0 - textureSampleLevel(shadeAir, sAniso, e, k + 1, 0.0), vec4f(${thick(3)})); }
  return vec2f(shadeOver(q, vec2f(1e-4, 0.0), vec2f(0.0, 1e-4)), y);
}
`;

/** Shadows of whatever moves, from two maps that hold nothing else: one around those close to the lens, one around those ahead. Each is only as large as they are, seen from the light, so most of
 *  the ground learns with a few sums that it lies outside of both. */
export const MOVED = (map: string, compare: string) => /* wgsl */`
// a place as the light sees it, metres across, up and away; q as from shadeXY
fn shadeSeen(y: f32, q: vec2f) -> vec3f { let u = frame.sun.y; let l = sqrt(1.0 - u * u); return vec3f(q.x, l * y + u * q.y, l * q.y - u * y); }
fn shadeCast(s: vec3f, c: i32) -> f32 {
  let b = frame.shade[3 + c]; let e = (s.xy - b.xy) * b.zw; if (max(abs(e.x), abs(e.y)) >= 0.985) { return 1.0; }
  // the farther behind them, the softer and the fainter: the sun is half a degree wide
  let t = frame.shade[5 + c]; let away = max(s.z - t.y, 0.0); if (away > 150.0) { return 1.0; } let z = (s.z - t.x) * t.z; let r = max(vec2f(t.w * 1.1), 0.0026 * away * b.zw); let uv = e * vec2f(0.5, -0.5) + 0.5;
  let sum = textureSampleCompareLevel(${map}, ${compare}, uv, c, z) + textureSampleCompareLevel(${map}, ${compare}, uv + vec2f(-r.x, -0.4 * r.y), c, z) + textureSampleCompareLevel(${map}, ${compare}, uv + vec2f(0.4 * r.x, -r.y), c, z)
    + textureSampleCompareLevel(${map}, ${compare}, uv + vec2f(r.x, 0.4 * r.y), c, z) + textureSampleCompareLevel(${map}, ${compare}, uv + vec2f(-0.4 * r.x, r.y), c, z);
  return mix(sum * 0.2, 1.0, smoothstep(70.0, 150.0, away));
}
// share of the light that whatever moves leaves for a place p of a surface that faces n
fn shadeMoved(p: vec3f, n: vec3f) -> f32 { let w = p + n * 0.03 + frame.sun.xyz * 0.02; let s = shadeSeen(w.y, shadeXY(w.xz)); return min(shadeCast(s, 0), shadeCast(s, 1)); }
`;

/** What the groups of the light way hold on top (surface.ts): the ground, the air. */
export const SHADE_SLOTS: readonly Slot[] = ['array', 'array'];
/** How much light falls on what is drawn, in place of the first lines of `radiance` in surface.ts. at: metres above the ground; metres along the ground until a ray has come down by one; what it is: 1 it
 *  stands, 2 it moves, 3 grass; and a number of its own for every leaf. */
const FALLS = (ground: boolean) => /* wgsl */`  let uv = p.xz / 4096.0 + 0.5; var land = vec4f(1.0, 0.0, 0.0, 0.0); if (max(abs(p.x), abs(p.z)) < 2046.0) { land = textureSampleLevel(${ground ? 'lightTex' : 'zLand'}, sLinear, uv, 0.0); }
  let open = select(land.r, 1.0, leaf); let q = shadeXY(p.xz); let px = d * frame.lens.y * 2.0 * frame.res.w; ${ground
    // what one pixel covers of the ground: a long piece along the view
    ? 'let w = shadeXY(v.xz / max(length(v.xz), 1e-3)); var vis = shadeOver(q, vec2f(-w.y, w.x) * px, w * min(px / max(v.y, 0.03), px * 10.0));'
    : 'var vis = shadeOn(q, select(n, v, leaf), at, px, leaf, land.g);'}
  if (vis > 0.01 && (nl0 > -0.6 || mat.y > 0.0 || model == M_CLOTH)) { vis *= shadeMoved(p, select(n, frame.sun.xyz, leaf || model == M_GRASS)); }
`, THINGS = /* wgsl */`
fn shadeOn(q: vec2f, face: vec3f, at: vec4f, px: f32, leaf: bool, dark: f32) -> f32 {
  // a ray that passes something that moves, or a blade of grass, comes down farther along: what lies there in the light has it all along the ray
  if (at.z > 1.5) {
    let s = shadeOver(q + vec2f(0.0, max(at.x, 0.0) * at.y), vec2f(px, 0.0), vec2f(0.0, px * at.y)); if (at.z > 2.5) { return s; }
    // but a rail or a trunk behind him that stands in its way there does not darken him. The air around him knows that
    let w = shadeIn(q, 1); if (w <= 0.0) { return s; } return max(s, w * smoothstep(0.78, 0.96, shadeHigh(q, at.x, 0)));
  }
  // what lies level with the ground, as the deck of the bridge does beside the road, is the ground
  if (abs(at.x + 0.06) < 0.07 && face.y > 0.8 && !leaf) { return shadeOver(q, vec2f(px, 0.0), vec2f(0.0, px * 4.0)); }
  // whatever stands is asked a little before its face and towards the light, or it would lie in its own shadow. Of a crown one sees the leaves on the near side: they are asked a little towards
  // the eye, so that the crown is dark against the sun and bright with the sun behind the lens; how deep they lie in it the air knows
  let o = vec3f(shadeXY(face.xz), face.y) * select(1.2, 2.2, leaf); let to = select(0.9, 0.0, leaf); let w1 = shadeIn(q, 1); var s = 0.0; if (w1 > 0.0) { s = w1 * shadeHigh(q + o.xy - vec2f(0.0, to), at.x + o.z, 0); }
  let w2 = (1.0 - w1) * shadeIn(q, 2); if (w2 > 0.0) { s += w2 * shadeHigh(q + o.xy * 2.8 - vec2f(0.0, to * 4.0), at.x + o.z, 1); } let r = 1.0 - w1 - w2; if (r > 0.0) { s += r * shadeFar(q.x * ${pair(ACROSS)} + q.y * ${pair(AWAY)}) / max(1.0 - 0.8 * select(0.0, dark, leaf), 0.2); }
  // half of the light in a crown means that every second leaf has all of it
  if (leaf) { let r = 0.28 + 0.44 * at.w; return smoothstep(r - 0.24, r + 0.24, s); } return s;
}
`;
/** Rewrites a shader that surface.ts has made for the light way: what stands still is asked of the layers, and the shadow maps know only what moves. */
export function shaded(code: string, ground: boolean): string {
  let c = code; const swap = (a: string | RegExp, b: string) => { const n = c.replace(a, () => b); if (n === c) throw new Error(`the light way has changed, see shade.ts: ${String(a).slice(0, 80)}`); c = n; };
  swap('struct GOut { @location(0) c: vec4f }\n', `struct GOut { @location(0) c: vec4f }\n${SHADE('@group(0) @binding(8)', '@group(0) @binding(9)', 'zSunvis', ground ? 'lightTex' : 'zLand')}${MOVED('zShadow', 'zCompare')}${ground ? '' : THINGS}`);
  if (!ground) { swap('@group(0) @binding(8) var zLand', '@group(0) @binding(10) var zLand'); swap('@group(0) @binding(9) var zPano', '@group(0) @binding(11) var zPano'); }
  swap(/fn z_sunAt\([\s\S]*?\n\}\n/, ''); swap('fn z_radiance(p: vec3f, albedo: vec3f, ao: f32, n: vec3f, rough: f32, mat: vec4f)', 'fn z_radiance(p: vec3f, albedo: vec3f, ao: f32, n: vec3f, rough: f32, mat: vec4f, at: vec4f)');
  swap(/  let uv = p\.xz \/ 4096\.0 \+ 0\.5; let near = [\s\S]*?(?=  \/\/ far away the hollows)/, FALLS(ground)); swap('albedo, ao, n, rough, mat)) + (ign(', 'albedo, ao, n, rough, mat, prev)) + (ign(');
  if (ground) return c; c = c.replace(/ let q = skin\(j, w, at \+ half\);/, '').replace(/ let pq = row3\(q\.a[^;]*;/, '');
  // the light way does not ask how things move: where that was, corners now say where they are above the ground
  if (c.includes('fn vs_inst(')) {
    swap('frame.prevViewProj * vec4f(placed(i, id, frame.sunE.w), 1.0)', 'shadeUp(i.p.y * o.scale, p.y - o.pos.y, o.q, i.c.a)'); swap('frame.prevViewProj * vec4f(row3(o.p0, o.p1, o.p2, vec4f(lq, 1.0)), 1.0)', 'shadeStands(p.y, o.tint.w)'); swap('frame.prevViewProj * vec4f(pq, 1.0)', 'shadeStands(p.y, o.tint.w)');
    // what stands upright knows its own height above the ground, however long it is and however steep the road; rocks lie as they fell
    swap('@vertex fn vs_inst(', 'fn shadeUp(own: f32, rise: f32, q: vec4f, leaf: f32) -> vec4f { return vec4f(select(max(rise, 0.1), own, q.x * q.x + q.z * q.z < 0.005), 0.0, 1.0, leaf); }\n@vertex fn vs_inst(');
    swap('@vertex fn vs_dyn(', `fn shadeStands(y: f32, w: f32) -> vec4f { return vec4f(y - floor(w) / ${GROUND_STEPS}.0 + ${GROUND_LOW}.0, fract(w) * ${FALL_MOST}.0, 2.0, 0.0); }\n@vertex fn vs_dyn(`);
  } else if (c.includes('fn blade(')) swap('frame.prevViewProj * vec4f(blade(i, frame.sunE.w), 1.0)', 'vec4f(max(i.p.y, 0.0) * i.at.w, sqrt(1.0 - frame.sun.y * frame.sun.y) / frame.sun.y, 3.0, 0.0)');
  return c;
}
/** The height of the ground under something that moves and how far along the ground its shadow grows with every metre of height, in one number: whole steps, and a fraction. */
const GROUND_STEPS = 64, GROUND_LOW = 64, FALL_MOST = 64;
export const standsOn = (ground: number, fall: number) => Math.floor((ground + GROUND_LOW) * GROUND_STEPS) + Math.min(0.996, Math.max(0, fall / FALL_MOST));

/** For `Scene.footing`: goes down with the light from a metre above the ground until it meets the land. Whoever is asked twice in a row about nearly the same place gets the same answer. */
export function createFooting(height: (x: number, z: number) => number): (x: number, y: number, z: number, rise: number) => readonly [number, number] {
  let ax = 1e9, az = 0, ay = 0, steep = 0, last: [number, number] = [0, 10]; return (x, y, z, rise) => {
    if (Math.abs(x - ax) + Math.abs(z - az) < 1.6 && Math.abs(y - ay) < 3 && rise === steep) return last; ax = x; ay = y; az = z; steep = rise; const low = height(x, z); let t = 0, gap = 1;
    for (let step = 1.2; t < FALL_MOST; step *= 1.18) { const n = t + step, g = low + 1 - n * rise - height(x + AWAY[0] * n, z + AWAY[1] * n); if (g <= 0) { t += step * gap / (gap - g); break; } t = n; gap = g; } return last = [low, Math.min(t, FALL_MOST - 0.5)];
  };
}

/** Around whom the first shadow map is, metres from the lens; how far behind it somebody still throws his shadow into the picture; how far ahead shadows are drawn; and what is too large to count. */
const CLOSE = 12, BEHIND = 25, REACH = 90, GIANT = 7;
/** The two boxes of the shadow maps, as the light sees them, only as large as what throws a shadow. Writes the matrices for drawing and what the shaders ask (MOVED); says which of them hold something. */
export function fitBoxes(casters: readonly { c: V3; r: number }[], eye: V3, ahead: V3, light: V3, boxes: Float32Array[], frame: Float32Array, size: number, depth: number): [boolean, boolean] {
  const l = Math.hypot(light[0], light[2]), rx = light[2] / l, rz = -light[0] / l, ux = -light[1] * light[0] / l, uy = l, uz = -light[1] * light[2] / l, there: [boolean, boolean] = [false, false];
  for (let k = 0; k < 2; k++) {
    let a0 = 1e9, a1 = -1e9, b0 = 1e9, b1 = -1e9, z0 = 1e9, z1 = -1e9; for (const { c, r } of casters) {
      const dx = c[0] - eye[0], dy = c[1] - eye[1], dz = c[2] - eye[2], d = Math.sqrt(dx * dx + dy * dy + dz * dz); if (r > GIANT || (k ? d < CLOSE - 1.5 || d > REACH || dx * ahead[0] + dy * ahead[1] + dz * ahead[2] < -BEHIND : d > CLOSE)) continue;
      const a = c[0] * rx + c[2] * rz, b = c[0] * ux + c[1] * uy + c[2] * uz, z = -(c[0] * light[0] + c[1] * light[1] + c[2] * light[2]); if (a - r < a0) a0 = a - r; if (a + r > a1) a1 = a + r; if (b - r < b0) b0 = b - r; if (b + r > b1) b1 = b + r; if (z - r < z0) z0 = z - r; if (z + r > z1) z1 = z + r;
    }
    const o = F.shade + (3 + k) * 4, p = F.shade + (5 + k) * 4; if (a0 > a1) { frame.set([1e9, 1e9, 1, 1], o); continue; } there[k] = true;
    // sizes in whole steps and places in whole texels, or the edges of the shadows would crawl
    const ra = Math.ceil((a1 - a0) * 1.04 + 0.1) / 2, rb = Math.ceil(((b1 - b0) * 1.04 + 0.05) * 2) / 4, ta = 2 * ra / size, tb = 2 * rb / size, ca = Math.round((a0 + a1) / 2 / ta) * ta, cb = Math.round((b0 + b1) / 2 / tb) * tb, front = z0 - 0.5;
    boxes[k].set([rx / ra, ux / rb, -light[0] / depth, 0, 0, uy / rb, -light[1] / depth, 0, rz / ra, uz / rb, -light[2] / depth, 0, -ca / ra, -cb / rb, -front / depth, 1]); frame.set([ca, cb, 1 / ra, 1 / rb], o); frame.set([front, (z0 + z1) / 2, 1 / depth, 1 / size], p);
  } return there;
}
