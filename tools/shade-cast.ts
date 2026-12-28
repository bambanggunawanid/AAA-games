/** Where everything that stands still throws its shadow, worked out in plain numbers from the game's own models and the holes in the pictures of their leaves. For tools/bake-shade.mjs.
 *  For every page of ground the things between it and the light are drawn as the light sees them, from many points of its disc; then each point of the page asks all these
 *  pictures whether it lies behind something. What is asked: the ground itself, and the air above it at a few heights. Hills are not in here, the baked sun of the land knows them. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import sharp from 'sharp';
import { MOON, SUN } from '../src/engine/evening.ts';
import { type Files, decodePng, parseGltf, toFloat } from '../src/engine/files.ts';
import { type Land, loadLand } from '../src/engine/land.ts';
import { type V3, quat, rng, v3 } from '../src/engine/math.ts';
import { type InstanceFile, joinInstances, onWheels } from '../src/engine/scene.ts';
import { ACROSS, AIR, AIR_U, AIR_V, AWAY, LEVELS, PAGE_U, PAGE_V, stays } from '../src/engine/shade.ts';
import { collectObstacles } from '../src/game/obstacles.ts';
import { createTrack } from '../src/game/track.ts';
import type { TrackData } from '../src/game/types.ts';
// @ts-ignore plain script without types
import { openGlb } from './pack-models.mjs';

/** Half the width of the disc, rad: a little softer than nature. Points a side at which the heights of a page are known. Metres that a triangle may lie before the page and still count with its depth. */
const DISC = 0.0058, GRID = 65;
/** Files with things that stand somewhere. */
export const MODELS = ['oak_a', 'oak_b', 'oak_c', 'cypress_a', 'cypress_b', 'shrubs', 'rocks', 'seastacks', 'props', 'bridge', 'arch', 'village', 'wagon', 'van', 'pickup', 'crowd', 'street', 'places', 'trees2', 'nature', 'event', 'animals'] as const;

/** The holes of a picture, and the same smaller and smaller. */
interface Holes { w: number; h: number; px: Uint8Array }
/** A model at one level: corners, places in its picture, triangles. `sway`: how far the wind bends each corner, `arms`: how much it belongs to the one or other arm of somebody who waves. */
interface Shape { P: Float32Array; UV: Float32Array; sway: Float32Array | null; arms: Float32Array | null; idx: Uint32Array; /** Picture of each triangle, 0 where it has no holes. */ of: Uint8Array }
interface Model { levels: Shape[]; center: V3; radius: number; pivot: V3 }
export interface Cast { readonly count: number; surface(x: number, z: number): number; page(light: 'sun' | 'moon', level: number, i: number, j: number): { soil: Uint8Array; air: Uint8Array | null }; /** Triangles that were looked at and drawn for the last page. */ readonly work: { things: number; looked: number; drawn: number } }

export async function createCast(assets: string): Promise<Cast> {
  const raw = (p: string) => { const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; }, files: Files = { has: () => true, url: p => p, progress: () => 1, bytes: async p => raw(p), json: async p => JSON.parse(readFileSync(join(assets, p), 'utf8')) };
  const track = createTrack(await files.json<TrackData>('world/track.json')), land: Land = await loadLand(files, track), lists = await Promise.all(['instances', 'dress', 'crowd'].map(n => files.json<InstanceFile>(`world/${n}.json`))), models = new Map<string, Model>(), pictures: Holes[][] = [[]];
  for (const f of MODELS) {
    const src = await parseGltf(files, `models/${f}.glb`), { j, bin } = openGlb(readFileSync(join(assets, `models/${f}.glb`))), holes = new Map<number, number>();
    for (const [i, m] of src.materials.entries()) if (m.cutout && m.base >= 0) {
      const v = j.bufferViews[j.images[m.base].bufferView], { data, info } = await sharp(bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength)).ensureAlpha().extractChannel(3).raw().toBuffer({ resolveWithObject: true }), list: Holes[] = [{ w: info.width, h: info.height, px: new Uint8Array(data) }]; if (list[0].w & (list[0].w - 1) || list[0].h & (list[0].h - 1)) throw new Error(`${f}: a picture with holes is ${list[0].w} wide`);
      for (let a = list[0]; a.w > 1 && a.h > 1;) { const w = a.w >> 1, h = a.h >> 1, px = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const o = (y * a.w + x) * 2; px[y * w + x] = (a.px[o] + a.px[o + 1] + a.px[o + a.w] + a.px[o + a.w + 1] + 2) >> 2; } list.push(a = { w, h, px }); }
      holes.set(i, pictures.length); pictures.push(list);
    }
    for (const node of src.nodes) {
      if (node.mesh < 0) continue; const m = /^(.+?)_LOD(\d)$/.exec(node.name), name = m ? m[1] : `${f}/${node.name}`, lod = m ? +m[2] : 0, ps = src.meshes[node.mesh].prims.filter(p => src.materials[p.material]?.shader !== 'glass'), nv = ps.reduce((a, p) => a + p.attrs.POSITION.count, 0), ni = ps.reduce((a, p) => a + p.indices.length, 0);
      const s: Shape = { P: new Float32Array(nv * 3), UV: new Float32Array(nv * 2), sway: null, arms: null, idx: new Uint32Array(ni), of: new Uint8Array(ni / 3) }, lo: V3 = [1e9, 1e9, 1e9], hi: V3 = [-1e9, -1e9, -1e9]; let v = 0, i = 0;
      for (const p of ps) {
        const mat = src.materials[p.material], c = p.attrs.POSITION.count, C = p.attrs.COLOR_0, people = mat?.shader === 'crowd', P = p.attrs.POSITION.data; s.P.set(P as Float32Array, v * 3); if (p.attrs.TEXCOORD_0) s.UV.set(toFloat(p.attrs.TEXCOORD_0), v * 2); for (let k = 0; k < P.length; k++) { if (P[k] < lo[k % 3]) lo[k % 3] = P[k]; if (P[k] > hi[k % 3]) hi[k % 3] = P[k]; }
        if (C && (people || mat?.shader === 'foliage' || /^(oak|cypress|shrub|agave|pine|euca|palm|pampas|ceanothus|manzanita|fern|reeds|weed|bunting|flag)/.test(name))) { const cf = toFloat(C); if (people) s.arms ??= new Float32Array(nv * 2); else s.sway ??= new Float32Array(nv); for (let k = 0; k < c; k++) if (people) { s.arms![(v + k) * 2] = cf[k * C.size]; s.arms![(v + k) * 2 + 1] = cf[k * C.size + 1]; } else s.sway![v + k] = cf[k * C.size + 1]; }
        for (let k = 0; k < p.indices.length; k++) s.idx[i + k] = p.indices[k] + v; s.of.fill(holes.get(p.material) ?? 0, i / 3, (i + p.indices.length) / 3); v += c; i += p.indices.length;
      }
      let o = models.get(name); if (!o) { const pivot: V3 = [0, 0, 0]; for (let k = src.nodes.indexOf(node); k >= 0; k = src.nodes[k].parent) for (let a = 0; a < 3; a++) pivot[a] += src.nodes[k].t[a]; models.set(name, o = { levels: [], center: [0, 0, 0], radius: 0, pivot }); } o.levels[lod] = s; if (lod === 0 && ni) { o.center = [0, 1, 2].map(a => (lo[a] + hi[a]) / 2) as V3; o.radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2; }
    }
  }

  const all = onWheels(joinInstances(lists), { models } as unknown as Parameters<typeof onWheels>[1]), own: number[] = []; for (let i = 0; i < all.count; i++) { const name = all.types[all.type[i]]; if (!stays(name)) continue; if (!models.has(name)) throw new Error(`no model for ${name}`); own.push(i); }
  // where few small things are drawn (Quality.density, by the seed that scene.ts gives them) some of these stay away. Nobody misses them if their shadow was a light one
  const rnd = rng(11), firm = new Set(collectObstacles(lists, track).map(o => o.id)), seeds = Float32Array.from({ length: all.count }, (_, i) => rnd() * (firm.has(i) ? 0.34 : 1)), few = all.types.map(t => /^(shrub|rock_[a-f]$|agave|pampas|iceplant|ceanothus|manzanita|fern|reeds|weed|branch|leaf|driftwood|fan_)/.test(t));
  const n = own.length, ball = new Float32Array(n * 4), at = { s: 0, d: 0 }, beside = new Float32Array(n), turned = new Float32Array(n * 4); let hint = 0;
  own.forEach((i, k) => {
    const m = models.get(all.types[all.type[i]])!, s = all.scale[i] / 1000, q = quat.norm(all.quat.slice(i * 4, i * 4 + 4)), c = quat.rot(q, [m.center[0] * s, m.center[1] * s, m.center[2] * s]); turned.set(q, k * 4); ball.set([all.pos[i * 3] / 100 + c[0], all.pos[i * 3 + 1] / 100 + c[1], all.pos[i * 3 + 2] / 100 + c[2], m.radius * s * 1.05], k * 4);
    beside[k] = land.edge(ball[k * 4], ball[k * 4 + 2]); if (beside[k] >= 26) { track.projectTo(ball[k * 4], ball[k * 4 + 2], hint, at); hint = at.s; beside[k] = Math.abs(at.d); }
  });

  /** Height of what the eye sees at a place: the road with its shoulders, the deck of the bridge, or the land, as smooth as it is drawn. */
  const deck = track.data.bridge; function surface(x: number, z: number): number {
    const e = land.edge(x, z); if (e >= 26) return smooth(x, z); track.projectTo(x, z, hint, at); hint = at.s; const over = Math.abs(at.d) - track.halfWidth(at.s, at.d);
    if (at.s > deck.s0 && at.s < deck.s1) return over < 1.1 ? track.surfaceY(at.s, at.d) : smooth(x, z); if (over <= 2.2) return track.surfaceY(at.s, at.d); return over < 6 ? Math.max(land.height(x, z), land.raw(x, z) + 0.02) : smooth(x, z);
  }
  const wx = new Float64Array(4), wy = new Float64Array(4), spline = (w: Float64Array, t: number) => { const s = 1 - t; w[0] = s * s * s / 6; w[1] = (4 - 6 * t * t + 3 * t * t * t) / 6; w[2] = (4 - 6 * s * s + 3 * s * s * s) / 6; w[3] = t * t * t / 6; };
  function smooth(x: number, z: number): number { // hSmooth of terrain.ts
    const N = 2048; if (Math.max(Math.abs(x), Math.abs(z)) > 2040) return land.raw(x, z); const a = (x / 4096 + 0.5) * N - 0.5, b = (z / 4096 + 0.5) * N - 0.5, i = Math.floor(a), j = Math.floor(b); spline(wx, a - i); spline(wy, b - j); let h = 0; for (let q = 0; q < 4; q++) for (let k = 0; k < 4; k++) h += land.near[(j + q - 1) * N + i + k - 1] * wx[k] * wy[q]; return h;
  }
  /** How finely a thing is drawn: the same in all pages of a level, or there would be seams between them. Trees that stand far from the road throw a blurred shadow on it. */
  const finely = (k: number, fine: number, levels: number): number => { const tree = ball[k * 4 + 3] > 2.4 && levels > 3; return Math.min(levels - 1, fine === 0 ? (tree ? (beside[k] < 30 ? 0 : beside[k] < 70 ? 1 : 2) : 0) : fine === 1 ? (tree ? 2 : 1) : tree ? 3 : 2); };

  let light: V3 = [0, 0, 0]; const flat = new Float32Array(n * 3), basis = (d: V3) => { const r = v3.norm(v3.cross([0, 1, 0], d)); return { d, r, u: v3.cross(d, r) }; };              // things as the middle of the disc sees them: across, up, away
  const heights = new Float32Array(GRID * GRID), pts = new Float32Array(GRID * GRID * 3), work = { things: 0, looked: 0, drawn: 0 }, lots = Uint8Array.from({ length: 4096 }, (() => { const r = rng(3); return () => r() * 256; })());          // each point of a picture draws lots for holes that are smaller than itself
  let V = new Float32Array(1 << 18), T = new Float32Array(1 << 17), M = new Float32Array(1 << 17), I = new Uint32Array(1 << 18), O = new Uint8Array(1 << 16), S = new Float32Array(1 << 18), Z = new Float32Array(1 << 16);
  const grow = <A extends Float32Array | Uint32Array | Uint8Array>(a: A, need: number): A => { if (a.length >= need) return a; const b = new (a.constructor as new (n: number) => A)(Math.ceil(need * 1.5)); b.set(a as never); return b; };
  const shift = (i: number, o: Float64Array) => { o[0] = (0.5 + 0.7548776662 * i) % 1; o[1] = (0.5 + 0.5698402909 * i) % 1; o[2] = (0.5 + 0.6180339887 * i) % 1; }, sh = new Float64Array(3), LOW = AIR.map((h, i) => ((i ? AIR[i - 1] : 0.2) + h) / 2), TOP = AIR.map((h, i) => (i < AIR.length - 1 ? (AIR[i + 1] + h) / 2 : h * 1.3));

  function page(name: 'sun' | 'moon', level: number, pi: number, pj: number): { soil: Uint8Array; air: Uint8Array | null } {
    const to = name === 'sun' ? SUN : MOON, L = LEVELS[level], m = basis(to), wide = PAGE_U * L.u, long = PAGE_V * L.v, u0 = pi * wide, v0 = pj * long, step = wide / (GRID - 1), airy = L.air !== null, tall = airy ? TOP[AIR.length - 1] : 0.02; if (Math.abs(wide - long) > 1e-6) throw new Error('pages have to be squares');
    if (light !== to) { light = to; for (let k = 0; k < n; k++) { const p: V3 = [ball[k * 4], ball[k * 4 + 1], ball[k * 4 + 2]]; flat[k * 3] = v3.dot(p, m.r); flat[k * 3 + 1] = v3.dot(p, m.u); flat[k * 3 + 2] = -v3.dot(p, m.d); } }
    // everything is counted from the middle of the page
    const cu = u0 + wide / 2, cv = v0 + long / 2, ox = cu * ACROSS[0] + cv * AWAY[0], oz = cu * ACROSS[1] + cv * AWAY[1]; hint = track.project(ox, oz, hint).s; const oy = surface(ox, oz);
    for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) { const a = u0 + x * step, b = v0 + y * step, X = a * ACROSS[0] + b * AWAY[0], Q = a * ACROSS[1] + b * AWAY[1], k = y * GRID + x; heights[k] = surface(X, Q) - oy; pts[k * 3] = X - ox; pts[k * 3 + 1] = heights[k]; pts[k * 3 + 2] = Q - oz; }
    const seen = ({ d, r, u: up }: { d: V3; r: V3; u: V3 }) => {
      const lo: V3 = [1e9, 1e9, 1e9], hi: V3 = [-1e9, -1e9, -1e9]; for (let q = 0; q < pts.length; q += 3) { const x = pts[q], y = pts[q + 1], z = pts[q + 2], a = x * r[0] + z * r[2], b = x * up[0] + y * up[1] + z * up[2], c = -(x * d[0] + y * d[1] + z * d[2]); if (a < lo[0]) lo[0] = a; if (a > hi[0]) hi[0] = a; if (b < lo[1]) lo[1] = b; if (b > hi[1]) hi[1] = b; if (c < lo[2]) lo[2] = c; if (c > hi[2]) hi[2] = c; }
      hi[1] += tall * up[1]; lo[2] -= tall * d[1]; for (let a = 0; a < 2; a++) { const room = (hi[a] - lo[a]) * 0.01 + 0.02; lo[a] -= room; hi[a] += room; } return { lo, hi };
    }, box = seen(m), W = Math.ceil(wide / L.sharp[0]), H = Math.max(24, Math.ceil((box.hi[1] - box.lo[1]) / L.sharp[1])), da = v3.dot([ox, oy, oz], m.r), db = v3.dot([ox, oy, oz], m.u), dc = -v3.dot([ox, oy, oz], m.d);

    // who stands between the light and the page: seen from the light he covers a part of it. The nearest to the light first, and of each only the triangles that reach the page
    const who: number[] = []; for (let k = 0; k < n; k++) { const r = ball[k * 4 + 3], away = box.hi[2] - (flat[k * 3 + 2] - dc); if (away < -r) continue; const spread = (Math.max(0, away) + r) * DISC * 1.05 + 0.05 + r; if (flat[k * 3] - da < box.lo[0] - spread || flat[k * 3] - da > box.hi[0] + spread || flat[k * 3 + 1] - db < box.lo[1] - spread || flat[k * 3 + 1] - db > box.hi[1] + spread) continue; who.push(k); }
    who.sort((a, b) => flat[a * 3 + 2] - flat[b * 3 + 2]); let nv = 0, nt = 0, looked = 0;
    for (const k of who) {
      const q = own[k], s = all.scale[q] / 1000, qx = turned[k * 4], qy = turned[k * 4 + 1], qz = turned[k * 4 + 2], qw = turned[k * 4 + 3], X = all.pos[q * 3] / 100 - ox, Y = all.pos[q * 3 + 1] / 100 - oy, Q = all.pos[q * 3 + 2] / 100 - oz, forms = models.get(all.types[all.type[q]])!.levels, lod = finely(k, L.fine, forms.length), f = forms[lod], c = f.P.length / 3, half = few[all.type[q]] && seeds[q] > 0.6 ? 64 : 0, far = lod === 3 ? 128 : 0;
      const spread = (Math.max(0, box.hi[2] - (flat[k * 3 + 2] - dc)) + ball[k * 4 + 3]) * DISC * 1.05 + 0.05, x0 = box.lo[0] - spread, x1 = box.hi[0] + spread, y0 = box.lo[1] - spread, y1 = box.hi[1] + spread, phase = k * 1.7; V = grow(V, (nv + c) * 3); T = grow(T, (nv + c) * 2); M = grow(M, c * 2);
      for (let a = 0; a < c; a++) {
        let x = f.P[a * 3], y = f.P[a * 3 + 1]; const z0 = f.P[a * 3 + 2]; if (f.arms) for (let e = 0; e < 2; e++) { const w = f.arms[a * 2 + e]; if (w <= 0) continue; const by = w * (e ? -0.13 * Math.sin(phase * 1.3) : 0.13 * Math.sin(phase)), sx = e ? 0.19 : -0.19, dx = x - sx, dy = y - 1.42, C = Math.cos(by), D = Math.sin(by); x = sx + dx * C - dy * D; y = 1.42 + dx * D + dy * C; }           // people wave their arms
        x *= s; y *= s; const z = z0 * s, tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x), bend = f.sway ? f.sway[a] * f.sway[a] * 0.056 * s : 0, px = X + x + qw * tx + (qy * tz - qz * ty) + 0.93 * bend, py = Y + y + qw * ty + (qz * tx - qx * tz), pz = Q + z + qw * tz + (qx * ty - qy * tx) + 0.37 * bend, o = (nv + a) * 3;
        V[o] = px; V[o + 1] = py; V[o + 2] = pz; T[(nv + a) * 2] = f.UV[a * 2]; T[(nv + a) * 2 + 1] = f.UV[a * 2 + 1]; M[a * 2] = px * m.r[0] + pz * m.r[2]; M[a * 2 + 1] = px * m.u[0] + py * m.u[1] + pz * m.u[2];
      }
      const { idx, of } = f, nt0 = nt; I = grow(I, (nt + of.length) * 3); O = grow(O, nt + of.length); looked += of.length;
      for (let t = 0; t < of.length; t++) {
        const e = idx[t * 3], h = idx[t * 3 + 1], g = idx[t * 3 + 2], ax = M[e * 2], bx = M[h * 2], cx = M[g * 2], ay = M[e * 2 + 1], by = M[h * 2 + 1], cy = M[g * 2 + 1]; if ((ax < x0 && bx < x0 && cx < x0) || (ax > x1 && bx > x1 && cx > x1) || (ay < y0 && by < y0 && cy < y0) || (ay > y1 && by > y1 && cy > y1)) continue;
        I[nt * 3] = nv + e; I[nt * 3 + 1] = nv + h; I[nt * 3 + 2] = nv + g; O[nt++] = of[t] | half | (of[t] ? far : 0);
      } if (nt > nt0) nv += c;
    } if (pictures.length > 63) throw new Error('more pictures with holes than fit into six bits');
    work.things = who.length; work.looked = looked; work.drawn = nt; S = grow(S, nv * 3); Z = grow(Z, W * H); const soil = new Float32Array(PAGE_U * PAGE_V), air = airy ? new Float32Array(AIR_U * AIR_V * AIR.length) : null;

    for (let k = 0; k < L.views; k++) {
      const turn = k * 2.39996323, off = Math.sqrt((k + 0.5) / L.views) * DISC, w = basis(v3.norm(v3.add(to, v3.add(v3.mul(m.r, Math.cos(turn) * off), v3.mul(m.u, Math.sin(turn) * off))))), { lo, hi } = seen(w), sx = W / (hi[0] - lo[0]), sy = H / (hi[1] - lo[1]);
      const r0 = w.r[0] * sx, r2 = w.r[2] * sx, rc = -lo[0] * sx, b0 = w.u[0] * sy, b1 = w.u[1] * sy, b2 = w.u[2] * sy, bc = -lo[1] * sy, d0 = -w.d[0], d1 = -w.d[1], d2 = -w.d[2];
      for (let a = 0, o = 0; a < nv; a++, o += 3) { const x = V[o], y = V[o + 1], z = V[o + 2]; S[o] = x * r0 + z * r2 + rc; S[o + 1] = x * b0 + y * b1 + z * b2 + bc; S[o + 2] = x * d0 + y * d1 + z * d2; }
      Z.fill(1e9, 0, W * H); draw(nt, W, H, k);
      // light that arrives, between the four nearest points of the picture
      const ask = (u: number, v: number, h: number): number => {
        const x = u * ACROSS[0] + v * AWAY[0], z = u * ACROSS[1] + v * AWAY[1], X = Math.min(W - 1.001, Math.max(0, x * r0 + z * r2 + rc - 0.5)), Y = Math.min(H - 1.001, Math.max(0, x * b0 + h * b1 + z * b2 + bc - 0.5)), d = x * d0 + h * d1 + z * d2, i = X | 0, j = Y | 0, p = X - i, q = Y - j, o = j * W + i; return ((d <= Z[o] ? 1 - p : 0) + (d <= Z[o + 1] ? p : 0)) * (1 - q) + ((d <= Z[o + W] ? 1 - p : 0) + (d <= Z[o + W + 1] ? p : 0)) * q;
      }, high = (u: number, v: number): number => { const a = Math.min(GRID - 1.001, Math.max(0, u / step)), b = Math.min(GRID - 1.001, Math.max(0, v / step)), i = a | 0, j = b | 0, p = a - i, q = b - j, o = j * GRID + i; return (heights[o] * (1 - p) + heights[o + 1] * p) * (1 - q) + (heights[o + GRID] * (1 - p) + heights[o + GRID + 1] * p) * q; };
      for (let l = 0; l < L.looks; l++) {
        shift(k + l * L.views, sh); const [s0, s1, s2] = sh; for (let y = 0, o = 0; y < PAGE_V; y++) { const v = (y + s1) * L.v; for (let x = 0; x < PAGE_U; x++) { const u = (x + s0) * L.u; soil[o++] += ask(u - wide / 2, v - long / 2, high(u, v) + 0.01); } }
        if (air) { const [au, av] = L.air!; for (let c = 0; c < AIR.length; c++) { const j0 = (s0 + c * 0.37) % 1, j1 = (s1 + c * 0.71) % 1, up = LOW[c] + (TOP[c] - LOW[c]) * ((s2 + c * 0.13) % 1); for (let y = 0; y < AIR_V; y++) for (let x = 0; x < AIR_U; x++) { const u = (x + j0) * au, v = (y + j1) * av; air[(y * AIR_U + x) * AIR.length + c] += ask(u - wide / 2, v - long / 2, high(u, v) + up); } } }
      }
    }
    const bytes = (a: Float32Array) => Uint8Array.from(a, x => Math.round(x / (L.views * L.looks) * 255)); return { soil: bytes(soil), air: air && bytes(air) };
  }
  /** The triangles into the picture Z of the nearest depths, W points wide and H high. `k`: which point of the disc looks; light things are only there for every second one. */
  function draw(nt: number, W: number, H: number, k: number): void {
    const lx = k * 17 & 63, ly = k * 29 & 63; for (let t = 0; t < nt; t++) {
      const o = O[t]; if (o & 64 && k & 1) continue; const ia = I[t * 3], ib = I[t * 3 + 1], ic = I[t * 3 + 2], ax = S[ia * 3], ay = S[ia * 3 + 1], az = S[ia * 3 + 2], bx = S[ib * 3], by = S[ib * 3 + 1], bz = S[ib * 3 + 2], cx = S[ic * 3], cy = S[ic * 3 + 1], cz = S[ic * 3 + 2];
      const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)), y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy) - 0.5) - 1); if (y0 > y1 || (ax < 0 && bx < 0 && cx < 0) || (ax > W && bx > W && cx > W)) continue;
      const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay); if (Math.abs(area) < 1e-9) continue; const k1 = 1 / area, zx = ((bz - az) * (cy - ay) - (cz - az) * (by - ay)) * k1, zy = ((cz - az) * (bx - ax) - (bz - az) * (cx - ax)) * k1, pic = o & 63;
      let px: Uint8Array | null = null, pw = 0, ph = 0, ux = 0, uy = 0, vx = 0, vy = 0, u0 = 0, v0 = 0, cut = 0, span = 0;
      if (pic) { // the level of the picture where one of its texels is as large as one point
        const l = pictures[pic], w = l[0].w, h = l[0].h, au = T[ia * 2], av = T[ia * 2 + 1], du = T[ib * 2] - au, dv = T[ib * 2 + 1] - av, eu = T[ic * 2] - au, ev = T[ic * 2 + 1] - av, q = l[Math.min(l.length - 1, Math.max(0, Math.round(0.5 * Math.log2(Math.abs((du * ev - eu * dv) * w * h * k1) + 1e-9))))]; px = q.px; pw = q.w; ph = q.h;
        ux = (du * (cy - ay) - eu * (by - ay)) * k1 * pw; uy = (eu * (bx - ax) - du * (cx - ax)) * k1 * pw; vx = (dv * (cy - ay) - ev * (by - ay)) * k1 * ph; vy = (ev * (bx - ax) - dv * (cx - ax)) * k1 * ph; u0 = au * pw; v0 = av * ph; cut = o & 128 ? 38 : 18; span = o & 128 ? 0.1 : 0.7;
      }
      for (let y = y0; y <= y1; y++) {
        const yc = y + 0.5; let l = 1e9, r = -1e9; if (ay <= yc !== by <= yc) { const x = ax + (bx - ax) * (yc - ay) / (by - ay); if (x < l) l = x; if (x > r) r = x; } if (by <= yc !== cy <= yc) { const x = bx + (cx - bx) * (yc - by) / (cy - by); if (x < l) l = x; if (x > r) r = x; } if (cy <= yc !== ay <= yc) { const x = cx + (ax - cx) * (yc - cy) / (ay - cy); if (x < l) l = x; if (x > r) r = x; }
        const x0 = Math.max(0, Math.ceil(l - 0.5)), x1 = Math.min(W - 1, Math.ceil(r - 0.5) - 1), row = y * W; for (let x = x0; x <= x1; x++) {
          const fx = x + 0.5 - ax, fy = yc - ay, z = az + zx * fx + zy * fy; if (z >= Z[row + x]) continue;
          if (px) { const iu = Math.floor(u0 + ux * fx + uy * fy) & (pw - 1), iv = Math.floor(v0 + vx * fx + vy * fy) & (ph - 1); if (px[iv * pw + iu] < cut + span * lots[((y + ly) & 63) << 6 | ((x + lx) & 63)]) continue; }
          Z[row + x] = z;
        }
      }
    }
  }
  return { count: n, surface, page, work };
}

/** What the hills leave of the light, to go with what `page` says about things: on the ground as the baked sun of the land has it, by night too; above it reckoned in the same way (sun_march in art/world/bake.py). */
export async function createHills(assets: string, surface: (x: number, z: number) => number): Promise<(level: number, i: number, j: number, soil: Uint8Array, air: Uint8Array | null) => void> {
  const raw = (p: string) => { const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; }, files = { has: () => true, url: (p: string) => p, progress: () => 1, bytes: async (p: string) => raw(p), json: async (p: string) => JSON.parse(readFileSync(join(assets, p), 'utf8')) } as Files;
  const map = await decodePng(raw('world/sunvis.png')), land = await loadLand(files, createTrack(await files.json<TrackData>('world/track.json'))), N = map.w, HALF = 2048, sx = -AWAY[0], sz = -AWAY[1], rise = SUN[1] / Math.hypot(SUN[0], SUN[2]);
  const ground = (x: number, z: number): number => { if (Math.max(Math.abs(x), Math.abs(z)) > HALF - 2) return 1; const u = (x + HALF) / (2 * HALF) * N - 0.5, v = (z + HALF) / (2 * HALF) * N - 0.5, i = Math.floor(u), j = Math.floor(v), p = u - i, q = v - j, at = (a: number, b: number) => map.data[Math.min(N - 1, Math.max(0, b)) * N + Math.min(N - 1, Math.max(0, a))]; return ((at(i, j) * (1 - p) + at(i + 1, j) * p) * (1 - q) + (at(i, j + 1) * (1 - p) + at(i + 1, j + 1) * p) * q) / 255; };
  const above = (x: number, y: number, z: number): number => { let v = 1; for (let t = 1.8, n = 0; n < 400; n++) { const px = x + sx * t, pz = z + sz * t, h = y + rise * t; if (h > 640 || Math.max(Math.abs(px), Math.abs(pz)) > 16000) break; const g = land.raw(px, pz), c = (h - g) / (0.0046 * t + 0.55); if (c < 1) { if (c <= -1) return 0; const q = 0.5 + 0.5 * c; v = Math.min(v, q * q * (3 - 2 * q)); } t += Math.max(1.4, (h - g) * 0.7); } return v; };
  return (level, i, j, soil, air) => {
    const L = LEVELS[level], u0 = i * PAGE_U * L.u, v0 = j * PAGE_V * L.v, X = (u: number, v: number) => u * ACROSS[0] + v * AWAY[0], Z = (u: number, v: number) => u * ACROSS[1] + v * AWAY[1];
    for (let y = 0; y < PAGE_V; y++) for (let x = 0; x < PAGE_U; x++) { const u = u0 + (x + 0.5) * L.u, v = v0 + (y + 0.5) * L.v; soil[y * PAGE_U + x] = Math.round(soil[y * PAGE_U + x] * ground(X(u, v), Z(u, v))); }
    if (air) for (let y = 0; y < AIR_V; y++) for (let x = 0; x < AIR_U; x++) { const u = u0 + (x + 0.5) * L.air![0], v = v0 + (y + 0.5) * L.air![1], a = X(u, v), b = Z(u, v), g = surface(a, b), low = ground(a, b); for (let c = 0; c < AIR.length; c++) { const k = (y * AIR_U + x) * AIR.length + c; if (air[k]) air[k] = Math.round(air[k] * Math.max(low, above(a, g + AIR[c], b))); } }
  };
}
