/** Chooses in JavaScript what CULL (wgsl/objects.ts) chooses on the graphics card: which of the things that stand still each view draws, and how finely. Same rules, same result.
 *  The land is divided into squares of 80 m. A square that nobody sees costs one look, whatever stands in it; and where all things of a kind in a square are seen at the same
 *  level, which is most of what is far away, they are taken together. Of what a hill hides (sight.ts) nothing is even looked at: whole squares and kinds without anything to see are not in the lists that the
 *  camera goes through, and these lists only change where the lens comes to another piece of road. No clock, no graphics card in here. */
import { whole } from '../math.ts';

export interface Kind {
  /** Sphere around the model, distances where its levels end (the last one: where it vanishes), number of levels. */ center: ArrayLike<number>; radius: number; lod: ArrayLike<number>; levels: number;
  /** Throws a shadow; is one of the small things that can be left out; how far its shadow stretches the sphere. */ casts: boolean; small: boolean; stretch: number;
  /** Who they are, sorted by square, and the squares: middle, radius, smallest and largest scale, first and last member. */ members: Uint32Array; cells: Float32Array;
}
/** Lists of a kind: camera and two shadow boxes, four levels each. */
export const LISTS = 12;
export interface Cull {
  /** `scale` stretches all distances, `density` is the share of small things that is drawn. */
  run(planes: Float32Array, boxes: readonly Float32Array[], active: readonly boolean[], eye: ArrayLike<number>, scale: number, density: number): void;
  /** Numbers of the things, list after list, with the fade between two levels in their upper bits as the vertex shader wants it. */ readonly ids: Uint32Array; readonly used: number;
  /** Where the list of kind * 12 + view * 4 + level begins, and how long it is. */ readonly start: Uint32Array; readonly count: Uint32Array;
  /** Takes a thing out (scale 0) or puts it back. */ hide(thing: number, scale: number): void;
  /** One bit for each thing: 0 = a hill stands before it, so the camera leaves it out, until this is told anew. Null: none is hidden. Shadows go by their boxes alone. */ see(bits: Uint32Array | null): void;
}

/** `sizes`: twelve numbers for each thing as in the shader's table: place, scale, turn, -, -, seed, -. */
export const createCull = (kinds: readonly Kind[], sizes: Float32Array, n: number): Cull => whole(cullInPieces(kinds, sizes, n));
/** The same, with a stop now and then: fifty thousand things take longer than a picture may wait. */
export function* cullInPieces(kinds: readonly Kind[], sizes: Float32Array, n: number): Generator<void, Cull> {
  // groups: the things of one kind in one square, all groups of a square one after the other
  const groups: { square: number; kind: number; c: number }[] = []; kinds.forEach((k, kind) => { for (let c = 0; c < k.cells.length; c += 8) { const o = k.members[k.cells[c + 6]] * 12; groups.push({ square: Math.floor(sizes[o] / 80 + 512) * 1024 + Math.floor(sizes[o + 2] / 80 + 512), kind, c }); } }); yield; groups.sort((a, b) => a.square - b.square || a.kind - b.kind);
  yield;
  const total = kinds.reduce((a, k) => a + k.members.length, 0), at = new Uint32Array(n), P = new Float32Array(total * 4), S = new Float32Array(total), seed = new Float32Array(total), who = new Uint32Array(total);
  const G = new Float32Array(groups.length * 6), first = new Uint32Array(groups.length), last = new Uint32Array(groups.length), end = new Uint32Array(groups.length), kindOf = new Uint16Array(groups.length), boxes_: number[] = [], from: number[] = []; let t = 0;
  yield; for (let i = 0; i < groups.length; i++) { const g = groups[i]; if (i % 48 === 47) yield;
    const k = kinds[g.kind], C = k.cells, own = k.members.slice(C[g.c + 6], C[g.c + 7]).sort((a, b) => sizes[a * 12 + 10] - sizes[b * 12 + 10]); kindOf[i] = g.kind; first[i] = t; for (let a = 0; a < 6; a++) G[i * 6 + a] = C[g.c + a];
    for (const m of own) { // the middle of the model where it stands, turned and scaled
      const o = m * 12, s = sizes[o + 3], qx = sizes[o + 4], qy = sizes[o + 5], qz = sizes[o + 6], qw = sizes[o + 7], x = k.center[0] * s, y = k.center[1] * s, z = k.center[2] * s, a = 2 * (qy * z - qz * y), b = 2 * (qz * x - qx * z), c = 2 * (qx * y - qy * x);
      P[t * 4] = sizes[o] + x + qw * a + (qy * c - qz * b); P[t * 4 + 1] = sizes[o + 1] + y + qw * b + (qz * a - qx * c); P[t * 4 + 2] = sizes[o + 2] + z + qw * c + (qx * b - qy * a); P[t * 4 + 3] = k.radius * s; S[t] = s; seed[t] = sizes[o + 10]; who[t] = m; at[m] = t++;
    }
    last[i] = end[i] = t; const [X, Y, Z, R] = G.subarray(i * 6), b = i && groups[i - 1].square === g.square ? boxes_.length - 6 : -1;
    if (b < 0) { from.push(i); boxes_.push(X - R, Y - R, Z - R, X + R, Y + R, Z + R); } else for (let a = 0; a < 3; a++) { const v = [X, Y, Z][a]; boxes_[b + a] = Math.min(boxes_[b + a], v - R); boxes_[b + 3 + a] = Math.max(boxes_[b + 3 + a], v + R); }
  }
  const B = new Float32Array(boxes_), squares = from.length, start_ = new Uint32Array([...from, groups.length]), start = new Uint32Array(kinds.length * LISTS), count = new Uint32Array(kinds.length * LISTS), len = new Uint32Array(kinds.length * LISTS), lists: Uint32Array[] = Array.from({ length: kinds.length * LISTS }, () => new Uint32Array(8)); let ids = new Uint32Array(8192), used = 0, few = 1;
  const room = (l: number, more: number) => { const a = lists[l]; if (len[l] + more <= a.length) return a; const b = new Uint32Array((len[l] + more) * 2); b.set(a); return lists[l] = b; }, put = (l: number, v: number) => { room(l, 1)[len[l]] = v; len[l]++; };
  /** For each shadow box: how long its rows are, and how deep a thing may lie in it. */
  const across = new Float64Array(2), along = new Float64Array(2), high = new Float64Array(2), round = new Float64Array(2);
  /** What the camera goes through: of each group those that no hill hides, still in the order of their seeds, up to `till`; the groups that have any, square by square; and the squares that have such groups. */
  const shown = Uint32Array.from({ length: total }, (_, i) => i), till = last.slice(), openGroup = new Uint32Array(groups.length), openAt = new Uint32Array(squares + 1), openSquare = new Uint32Array(squares), clear = new Uint32Array(n + 31 >> 5).fill(0xffffffff), stale = new Uint8Array(groups.length); let open = 0;
  const groupOf = new Uint32Array(total); groups.forEach((_, i) => groupOf.fill(i, first[i], last[i]));
  const sift = (g: number) => { let m = first[g]; for (let i = m, e = end[g]; i < e; i++) if (clear[who[i] >> 5] >>> (who[i] & 31) & 1) shown[m++] = i; till[g] = m; };
  const gather = () => { open = 0; let m = 0; for (let q = 0; q < squares; q++) { const was = m; for (let g = start_[q], e = start_[q + 1]; g < e; g++) if (till[g] > first[g]) openGroup[m++] = g; if (m > was) { openSquare[open] = q; openAt[open++] = was; } } openAt[open] = m; }; gather();
  return {
    start, count, get ids() { return ids; }, get used() { return used; }, hide(thing, scale) { if (thing < n) S[at[thing]] = scale; },
    see(bits) {
      let some = false; for (let w = 0; w < clear.length; w++) { const now = bits ? bits[w] : -1; let x = now ^ clear[w]; if (!x) continue; clear[w] = now; for (; x; x &= x - 1) { const thing = w * 32 + 31 - Math.clz32(x & -x); if (thing < n) { stale[groupOf[at[thing]]] = 1; some = true; } } }
      if (!some) return; for (let g = 0; g < stale.length; g++) if (stale[g]) { stale[g] = 0; sift(g); } gather();
    },
    run(planes, boxes, active, eye, scale, density) {
      if (density !== few) { few = density; for (let i = 0; i < groups.length; i++) { let e = last[i]; if (kinds[kindOf[i]].small) while (e > first[i] && seed[e - 1] > density) e--; end[i] = e; sift(i); } gather(); }
      const ex = eye[0], ey = eye[1], ez = eye[2], views = Math.min(2, boxes.length); len.fill(0); used = 0;
      for (let k = 0; k < open; k++) {
        // the whole square: outside of what the camera sees, partly in it, or all of it inside
        const q = openSquare[k], x0 = B[q * 6], y0 = B[q * 6 + 1], z0 = B[q * 6 + 2], x1 = B[q * 6 + 3], y1 = B[q * 6 + 4], z1 = B[q * 6 + 5]; let all = 2;
        for (let p = 0; p < 24; p += 4) { const a = planes[p], b = planes[p + 1], c = planes[p + 2], w = planes[p + 3]; if (a * (a > 0 ? x1 : x0) + b * (b > 0 ? y1 : y0) + c * (c > 0 ? z1 : z0) + w < 0) { all = 0; break; } if (a * (a > 0 ? x0 : x1) + b * (b > 0 ? y0 : y1) + c * (c > 0 ? z0 : z1) + w < 0) all = 1; }
        if (!all) continue;
        for (let h = openAt[k], he = openAt[k + 1]; h < he; h++) {
          const g = openGroup[h], kind = kindOf[g], K = kinds[kind], X = G[g * 6], Y = G[g * 6 + 1], Z = G[g * 6 + 2], R = G[g * 6 + 3], gone = K.lod[3], far = Math.sqrt((X - ex) * (X - ex) + (Y - ey) * (Y - ey) + (Z - ez) * (Z - ez)), near = (far - R) / (scale * G[g * 6 + 5]); if (near > gone) continue;
          let seen = all; if (seen === 1) { seen = 2; for (let p = 0; p < 24; p += 4) { const s = planes[p] * X + planes[p + 1] * Y + planes[p + 2] * Z + planes[p + 3]; if (s < -R) { seen = 0; break; } if (s < R) seen = 1; } } if (!seen) continue;
          const levels = K.levels, l0 = K.lod[0], l1 = K.lod[1], l2 = K.lod[2], base = kind * LISTS, i0 = first[g], i1 = till[g];
          if (seen === 2) { // all of them at one level, and none about to change?
            const away = (far + R) / (scale * G[g * 6 + 4]), l = Math.min(near > l2 ? 3 : near > l1 ? 2 : near > l0 ? 1 : 0, levels - 1); if (away < 0.9 * (l + 1 < levels ? K.lod[l] : gone)) { const list = room(base + l, i1 - i0); let m = len[base + l]; for (let i = i0; i < i1; i++) list[m++] = who[shown[i]]; len[base + l] = m; continue; }
          }
          for (let j = i0; j < i1; j++) {
            const i = shown[j], x = P[i * 4], y = P[i * 4 + 1], z = P[i * 4 + 2], r = P[i * 4 + 3], dx = x - ex, dy = y - ey, dz = z - ez, d = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - r * 0.5, 0) / (scale * S[i]); if (!(d <= gone)) continue;
            if (seen === 1) { let on = true; for (let p = 0; p < 24; p += 4) if (planes[p] * x + planes[p + 1] * y + planes[p + 2] * z + planes[p + 3] < -r) { on = false; break; } if (!on) continue; }
            // over the last tenth of its range a level fades into the next one
            const l = Math.min(d > l2 ? 3 : d > l1 ? 2 : d > l0 ? 1 : 0, levels - 1), f = (d / (l + 1 < levels ? K.lod[l] : gone) - 0.9) * 10;
            if (f <= 0) put(base + l, who[i]); else { const v = who[i] | (f >= 1 ? 255 : Math.floor(f * 255)) << 20; if (f < 1) put(base + l, v); if (l + 1 < levels) put(base + l + 1, v | 1 << 28); }
          }
        }
      }
      // the shadow boxes: what stands behind a hill can still throw a shadow over it
      let any = false; for (let b = 0; b < views; b++) { if (!active[b]) continue; any = true; const m = boxes[b]; across[b] = Math.hypot(m[0], m[4], m[8]); high[b] = Math.hypot(m[1], m[5], m[9]); along[b] = Math.hypot(m[2], m[6], m[10]); round[b] = 1 / across[b]; }
      if (any) for (let q = 0; q < squares; q++) {
        const x0 = B[q * 6], y0 = B[q * 6 + 1], z0 = B[q * 6 + 2], x1 = B[q * 6 + 3], y1 = B[q * 6 + 4], z1 = B[q * 6 + 5], x = (x0 + x1) / 2, y = (y0 + y1) / 2, z = (z0 + z1) / 2, hx = (x1 - x0) / 2, hy = (y1 - y0) / 2, hz = (z1 - z0) / 2, W = Math.max(hx, hz) * 0.2; let shade = 0;                 // room for what stretches a shadow: a tenth of the size
        for (let b = 0; b < views; b++) {
          if (!active[b]) continue; const m = boxes[b]; if (Math.abs(m[0] * x + m[4] * y + m[8] * z + m[12]) <= 1 + Math.abs(m[0]) * hx + Math.abs(m[4]) * hy + Math.abs(m[8]) * hz + W * across[b] && Math.abs(m[1] * x + m[5] * y + m[9] * z + m[13]) <= 1 + Math.abs(m[1]) * hx + Math.abs(m[5]) * hy + Math.abs(m[9]) * hz + W * high[b]) shade |= 1 << b;
        }
        if (shade) for (let g = start_[q], ge = start_[q + 1]; g < ge; g++) {
          const kind = kindOf[g], K = kinds[kind]; if (!K.casts) continue; const X = G[g * 6], Y = G[g * 6 + 1], Z = G[g * 6 + 2], R = G[g * 6 + 3], gone = K.lod[3], far = Math.sqrt((X - ex) * (X - ex) + (Y - ey) * (Y - ey) + (Z - ez) * (Z - ez)); if ((far - R) / (scale * G[g * 6 + 5]) > gone) continue;
          let cast = 0; for (let b = 0; b < views; b++) { if (!(shade & 1 << b)) continue; const m = boxes[b], w = R * K.stretch; if (Math.abs(m[0] * X + m[4] * Y + m[8] * Z + m[12]) <= 1 + w * across[b] && Math.abs(m[1] * X + m[5] * Y + m[9] * Z + m[13]) <= 1 + w * high[b] && m[2] * X + m[6] * Y + m[10] * Z + m[14] <= 0.5 + (round[b] + 2 * R + 2) * along[b]) cast |= 1 << b; } if (!cast) continue;
          const levels = K.levels, l0 = K.lod[0], l1 = K.lod[1], l2 = K.lod[2], base = kind * LISTS, stretch = K.stretch; for (let i = first[g], e = end[g]; i < e; i++) {
            const x = P[i * 4], y = P[i * 4 + 1], z = P[i * 4 + 2], r = P[i * 4 + 3], dx = x - ex, dy = y - ey, dz = z - ez, d = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - r * 0.5, 0) / (scale * S[i]); if (!(d <= gone)) continue; const l = Math.min(d > l2 ? 3 : d > l1 ? 2 : d > l0 ? 1 : 0, levels - 1);
            for (let b = 0; b < views; b++) {
              if (!(cast & 1 << b)) continue; const m = boxes[b], w = r * stretch, depth = m[2] * x + m[6] * y + m[10] * z + m[14];
              if (Math.abs(m[0] * x + m[4] * y + m[8] * z + m[12]) > 1 + w * across[b] || Math.abs(m[1] * x + m[5] * y + m[9] * z + m[13]) > 1 + w * high[b] || depth > 1.05 || depth > 0.5 + (round[b] + r + 2) * along[b]) continue;
              put(base + 4 + b * 4 + Math.min(l + b, levels - 1), who[i]);                                    // already the second box takes the next coarser level
            }
          }
        }
      }
      for (let l = 0; l < len.length; l++) { const m = count[l] = len[l]; if (!m) continue; if (used + m > ids.length) { const more = new Uint32Array((used + m) * 2); more.set(ids); ids = more; } start[l] = used; const a = lists[l]; for (let i = 0; i < m; i++) ids[used + i] = a[i]; used += m; }
    },
  };
}
