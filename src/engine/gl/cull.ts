/** Chooses in JavaScript what CULL (wgsl/objects.ts) chooses on the graphics card: which of the things that stand still each view draws, and how finely. Same rules, same result.
 *  Things of a kind are sorted into squares of 80 m, and whole squares are left out first, so that what is far away costs next to nothing. No clock, no graphics card in here. */

export interface Kind {
  /** Sphere around the model, distances where its levels end (the last one: where it vanishes), number of levels. */ center: ArrayLike<number>; radius: number; lod: ArrayLike<number>; levels: number;
  /** Throws a shadow; is one of the small things that can be left out; how far its shadow stretches the sphere. */ casts: boolean; small: boolean; stretch: number;
  /** Who they are, sorted by square, and the squares: middle, radius, smallest and largest scale, first and last member. */ members: Uint32Array; cells: Float32Array;
}
/** Lists of a kind: camera and two shadow boxes, four levels each. */
export const LISTS = 12;
export interface Cull {
  /** `sizes`: twelve numbers for each thing as in the shader's table: place, scale, turn, -, -, seed, -. */
  run(planes: Float32Array, boxes: readonly Float32Array[], active: readonly boolean[], eye: ArrayLike<number>, scale: number, density: number): void;
  /** Numbers of the things, list after list, with the fade between two levels in their upper bits as the vertex shader wants it. */ readonly ids: Uint32Array; readonly used: number;
  /** Where the list of kind * 12 + view * 4 + level begins, and how long it is. */ readonly start: Uint32Array; readonly count: Uint32Array;
  /** Takes a thing out (scale 0) or puts it back. */ hide(thing: number, scale: number): void;
}

export function createCull(kinds: readonly Kind[], sizes: Float32Array, n: number): Cull {
  const total = kinds.reduce((a, k) => a + k.members.length, 0), at = new Uint32Array(n), P = new Float32Array(total * 4), S = new Float32Array(total * 2), who = new Uint32Array(total), from = new Uint32Array(kinds.length), most = kinds.reduce((a, k) => Math.max(a, k.members.length), 1); let t = 0;
  kinds.forEach((k, i) => { from[i] = t; for (const m of k.members) {
    const o = m * 12, s = sizes[o + 3], qx = sizes[o + 4], qy = sizes[o + 5], qz = sizes[o + 6], qw = sizes[o + 7], x = k.center[0] * s, y = k.center[1] * s, z = k.center[2] * s, a = 2 * (qy * z - qz * y), b = 2 * (qz * x - qx * z), c = 2 * (qx * y - qy * x);
    P[t * 4] = sizes[o] + x + qw * a + (qy * c - qz * b); P[t * 4 + 1] = sizes[o + 1] + y + qw * b + (qz * a - qx * c); P[t * 4 + 2] = sizes[o + 2] + z + qw * c + (qx * b - qy * a); P[t * 4 + 3] = k.radius * s; S[t * 2] = s; S[t * 2 + 1] = sizes[o + 10]; who[t] = m; at[m] = t++;
  } });
  const start = new Uint32Array(kinds.length * LISTS), count = new Uint32Array(kinds.length * LISTS), lists = Array.from({ length: LISTS }, () => new Uint32Array(most)), len = new Uint32Array(LISTS); let ids = new Uint32Array(8192), used = 0;
  /** For each shadow box: how long its rows are, and how deep a thing may lie in it. */
  const across = new Float64Array(2), along = new Float64Array(2), high = new Float64Array(2), round = new Float64Array(2);
  return {
    start, count, get ids() { return ids; }, get used() { return used; }, hide(thing, scale) { if (thing < n) S[at[thing] * 2] = scale; },
    run(planes, boxes, active, eye, scale, density) {
      const ex = eye[0], ey = eye[1], ez = eye[2], views = Math.min(2, boxes.length); used = 0;
      for (let b = 0; b < views; b++) { const m = boxes[b]; across[b] = Math.hypot(m[0], m[4], m[8]); high[b] = Math.hypot(m[1], m[5], m[9]); along[b] = Math.hypot(m[2], m[6], m[10]); round[b] = 1 / across[b]; }
      for (let k = 0; k < kinds.length; k++) {
        const K = kinds[k], C = K.cells, base = from[k], levels = K.levels, l0 = K.lod[0], l1 = K.lod[1], l2 = K.lod[2], gone = K.lod[3], few = K.small && density < 1, stretch = K.stretch; len.fill(0);
        for (let c = 0; c < C.length; c += 8) {
          const X = C[c], Y = C[c + 1], Z = C[c + 2], R = C[c + 3], far = Math.sqrt((X - ex) * (X - ex) + (Y - ey) * (Y - ey) + (Z - ez) * (Z - ez)); if (far - R > gone * scale * C[c + 5]) continue;
          // the whole square: outside of what the camera sees, partly in it, or all of it inside; and which shadow boxes it can touch
          let seen = 2; for (let p = 0; p < 24; p += 4) { const s = planes[p] * X + planes[p + 1] * Y + planes[p + 2] * Z + planes[p + 3]; if (s < -R) { seen = 0; break; } if (s < R) seen = 1; }
          let cast = 0; if (K.casts) for (let b = 0; b < views; b++) { if (!active[b]) continue; const m = boxes[b], w = R * stretch; if (Math.abs(m[0] * X + m[4] * Y + m[8] * Z + m[12]) <= 1 + w * across[b] && Math.abs(m[1] * X + m[5] * Y + m[9] * Z + m[13]) <= 1 + w * high[b] && m[2] * X + m[6] * Y + m[10] * Z + m[14] <= 0.5 + (round[b] + 2 * R + 2) * along[b]) cast |= 1 << b; }
          if (!seen && !cast) continue;
          for (let i = base + C[c + 6], end = base + C[c + 7]; i < end; i++) {
            if (few && S[i * 2 + 1] > density) continue; const x = P[i * 4], y = P[i * 4 + 1], z = P[i * 4 + 2], r = P[i * 4 + 3], dx = x - ex, dy = y - ey, dz = z - ez, d = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - r * 0.5, 0) / (scale * S[i * 2]); if (!(d <= gone)) continue;
            let l = d > l2 ? 3 : d > l1 ? 2 : d > l0 ? 1 : 0; if (l > levels - 1) l = levels - 1; let on = seen > 0;
            if (seen === 1) for (let p = 0; p < 24; p += 4) if (planes[p] * x + planes[p + 1] * y + planes[p + 2] * z + planes[p + 3] < -r) { on = false; break; }
            if (on) {
              const f = (d / (l + 1 < levels ? K.lod[l] : gone) - 0.9) * 10;
              if (f <= 0) lists[l][len[l]++] = who[i]; else { const q = who[i] | (f >= 1 ? 255 : Math.floor(f * 255)) << 20; if (f < 1) lists[l][len[l]++] = q; if (l + 1 < levels) lists[l + 1][len[l + 1]++] = q | 1 << 28; }
            }
            if (cast) for (let b = 0; b < views; b++) {
              if (!(cast & 1 << b)) continue; const m = boxes[b], w = r * stretch, depth = m[2] * x + m[6] * y + m[10] * z + m[14];
              if (Math.abs(m[0] * x + m[4] * y + m[8] * z + m[12]) > 1 + w * across[b] || Math.abs(m[1] * x + m[5] * y + m[9] * z + m[13]) > 1 + w * high[b] || depth > 1.05 || depth > 0.5 + (round[b] + r + 2) * along[b]) continue;
              const s = 4 + b * 4 + Math.min(l + b, levels - 1); lists[s][len[s]++] = who[i];                 // already the second box takes the next coarser level
            }
          }
        }
        for (let s = 0; s < LISTS; s++) { const m = len[s], o = k * LISTS + s; count[o] = m; if (!m) continue; if (used + m > ids.length) { const more = new Uint32Array((used + m) * 2); more.set(ids); ids = more; } start[o] = used; const list = lists[s]; for (let i = 0; i < m; i++) ids[used + i] = list[i]; used += m; }
      }
    },
  };
}
