/** Small column-major matrix, vector and quaternion helpers. Matrices are Float32Array(16), written into `out`. */
export type V3 = [number, number, number];
export type Mat4 = Float32Array;

export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const sat = (x: number) => clamp(x, 0, 1);
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth = (a: number, b: number, x: number) => { const t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); };
/** Frame-rate independent approach of `a` to `b`; `rate` is per second. */
export const damp = (a: number, b: number, rate: number, dt: number) => b + (a - b) * Math.exp(-rate * dt);
export const wrapPi = (a: number) => { a = (a + Math.PI) % (Math.PI * 2); return a < 0 ? a + Math.PI : a - Math.PI; };

export const v3 = {
  add: (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k],
  mad: (a: V3, b: V3, k: number): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k],
  dot: (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a: V3) => Math.hypot(a[0], a[1], a[2]),
  norm: (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  mix: (a: V3, b: V3, t: number): V3 => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)],
};

export const m4 = {
  make: (): Mat4 => { const o = new Float32Array(16); o[0] = o[5] = o[10] = o[15] = 1; return o; },
  identity(o: Mat4) { o.fill(0); o[0] = o[5] = o[10] = o[15] = 1; return o; },
  mul(o: Mat4, a: ArrayLike<number>, b: ArrayLike<number>): Mat4 {
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3], a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11], a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
    for (let i = 0; i < 16; i += 4) {
      const x = b[i], y = b[i + 1], z = b[i + 2], w = b[i + 3];
      o[i] = a00 * x + a10 * y + a20 * z + a30 * w; o[i + 1] = a01 * x + a11 * y + a21 * z + a31 * w;
      o[i + 2] = a02 * x + a12 * y + a22 * z + a32 * w; o[i + 3] = a03 * x + a13 * y + a23 * z + a33 * w;
    }
    return o;
  },
  invert(o: Mat4, m: ArrayLike<number>): Mat4 {
    const b00 = m[0] * m[5] - m[1] * m[4], b01 = m[0] * m[6] - m[2] * m[4], b02 = m[0] * m[7] - m[3] * m[4];
    const b03 = m[1] * m[6] - m[2] * m[5], b04 = m[1] * m[7] - m[3] * m[5], b05 = m[2] * m[7] - m[3] * m[6];
    const b06 = m[8] * m[13] - m[9] * m[12], b07 = m[8] * m[14] - m[10] * m[12], b08 = m[8] * m[15] - m[11] * m[12];
    const b09 = m[9] * m[14] - m[10] * m[13], b10 = m[9] * m[15] - m[11] * m[13], b11 = m[10] * m[15] - m[11] * m[14];
    const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
    const r = [
      m[5] * b11 - m[6] * b10 + m[7] * b09, m[2] * b10 - m[1] * b11 - m[3] * b09, m[13] * b05 - m[14] * b04 + m[15] * b03, m[10] * b04 - m[9] * b05 - m[11] * b03,
      m[6] * b08 - m[4] * b11 - m[7] * b07, m[0] * b11 - m[2] * b08 + m[3] * b07, m[14] * b02 - m[12] * b05 - m[15] * b01, m[8] * b05 - m[10] * b02 + m[11] * b01,
      m[4] * b10 - m[5] * b08 + m[7] * b06, m[1] * b08 - m[0] * b10 - m[3] * b06, m[12] * b04 - m[13] * b02 + m[15] * b00, m[9] * b02 - m[8] * b04 - m[11] * b00,
      m[5] * b07 - m[4] * b09 - m[6] * b06, m[0] * b09 - m[1] * b07 + m[2] * b06, m[13] * b01 - m[12] * b03 - m[14] * b00, m[8] * b03 - m[9] * b01 + m[10] * b00];
    for (let i = 0; i < 16; i++) o[i] = r[i] * d;
    return o;
  },
  /** World to view, camera looks down -Z, with roll around the view axis. */
  look(o: Mat4, eye: V3, at: V3, roll = 0): Mat4 {
    const f = v3.norm(v3.sub(at, eye)); let r = v3.norm(v3.cross(f, [0, 1, 0])); let u = v3.cross(r, f);
    if (roll) { const c = Math.cos(roll), s = Math.sin(roll), r0 = r; r = v3.add(v3.mul(r0, c), v3.mul(u, s)); u = v3.sub(v3.mul(u, c), v3.mul(r0, s)); }
    o[0] = r[0]; o[4] = r[1]; o[8] = r[2]; o[1] = u[0]; o[5] = u[1]; o[9] = u[2]; o[2] = -f[0]; o[6] = -f[1]; o[10] = -f[2];
    o[12] = -v3.dot(r, eye); o[13] = -v3.dot(u, eye); o[14] = v3.dot(f, eye); o[3] = o[7] = o[11] = 0; o[15] = 1;
    return o;
  },
  /** Reversed, infinite far plane: depth = near / distance. */
  perspective(o: Mat4, fovY: number, aspect: number, near: number): Mat4 {
    const f = 1 / Math.tan(fovY / 2); o.fill(0); o[0] = f / aspect; o[5] = f; o[11] = -1; o[14] = near; return o;
  },
  /** Orthographic, depth 0 at `n` and 1 at `f` (distances along -Z). */
  ortho(o: Mat4, l: number, r: number, b: number, t: number, n: number, f: number): Mat4 {
    o.fill(0); o[0] = 2 / (r - l); o[5] = 2 / (t - b); o[10] = -1 / (f - n); o[12] = -(r + l) / (r - l); o[13] = -(t + b) / (t - b); o[14] = -n / (f - n); o[15] = 1;
    return o;
  },
  trs(o: Mat4, p: ArrayLike<number>, q: ArrayLike<number>, s: ArrayLike<number> | number, at = 0): Mat4 {
    const x = q[0], y = q[1], z = q[2], w = q[3], sx = typeof s === 'number' ? s : s[0], sy = typeof s === 'number' ? s : s[1], sz = typeof s === 'number' ? s : s[2];
    o[at] = (1 - 2 * (y * y + z * z)) * sx; o[at + 1] = 2 * (x * y + w * z) * sx; o[at + 2] = 2 * (x * z - w * y) * sx; o[at + 3] = 0;
    o[at + 4] = 2 * (x * y - w * z) * sy; o[at + 5] = (1 - 2 * (x * x + z * z)) * sy; o[at + 6] = 2 * (y * z + w * x) * sy; o[at + 7] = 0;
    o[at + 8] = 2 * (x * z + w * y) * sz; o[at + 9] = 2 * (y * z - w * x) * sz; o[at + 10] = (1 - 2 * (x * x + y * y)) * sz; o[at + 11] = 0;
    o[at + 12] = p[0]; o[at + 13] = p[1]; o[at + 14] = p[2]; o[at + 15] = 1;
    return o;
  },
  /** Columns x, y, z axes and origin. */
  basis(o: Mat4, x: V3, y: V3, z: V3, p: V3): Mat4 { for (let i = 0; i < 3; i++) { o[i] = x[i]; o[4 + i] = y[i]; o[8 + i] = z[i]; o[12 + i] = p[i]; } o[3] = o[7] = o[11] = 0; o[15] = 1; return o; },
  point: (m: ArrayLike<number>, p: V3): V3 => [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]],
  dir: (m: ArrayLike<number>, p: V3): V3 => [m[0] * p[0] + m[4] * p[1] + m[8] * p[2], m[1] * p[0] + m[5] * p[1] + m[9] * p[2], m[2] * p[0] + m[6] * p[1] + m[10] * p[2]],
  /** Clip space of a point, [x, y, z, w]. */
  clip: (m: ArrayLike<number>, p: V3) => [0, 1, 2, 3].map(i => m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i]) as [number, number, number, number],
};

export type Quat = [number, number, number, number];
export const quat = {
  axis: (a: V3, t: number): Quat => { const s = Math.sin(t / 2); return [a[0] * s, a[1] * s, a[2] * s, Math.cos(t / 2)]; },
  mul: (a: ArrayLike<number>, b: ArrayLike<number>): Quat => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]],
  inv: (q: ArrayLike<number>): Quat => [-q[0], -q[1], -q[2], q[3]],
  rot: (q: ArrayLike<number>, v: V3): V3 => {
    const tx = 2 * (q[1] * v[2] - q[2] * v[1]), ty = 2 * (q[2] * v[0] - q[0] * v[2]), tz = 2 * (q[0] * v[1] - q[1] * v[0]);
    return [v[0] + q[3] * tx + q[1] * tz - q[2] * ty, v[1] + q[3] * ty + q[2] * tx - q[0] * tz, v[2] + q[3] * tz + q[0] * ty - q[1] * tx];
  },
  norm: (q: ArrayLike<number>): Quat => { const l = 1 / (Math.hypot(q[0], q[1], q[2], q[3]) || 1); return [q[0] * l, q[1] * l, q[2] * l, q[3] * l]; },
  /** Shortest rotation taking unit vector a to unit vector b. */
  between: (a: V3, b: V3): Quat => {
    const d = v3.dot(a, b); if (d < -0.99999) { const x = Math.abs(a[0]) < 0.9 ? v3.cross(a, [1, 0, 0]) : v3.cross(a, [0, 1, 0]); return quat.axis(v3.norm(x), Math.PI); }
    const c = v3.cross(a, b); return quat.norm([c[0], c[1], c[2], 1 + d]);
  },
  nlerp: (a: ArrayLike<number>, b: ArrayLike<number>, t: number): Quat => {
    const s = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -t : t, u = 1 - t;
    return quat.norm([a[0] * u + b[0] * s, a[1] * u + b[1] * s, a[2] * u + b[2] * s, a[3] * u + b[3] * s]);
  },
  fromMat: (m: ArrayLike<number>): Quat => {
    const sx = 1 / Math.hypot(m[0], m[1], m[2]), sy = 1 / Math.hypot(m[4], m[5], m[6]), sz = 1 / Math.hypot(m[8], m[9], m[10]);
    const a = m[0] * sx, b = m[1] * sx, c = m[2] * sx, d = m[4] * sy, e = m[5] * sy, f = m[6] * sy, g = m[8] * sz, h = m[9] * sz, i = m[10] * sz, t = a + e + i;
    if (t > 0) { const s = Math.sqrt(t + 1) * 2; return [(f - h) / s, (g - c) / s, (b - d) / s, s / 4]; }
    if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; return [s / 4, (d + b) / s, (g + c) / s, (f - h) / s]; }
    if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; return [(d + b) / s, s / 4, (h + f) / s, (g - c) / s]; }
    const s = Math.sqrt(1 + i - a - e) * 2; return [(g + c) / s, (h + f) / s, s / 4, (b - d) / s];
  },
  euler: (x: number, y: number, z: number): Quat => quat.mul(quat.mul(quat.axis([0, 1, 0], y), quat.axis([1, 0, 0], x)), quat.axis([0, 0, 1], z)),
};

/** Six inward planes (a, b, c, d) of a view-projection matrix with 0..1 depth. An infinite far plane comes out as all zero and always passes. */
export function frustumPlanes(m: ArrayLike<number>, o: Float32Array, at = 0) {
  const row = (i: number) => [m[i], m[4 + i], m[8 + i], m[12 + i]], x = row(0), y = row(1), z = row(2), w = row(3);
  const set = (k: number, a: number[], b: number[], s: number) => {
    const p = [0, 1, 2, 3].map(i => a[i] * (s === 0 ? 0 : 1) + b[i] * (s || 1)), l = Math.hypot(p[0], p[1], p[2]);
    for (let i = 0; i < 4; i++) o[at + k * 4 + i] = l > 1e-9 ? p[i] / l : 0;
    if (l <= 1e-9) o[at + k * 4 + 3] = 1e9;
  };
  set(0, w, x, 1); set(1, w, x, -1); set(2, w, y, 1); set(3, w, y, -1); set(4, z, z, 0); set(5, w, z, -1);
}

/** Unit vector folded onto a square, both values -1..1 (matches octDecode in the shaders). */
export function octahedral(n: ArrayLike<number>): [number, number] {
  const m = 1 / (Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1), x = n[0] * m, y = n[1] * m;
  return n[2] >= 0 ? [x, y] : [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)];
}

/** Everything at once from something that can be done in pieces. */
export function whole<T>(it: Generator<void, T>): T { for (;;) { const r = it.next(); if (r.done) return r.value; } }

/** What the share f of some numbers stays below, `none` if there are too few of them. Nearly always two questions about the same list follow each other, and sorting it is the work. */
export function quantiles(): (a: readonly number[], f: number, none: number) => number {
  let of: readonly number[] | null = null, s = new Float64Array(0); return (a, f, none) => { if (a.length <= 5) return none; if (a !== of || a.length !== s.length) { of = a; s = Float64Array.from(a).sort(); } return s[Math.round((a.length - 1) * f)]; };
}

/** Repeatable random numbers. */
export function rng(seed: number) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
