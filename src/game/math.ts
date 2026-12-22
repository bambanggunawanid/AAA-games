/** Small numeric helpers shared by the simulation. Everything is deterministic: no Math.random anywhere in src/game. */
export const TAU = Math.PI * 2;
export const clamp = (x: number, lo: number, hi: number) => (x < lo ? lo : x > hi ? hi : x);
export const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth = (a: number, b: number, x: number) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
/** Angle brought into [-pi, pi]. */
export const wrap = (a: number) => a - TAU * Math.round(a / TAU);
/** Share of the way to a target covered in dt with time constant tau, whatever the frame rate. */
export const ease = (dt: number, tau: number) => 1 - Math.exp(-dt / tau);

/** Integer hash to 0..1. */
export function hash(i: number, seed = 0): number {
  let h = Math.imul(i | 0, 374761393) + Math.imul(seed | 0, 1274126177);
  h = Math.imul(h ^ (h >>> 15), 2246822519);
  h = Math.imul(h ^ (h >>> 13), 3266489917);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
/** Smooth value noise, -1..1, features about one unit long. */
export function noise(x: number, seed = 0): number {
  const i = Math.floor(x), f = x - i, a = hash(i, seed), b = hash(i + 1, seed);
  return (a + (b - a) * f * f * (3 - 2 * f)) * 2 - 1;
}
/** Seeded random stream (mulberry32). */
export function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
