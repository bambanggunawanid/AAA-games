/** What can be seen from where. Hills hide nearly everything that lies before the lens, and the lens is always near the road: so tools/bake-sight.mjs has worked out once, for every 16 m of the road, what
 *  can be seen from anywhere in it, whichever way one looks. Here the lens is looked up in that table, and whoever draws asks before he does: things (gl/cull.ts, CULL), land, road, grass, sea, riders, cars.
 *  The table may say too much, never too little. Where it does not hold (far beside or high above the road, some flights of the title) everything may be seen, as without the file.
 *
 *  Everything there is has one bit, in the order of `places`. A state of the table is the list of those that can be seen from one room: the road is cut into pieces of `LONG` metres, and above each of them
 *  lie the rooms of `ROOMS`, one within the other. The file (world/sight.png, 8 bit grey, no picture of anything) holds only what changes from one piece to the next.
 *  No clock and no graphics card in here. */
import type { Track } from '../game/types.ts';
import { asRoad, newSample } from '../game/track.ts';

/** Metres of road in one piece; what a room is longer than its piece at both ends, because some lists serve for two pictures; how far away grass is asked for at most. */
export const LONG = 16, PAD = 1, MEADOW = 400;
/** Where the lens can be: metres beside the middle of the road, and above its surface. Nearly always it is in the first room; who falls, flies or stands beside the road is in the second one. */
export const ROOMS: readonly { from: number; to: number; high: number }[] = [{ from: -6, to: 6, high: 1.9 }, { from: -16, to: 16, high: 5.6 }];
/** Directions in which the sea is looked for. */
export const SECTORS = 64;
export const pieces = (count: number) => Math.ceil((count - 1) / LONG);
const VERSION = 1, even = (n: number) => (n + 31 >> 5) << 5;

/** Where the bits of each kind begin: things in the order of all lists together (`joinInstances` in scene.ts); land in squares of 32 m on the near map and of 512 m on the far one; grass in squares of 16 m;
 *  the road by pieces, its surface and whatever rides on it; the sea by direction, from north over east. */
export function places(things: number, road: number) {
  const near = even(things), far = near + 128 * 128, grass = far + 64 * 64, strip = grass + 256 * 256, rides = strip + even(road), sea = rides + even(road); return { near, far, grass, road: strip, rides, sea, end: sea + SECTORS };
}
/** A number for the places of all things: a table that was made for others is of no use. */
export function sumOf(lists: readonly { count: number; pos: readonly number[] }[]): number { let h = 17; for (const { pos } of lists) for (let i = 0; i < pos.length; i++) h = Math.imul(h ^ pos[i], 16777619) + 1 | 0; return h >>> 0; }

/** For each room and piece the bits that turn when one comes there from the piece before; a larger room holds only what it shows more than the smaller one. And a few places apart from the road, with all their bits. */
export interface Baked { print: string; things: number; road: number; sum: number; rows: { first: Uint32Array; list: Uint32Array }[]; boxes: { at: Float32Array; bits: Uint32Array }[] }

/** Head: version, print, things, pieces, sum, rooms, boxes; then for each room and piece how many bits turn and the steps between them, in bytes of 7 bits; then the boxes. */
export function readSight(p: { data: Uint8Array | Uint16Array }): Baked | null {
  const b = p.data as Uint8Array; if (!(b instanceof Uint8Array) || b.length < 64) return null; const d = new DataView(b.buffer, b.byteOffset, b.byteLength); if (d.getUint16(0, true) !== VERSION) return null;
  const print = Array.from(b.subarray(2, 10), x => x.toString(16).padStart(2, '0')).join(''), things = d.getUint32(10, true), road = d.getUint16(14, true), sum = d.getUint32(16, true), rooms = d.getUint8(20), many = d.getUint8(21), words = places(things, road).end + 31 >> 5; let at = 22;
  if (rooms !== ROOMS.length || ROOMS.some((r, i) => [r.from, r.to, r.high].some((v, k) => d.getInt16(at + i * 6 + k * 2, true) !== Math.round(v * 100)))) return null; at += rooms * 6;
  const next = () => { let v = 0, s = 0, x; do { x = b[at++]; v |= (x & 127) << s; s += 7; } while (x & 128); return v; }, rows: Baked['rows'] = [], boxes: Baked['boxes'] = [];
  for (let r = 0; r < rooms; r++) { const list = new Uint32Array(d.getUint32(at, true)), first = new Uint32Array(road + 1); at += 4; let n = 0; for (let i = 0; i < road; i++) { let k = -1; for (let m = next(); m > 0; m--) list[n++] = k += next(); first[i + 1] = n; } rows.push({ first, list }); }
  for (let q = 0; q < many; q++) { const o = new Float32Array(5); for (let k = 0; k < 5; k++) o[k] = d.getFloat32(at + k * 4, true); at += 20; const bits = new Uint32Array(words); for (let w = 0; w < words; w++) bits[w] = d.getUint32(at + w * 4, true); at += words * 4; boxes.push({ at: o, bits }); }
  return { print, things, road, sum, rows, boxes };
}

export interface Sight {
  /** Looks up where the lens is. Once in every picture, before anybody asks. */ look(eye: ArrayLike<number>): void;
  /** Another number whenever answers have changed. */ readonly version: number;
  /** Number of the state in use, -1 where the table does not hold: then everything may be seen. */ readonly at: number;
  /** One bit for each thing, or null where the table does not hold. `around`: also what can be seen from the pieces before and after this one, for lists that are not made anew in every picture. */ readonly things: Uint32Array | null; readonly around: Uint32Array | null; thing(i: number): boolean;
  /** A cell of the quadtree in terrain.ts. */ land(level: number, i: number, j: number): boolean;
  /** Any of the road between two metres. */ road(from: number, to: number): boolean;
  /** Whether a hill stands before a rider or a car at this place, near metre `s`. No for whoever flies or is far beside the road: the table does not know about them. */ hides(x: number, y: number, z: number, s: number): boolean;
  /** Grass within these borders, as far as `MEADOW`; and all its squares of 16 m, one bit each. */ grass(x0: number, z0: number, x1: number, z1: number): boolean; readonly blades: Uint32Array | null;
  /** The sea in a direction, `half` to both sides; 0 = north, a quarter turn = east. */ sea(angle: number, half: number): boolean;
  /** For comparing: true = as if there were no table. */ off: boolean;
}

/** Levels of the quadtree that lie wholly on the near map or beside it, and the first one of the far squares; where the near map begins on level 0. */
const NEARS = 7, FARS = 4, EDGE = 448;

export function createSight(t: Baked, given: Track): Sight {
  const track = asRoad(given), P = places(t.things, t.road), words = P.end + 31 >> 5, rows = t.rows.map(r => ({ ...r, bits: new Uint32Array(words), at: -1 })), now = new Uint32Array(words), wide = new Uint32Array(words), pos = { s: 0, d: 0 }, other = { s: 0, d: 0 }, spot = newSample();
  const things = now.subarray(0, P.near >> 5), around = wide.subarray(0, P.near >> 5), blades = now.subarray(P.grass >> 5, P.road >> 5), has = (i: number) => (now[i >> 5] >>> (i & 31) & 1) === 1;
  // whether anything of a cell of the quadtree can be seen, for all levels
  const nearAt = [0], farAt = [0]; for (let l = 0; l < NEARS; l++) nearAt.push(nearAt[l] + (128 >> l) ** 2); farAt[0] = nearAt[NEARS]; for (let l = 0; l < 7; l++) farAt.push(farAt[l] + (64 >> l) ** 2); const cells = new Uint8Array(farAt[7]);
  const up = (to: number, from: number, n: number) => { for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const k = from + (j * 2 * n + i) * 2; cells[to + j * n + i] = cells[k] | cells[k + 1] | cells[k + 2 * n] | cells[k + 2 * n + 1]; } };
  function grow(): void {
    for (let i = 0; i < 128 * 128; i++) cells[i] = now[P.near + i >> 5] >>> (i & 31) & 1; for (let l = 1; l < NEARS; l++) up(nearAt[l], nearAt[l - 1], 128 >> l);
    for (let i = 0; i < 64 * 64; i++) cells[farAt[0] + i] = now[P.far + i >> 5] >>> (i & 31) & 1; for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) cells[farAt[0] + (28 + j) * 64 + 28 + i] |= cells[nearAt[4] + j * 8 + i]; for (let l = 1; l < 7; l++) up(farAt[l], farAt[l - 1], 64 >> l);
  }
  const turn = (r: typeof rows[0], i: number) => { const { bits, list } = r; for (let k = r.first[i], e = r.first[i + 1]; k < e; k++) bits[list[k] >> 5] ^= 1 << (list[k] & 31); };
  let version = 0, at = -1, off = false, eye: ArrayLike<number> = [0, 0, 0];

  /** Which state holds here. Above a piece that is the smallest room with the lens in it. */
  function find(): number {
    if (off) return -1; const x = eye[0], y = eye[1], z = eye[2]; track.projectTo(x, z, pos.s, pos); const { s, d } = pos, hw = track.halfWidth(s, d);
    if (s > 0 && s < track.length) { // at the ends, and in the middle of a tight bend, there may be no place on the road from which this one lies straight aside
      track.at(s, spot); const l = d / Math.hypot(spot.tx, spot.tz), high = y - track.surfaceY(s, Math.max(-hw, Math.min(hw, d)));
      if (Math.abs(spot.x - spot.tz * l - x) + Math.abs(spot.z + spot.tx * l - z) < 0.1) for (let r = 0; r < ROOMS.length; r++) if (d >= ROOMS[r].from && d <= ROOMS[r].to && high <= ROOMS[r].high) return r * t.road + Math.min(t.road - 1, Math.floor(s / LONG));
    }
    for (let q = 0; q < t.boxes.length; q++) { const o = t.boxes[q].at; if (x >= o[0] && z >= o[1] && x <= o[2] && z <= o[3] && y <= o[4]) return ROOMS.length * t.road + q; } return -1;
  }
  function go(to: number): void {
    at = to; version++; if (to < 0) return; const room = Math.floor(to / t.road), i = to % t.road;
    if (room >= ROOMS.length) { now.set(t.boxes[to - ROOMS.length * t.road].bits); wide.set(now); } else {
      now.fill(0); for (let k = 0; k <= room; k++) { const r = rows[k]; while (r.at < i) turn(r, ++r.at); while (r.at > i) turn(r, r.at--); for (let w = 0; w < words; w++) now[w] |= r.bits[w]; }
      // what turns on the way to this piece or to the next one can be seen from one of the three
      wide.set(now); for (let k = 0; k <= room; k++) { const { first, list } = rows[k]; for (let p = i; p < Math.min(t.road, i + 2); p++) for (let q = first[p], e = first[p + 1]; q < e && list[q] < P.near; q++) wide[list[q] >> 5] |= 1 << (list[q] & 31); }
    }
    grow();
  }
  return {
    get version() { return version; }, get at() { return at; }, get things() { return at < 0 ? null : things; }, get around() { return at < 0 ? null : around; }, get blades() { return at < 0 ? null : blades; }, get off() { return off; }, set off(on) { off = on; },
    thing: i => at < 0 || i >= t.things || has(i), look(e) { eye = e; const to = find(); if (to !== at) go(to); },
    land(l, i, j) {
      if (at < 0) return true; if (l < NEARS) { const n = 128 >> l, e = EDGE >> l, a = i - e, b = j - e; if (a >= 0 && b >= 0 && a < n && b < n) return cells[nearAt[l] + b * n + a] === 1; }
      if (l < FARS) { const k = FARS - l; return cells[farAt[0] + (j >> k) * 64 + (i >> k)] === 1; } return cells[farAt[l - FARS] + j * (64 >> l - FARS) + i] === 1;
    },
    road(from, to) { if (at < 0) return true; for (let p = Math.max(0, Math.floor(from / LONG)), e = Math.min(t.road - 1, Math.floor(to / LONG)); p <= e; p++) if (has(P.road + p)) return true; return false; },
    hides(x, y, z, from) { if (at < 0) return false; const { s, d } = track.projectTo(x, z, from, other), hw = track.halfWidth(s, d); return !has(P.rides + Math.max(0, Math.min(t.road - 1, Math.floor(s / LONG)))) && Math.abs(d) < hw + 2 && y - track.surfaceY(s, Math.max(-hw, Math.min(hw, d))) < 0.6 && s > 0 && s < track.length; },
    grass(x0, z0, x1, z1) { if (at < 0) return true; const i0 = Math.max(0, x0 + 2048 >> 4), i1 = Math.min(255, x1 + 2048 >> 4), j1 = Math.min(255, z1 + 2048 >> 4); for (let j = Math.max(0, z0 + 2048 >> 4); j <= j1; j++) for (let i = i0; i <= i1; i++) if (has(P.grass + j * 256 + i)) return true; return false; },
    sea(angle, half) { if (at < 0 || half >= Math.PI) return true; const k = SECTORS / (2 * Math.PI), a = Math.floor((angle - half) * k), e = Math.floor((angle + half) * k); for (let i = a; i <= e; i++) if (has(P.sea + ((i % SECTORS) + SECTORS) % SECTORS)) return true; return false; },
  };
}
